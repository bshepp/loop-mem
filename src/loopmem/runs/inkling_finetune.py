"""Fine-tune Inkling's loop block with a randomised pass count (Phase 5, items 2 and 4; NOTES/decisions.md D103).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_finetune configs/<run>.yaml

The toy part of Phase 5 says what is worth doing to the real model: the toy that is right at its trained count
only, like Inkling 2 Mini, becomes right at every count in a range when its loop block alone is fine-tuned with
the count drawn from that range (results/phase5/SUMMARY.md). This runner does that to Inkling:

- trainable: low-rank adapters on the attention projections of the core layers, and the message readers and
  gates of the core layers (``loopmem.hooks.inkling_lora``). Everything else stays as shipped;
- at every step the number of passes is drawn uniformly from ``passes_min`` to ``passes_max`` and the loss is
  the next-token loss on a batch of prompts, the same target at every count;
- training prompts: those listed in ``train.ids_file``, cut to ``max_tokens``; none of them is among the
  prompts any evaluation of Phases 3 and 4 uses;
- before and after training, the next-token loss with 1 to ``eval.passes`` passes on the evaluation prompts
  (``eval.ids_file``), through the step-by-step driver, and the marker coordinate after every pass;
- the same on the first ``eval.curve_prompts`` of them after the numbers of steps listed in ``eval.curve_at``
  (0: before training), so that how fast the loss by pass count changes can be seen (``eval_curve.json``).

A run with few steps and few evaluation prompts is a timing run: the step time and the peak memory it logs are
what the cost of a full run is worked out from.

Memory. In float32 the shipped weights take 98 of an H200's 140 GB, and the activations a backward pass keeps for
every core layer of every pass do not fit beside them (the first timing run ended that way). With
``train.gradient_checkpointing`` the library keeps only each layer's input and computes the rest again on the way
back: the same gradients, one layer's activations at a time, at the price of a second forward. That needs the
model in training mode, which is the same function as long as its dropout is zero; the runner refuses otherwise.
A step that still runs out of memory is logged and skipped.

Every pass count but the shipped one is EXTRAPOLATION for the shipped checkpoint; the fine-tuned model is not
the shipped model, and its results are induced results, reported apart from Phases 3 and 4. Outputs:
``manifest.json``, ``train_log.jsonl``, ``eval_before.json``, ``eval_after.json``, ``adapter.pt``, ``summary.json``.
"""

import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from loopmem.hooks import inkling_loop, inkling_lora
from loopmem.interventions.counter_swap import reader_view
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, load_model, select_prompts

IGNORE = -100


def prompts_from(ids_file: str, prompt_file: str, tokenizer, max_tokens: int) -> list[dict]:
    """The prompts a file of ids names, each cut to its first ``max_tokens`` tokens."""
    ids = json.loads(Path(ids_file).read_text(encoding="utf-8"))
    return select_prompts({"prompts": {"file": prompt_file, "ids": [f"{i}@{max_tokens}" for i in ids], "max_tokens": max_tokens}}, tokenizer)


def make_batches(prompts: list[dict], tokens_per_batch: int) -> list[list[dict]]:
    """Prompts of similar length together, so that a padded batch holds about ``tokens_per_batch`` tokens."""
    batches, current = [], []
    for prompt in sorted(prompts, key=lambda p: len(p["input_ids"])):
        if current and (len(current) + 1) * len(prompt["input_ids"]) > tokens_per_batch:
            batches.append(current)
            current = []
        current.append(prompt)
    if current:
        batches.append(current)
    return batches


def collate(batch: list[dict], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded token ids and the next-token targets, ``IGNORE`` where there is none. The model is causal, so
    padding on the right changes nothing at the positions before it."""
    longest = max(len(p["input_ids"]) for p in batch)
    ids = torch.zeros(len(batch), longest, dtype=torch.long)
    targets = torch.full((len(batch), longest), IGNORE, dtype=torch.long)
    for row, prompt in enumerate(batch):
        tokens = torch.tensor(prompt["input_ids"])
        ids[row, : len(tokens)] = tokens
        targets[row, : len(tokens) - 1] = tokens[1:]
    return ids.to(device), targets.to(device)


def learning_rate(step: int, steps: int, peak: float, warmup: int) -> float:
    """Linear warm-up, then cosine decay to a tenth of the peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(model, prompts: list[dict], passes: int, coordinate: int | None) -> dict:
    """Next-token loss with 1 to ``passes`` passes, pooled over positions (the first of every prompt left out), and
    the mean of the marker coordinate of block 3 as the next pass reads it, after every pass."""
    device = device_of(model)
    loss, marker, positions = torch.zeros(passes, dtype=torch.float64), torch.zeros(passes, dtype=torch.float64), 0
    for prompt in prompts:
        ids = torch.tensor(prompt["input_ids"], device=device)
        if len(ids) < 3:
            continue
        loop = inkling_loop.bind(model, ids[None])
        states = loop.run(passes)  # [passes, 1, positions, 2 * hidden]
        for k in range(passes):
            log_p = torch.log_softmax(loop.readout(states[k])[0].double(), dim=-1)
            loss[k] += float(-log_p[1:-1].gather(-1, ids[2:, None]).sum())
            if coordinate is not None:
                marker[k] += float(reader_view(states[k], loop.hidden)[0, 1:-1, loop.hidden + coordinate].double().sum())
        positions += len(ids) - 2
    return {
        "prompts": len(prompts),
        "positions": positions,
        "next_token_loss_by_pass_count": (loss / max(positions, 1)).tolist(),
        "marker_coordinate_by_pass": (marker / max(positions, 1)).tolist() if coordinate is not None else None,
    }


def train(model, batches: list[list[dict]], c: dict, out_dir: Path, after_step=None) -> dict:
    """The fine-tuning loop. ``c`` is the config's ``train`` section. Appends one line per step to
    ``train_log.jsonl`` and returns timings and the mean loss by pass count over the last quarter of the steps.
    ``after_step(n)`` is called when n steps are done."""
    device = device_of(model)
    params = inkling_lora.trainable(model)
    optimiser = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c.get("weight_decay", 0.0), betas=(0.9, 0.95))
    rng = random.Random(c["seed"])
    order: list[int] = []
    configured = model.config.loop_num_passes
    seconds, late, skipped = [], {}, 0
    if c.get("gradient_checkpointing"):
        if getattr(model.model.config, "attention_dropout", 0.0):
            raise ValueError("training mode would switch dropout on: the fine-tuned function would not be the evaluated one")
        model.gradient_checkpointing_enable()
        model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with (out_dir / "train_log.jsonl").open("a", encoding="utf-8", newline="\n") as record:
        for step in range(c["steps"]):
            if not order:
                order = list(range(len(batches)))
                rng.shuffle(order)
            batch = batches[order.pop()]
            n = rng.randint(c["passes_min"], c["passes_max"])
            started = time.time()
            ids, targets = collate(batch, device)
            model.config.loop_num_passes = n
            for group in optimiser.param_groups:
                group["lr"] = learning_rate(step, c["steps"], c["lr"], c["warmup"])
            optimiser.zero_grad(set_to_none=True)
            try:
                logits = model(input_ids=ids).logits
                loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), ignore_index=IGNORE)
                loss.backward()
            except torch.OutOfMemoryError:
                logits = loss = None
                optimiser.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                skipped += 1
                record.write(json.dumps({"step": step, "passes": n, "sequences": len(batch), "tokens": int(ids.numel()), "out_of_memory": True}) + "\n")
                record.flush()
                log(f"step {step:4d} n={n} out of memory with {int(ids.numel())} tokens in {len(batch)} sequences: skipped")
                continue
            torch.nn.utils.clip_grad_norm_(params, c["grad_clip"])
            optimiser.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            took = time.time() - started
            seconds.append(took)
            entry = {"step": step, "passes": n, "loss": float(loss), "sequences": len(batch), "tokens": int(ids.numel()), "seconds": round(took, 3)}
            if device.type == "cuda":
                entry["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            record.write(json.dumps(entry) + "\n")
            record.flush()
            if step >= c["steps"] - max(1, c["steps"] // 4):
                late.setdefault(n, []).append(float(loss))
            if step % c.get("log_every", 10) == 0 or step == c["steps"] - 1:
                log(f"step {step:4d} n={n} loss {float(loss):.4f} {took:.2f}s {entry.get('peak_gpu_gb', '')}")
            if c.get("save_every") and (step + 1) % c["save_every"] == 0:
                inkling_lora.save_adapter(out_dir / "adapter.pt", model, {"rank": c["rank"], "alpha": c["alpha"], "parts": list(c.get("parts") or inkling_lora.PARTS), "steps_done": step + 1})
            if after_step is not None:
                after_step(step + 1)
    model.config.loop_num_passes = configured
    if c.get("gradient_checkpointing"):
        model.gradient_checkpointing_disable()
        model.eval()
    return {
        "steps": c["steps"],
        "steps_skipped_for_memory": skipped,
        "seconds_per_step_median": float(sorted(seconds)[len(seconds) // 2]) if seconds else None,
        "seconds_per_step_mean": float(sum(seconds) / len(seconds)) if seconds else None,
        "seconds_first_step": seconds[0] if seconds else None,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
        "mean_loss_in_the_last_quarter_by_pass_count": {n: sum(v) / len(v) for n, v in sorted(late.items())},
    }


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    c, e = cfg["train"], cfg["eval"]
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    torch.manual_seed(c["seed"])
    model, tokenizer, loaded_as = load_model(cfg)
    device = device_of(model)
    train_prompts = prompts_from(c["ids_file"], cfg["prompts"]["file"], tokenizer, c["max_tokens"])
    eval_prompts = prompts_from(e["ids_file"], cfg["prompts"]["file"], tokenizer, e["max_tokens"])[: e.get("prompts") or None]
    if {p["id"].partition("@")[0] for p in train_prompts} & {p["id"].partition("@")[0] for p in eval_prompts}:
        raise ValueError("a prompt is in both the training and the evaluation list")
    batches = make_batches(train_prompts, c["tokens_per_batch"])
    shipped = cfg["model"]["shipped_passes"]
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"],
        "loaded_as": loaded_as,
        "train": c,
        "eval": e,
        "train_prompts": len(train_prompts),
        "train_tokens": sum(len(p["input_ids"]) for p in train_prompts),
        "train_batches": len(batches),
        "train_ids_sha256": file_sha256(Path(c["ids_file"])),
        "eval_ids_sha256": file_sha256(Path(e["ids_file"])),
        "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "extrapolation": f"the shipped checkpoint was trained at {shipped} passes; the fine-tuned model is not the shipped model, and its results are induced results",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(train_prompts)} training prompts ({manifest['train_tokens']} tokens, {len(batches)} batches), {len(eval_prompts)} evaluation prompts")

    started = time.time()
    before = evaluate(model, eval_prompts, e["passes"], e.get("coordinate"))
    before["seconds"] = round(time.time() - started, 1)
    (out_dir / "eval_before.json").write_text(json.dumps(before, indent=1), encoding="utf-8", newline="\n")
    log("before: " + " ".join(f"{k + 1}:{v:.3f}" for k, v in enumerate(before["next_token_loss_by_pass_count"])) + f" ({before['seconds']:.0f}s)")

    parts = tuple(c.get("parts") or inkling_lora.PARTS)
    names = inkling_lora.attach(model, c["rank"], c["alpha"], seed=c["seed"], parts=parts)
    counts = {"adapters": 0, "gates_and_readers": 0}
    for name, param in model.named_parameters():
        if param.requires_grad:
            counts["adapters" if "lora_" in name else "gates_and_readers"] += param.numel()
    log(f"trainable: {len(names)} tensors, {counts}")
    (out_dir / "train_log.jsonl").write_text("", encoding="utf-8")
    curve, curve_at = [], set(e.get("curve_at") or [])

    def curve_point(done: int) -> None:
        if done in curve_at:
            found = evaluate(model, eval_prompts[: e.get("curve_prompts", 35)], e["passes"], e.get("coordinate"))
            curve.append({"steps": done, **found})
            (out_dir / "eval_curve.json").write_text(json.dumps(curve, indent=1), encoding="utf-8", newline="\n")
            log(f"after {done} steps: " + " ".join(f"{k + 1}:{v:.3f}" for k, v in enumerate(found["next_token_loss_by_pass_count"])))

    curve_point(0)
    started = time.time()
    timings = train(model, batches, c, out_dir, after_step=curve_point)
    timings["seconds_training"] = round(time.time() - started, 1)
    inkling_lora.save_adapter(out_dir / "adapter.pt", model, {"rank": c["rank"], "alpha": c["alpha"], "parts": list(parts), "steps_done": c["steps"], "run_id": cfg["run_id"], "git_commit": manifest["git_commit"]})
    model.requires_grad_(False)

    started = time.time()
    after = evaluate(model, eval_prompts, e["passes"], e.get("coordinate"))
    after["seconds"] = round(time.time() - started, 1)
    (out_dir / "eval_after.json").write_text(json.dumps(after, indent=1), encoding="utf-8", newline="\n")
    log("after:  " + " ".join(f"{k + 1}:{v:.3f}" for k, v in enumerate(after["next_token_loss_by_pass_count"])) + f" ({after['seconds']:.0f}s)")
    summary = {
        "trainable_parameters": counts,
        "training": timings,
        "adapter_sha256": file_sha256(out_dir / "adapter.pt"),
        "passes": list(range(1, e["passes"] + 1)),
        "next_token_loss_before": before["next_token_loss_by_pass_count"],
        "next_token_loss_after": after["next_token_loss_by_pass_count"],
        "marker_coordinate_before": before["marker_coordinate_by_pass"],
        "marker_coordinate_after": after["marker_coordinate_by_pass"],
        "evaluation_positions": after["positions"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    log(f"done: {timings['seconds_per_step_median'] or float('nan'):.2f}s a step (median), peak {timings['peak_gpu_gb']} GB, {timings['steps_skipped_for_memory']} steps skipped for memory")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
