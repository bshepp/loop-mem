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

With ``train.register`` (r coordinates) or ``train.carry`` the loop is run through ``loopmem.hooks.inkling_induce``
in training and in evaluation: a protected register that only the core layers write and read, or a learned gate
that carries part of the state from one pass to the next (items 1 and 3 of the brief's Phase 5; D112). A register
run ends with ``register.json``: how much of the state's variance lies in the register, what clearing it between
passes does to the output next to matched random subspaces, and the leading eigenvalue of the pass map's Jacobian
inside it.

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

from loopmem.hooks import inkling_induce, inkling_loop, inkling_lora
from loopmem.interventions.counter_swap import reader_view
from loopmem.interventions.subspace import matched_random_subspaces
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
def evaluate(model, prompts: list[dict], passes: int, coordinate: int | None, register: int = 0, carry=None) -> dict:
    """Next-token loss with 1 to ``passes`` passes, pooled over positions (the first of every prompt left out), and
    the mean of the marker coordinate of block 3 as the next pass reads it, after every pass. ``register`` and
    ``carry`` as in ``loopmem.hooks.inkling_induce``."""
    device = device_of(model)
    loss, marker, positions = torch.zeros(passes, dtype=torch.float64), torch.zeros(passes, dtype=torch.float64), 0
    for prompt in prompts:
        ids = torch.tensor(prompt["input_ids"], device=device)
        if len(ids) < 3:
            continue
        loop = inkling_induce.bind(model, ids[None], register)
        states = inkling_induce.run(loop, passes, carry)  # one state per pass, each [1, positions, 2 * hidden]
        for k in range(passes):
            log_p = torch.log_softmax(inkling_induce.readout(loop, states[k], register)[0].double(), dim=-1)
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
    register, carry = c.get("register", 0), getattr(model, "carry_gate", None) if c.get("carry") else None
    through_driver = bool(register or carry is not None or c.get("through_driver"))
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
                if through_driver:
                    loop = inkling_induce.bind(model, ids, register)
                    logits = inkling_induce.readout(loop, inkling_induce.run(loop, n, carry)[-1], register)
                else:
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
                inkling_lora.save_adapter(out_dir / "adapter.pt", model, {**adapter_meta(c), "steps_done": step + 1})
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


def adapter_meta(c: dict) -> dict:
    return {"rank": c["rank"], "alpha": c["alpha"], "parts": list(c.get("parts") or inkling_lora.PARTS), "register": c.get("register", 0), "carry": bool(c.get("carry"))}


@torch.no_grad()
def register_report(model, prompts: list[dict], register: int, passes: int, n_controls: int, seed: int, jacobian_points: int = 2, jacobian_controls: int = 2) -> dict:
    """What the loop does with its register, on runs of ``passes`` passes: the register's share of the state's
    variance after every pass; the output's KL from the unedited output when the register's content is replaced by
    its mean in the state a pass reads, next to ``n_controls`` random subspaces matched in dimension and in variance
    within that pass; and the leading eigenvalue of the one-position Jacobian of the pass map inside the register
    and inside a few of the controls, at the state the last pass reads. First positions left out."""
    device, hidden = device_of(model), model.model.config.hidden_size
    basis = inkling_induce.register_basis(hidden, register).double()
    kept, rows = [], [[] for _ in range(passes)]
    for prompt in prompts:
        ids = torch.tensor(prompt["input_ids"], device=device)
        if len(ids) < 3:
            continue
        loop = inkling_induce.bind(model, ids[None], register)
        states = inkling_induce.run(loop, passes)
        clean = torch.log_softmax(inkling_induce.readout(loop, states[-1], register)[0].double(), dim=-1)
        kept.append((loop, states, clean))
        for k in range(passes):
            rows[k].append(states[k][0, 1:].double().cpu())
    rows = [torch.cat(x) for x in rows]
    means = [x.mean(0) for x in rows]
    inside = lambda x, b: float(((x - x.mean(0)) @ b.T).pow(2).sum() / (x - x.mean(0)).pow(2).sum())  # noqa: E731
    out: dict = {
        "register": register,
        "passes": passes,
        "prompts": len(kept),
        "positions": int(rows[0].shape[0]),
        "equal_share": basis.shape[0] / basis.shape[1],
        "variance_share_by_pass": [inside(x, basis) for x in rows],
        "clearing": {},
    }
    controls = {}
    for k in range(passes - 1):  # the state of pass k + 1, which pass k + 2 reads
        covariance = torch.cov(rows[k].T)
        controls[k] = matched_random_subspaces(covariance, basis, n_controls, torch.Generator().manual_seed(seed + k))
        totals, removed = torch.zeros(n_controls + 1, dtype=torch.float64), torch.zeros(n_controls + 1, dtype=torch.float64)
        count = 0
        for loop, states, clean in kept:
            mean = means[k].to(device, states[k].dtype)
            for j, b in enumerate([basis, *controls[k]]):
                b = b.to(device, states[k].dtype)
                edited = states[k].clone()
                cut = (edited[0, 1:] - mean) @ b.T @ b
                edited[0, 1:] = edited[0, 1:] - cut
                state = edited
                for _ in range(k + 1, passes):
                    state = loop.step(state)
                log_p = torch.log_softmax(inkling_induce.readout(loop, state, register)[0].double(), dim=-1)
                totals[j] += float((clean.exp() * (clean - log_p)).sum(-1)[1:].sum())
                removed[j] += float(cut.double().pow(2).sum())
            count += clean.shape[0] - 1
        effects = (totals / count).tolist()
        out["clearing"][k + 1] = {
            "register": effects[0],
            "controls": {"min": min(effects[1:]), "median": float(torch.tensor(effects[1:]).median()), "max": max(effects[1:])},
            "register_exceeds_every_control": bool(effects[0] > max(effects[1:])),
            "edit_size_over_median_control": float(removed[0].sqrt() / removed[1:].sqrt().median()),
        }
    # after the last pass the output layers do not read the register: clearing it there changes nothing, by construction
    loop, states, clean = kept[0]
    cleared = states[-1].clone()
    b = basis.to(device, cleared.dtype)
    cleared[0, 1:] = cleared[0, 1:] - (cleared[0, 1:] - means[-1].to(device, cleared.dtype)) @ b.T @ b
    log_p = torch.log_softmax(inkling_induce.readout(loop, cleared, register)[0].double(), dim=-1)
    out["effect_of_clearing_after_the_last_pass"] = float((clean.exp() * (clean - log_p)).sum(-1)[1:].mean())
    try:  # the Jacobian inside the register: forward-mode products along its basis, at the last position of a few prompts
        radius = lambda block: float(torch.linalg.eigvals(block.double()).abs().max())  # noqa: E731
        found = []
        with inkling_loop.reference_experts(model):
            for loop, states, _ in kept[:jacobian_points]:
                state = states[passes - 2]
                position = state.shape[1] - 1
                f, x = loop.position_map(state, position), state[0, position]

                def block(sub: torch.Tensor) -> torch.Tensor:
                    sub = sub.to(device, x.dtype)
                    columns = torch.stack([torch.func.jvp(f, (x,), (direction,))[1] for direction in sub], dim=1)  # J B^T
                    return sub @ columns

                found.append({"register": radius(block(basis)), "controls": [radius(block(c)) for c in controls[passes - 2][:jacobian_controls]]})
        out["jacobian_block_leading_modulus"] = {
            "points": len(found),
            "register": [p["register"] for p in found],
            "controls": [p["controls"] for p in found],
        }
    except Exception as exc:  # noqa: BLE001  a secondary measure must not cost the run
        out["jacobian_block_leading_modulus"] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
    return out


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    c, e = cfg["train"], cfg["eval"]
    register = c.get("register", 0)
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

    if register:  # the shipped weights with the register emptied and nothing trained: what the hook alone costs
        hooked = evaluate(model, eval_prompts, e["passes"], e.get("coordinate"), register)
        (out_dir / "eval_before_with_register.json").write_text(json.dumps(hooked, indent=1), encoding="utf-8", newline="\n")
        log("before, register emptied: " + " ".join(f"{k + 1}:{v:.3f}" for k, v in enumerate(hooked["next_token_loss_by_pass_count"])))

    parts = tuple(c.get("parts") or inkling_lora.PARTS)
    names = inkling_lora.attach(model, c["rank"], c["alpha"], seed=c["seed"], parts=parts)
    carry = inkling_induce.attach_carry(model) if c.get("carry") else None
    counts = {"adapters": 0, "gates_and_readers": 0, "carry_gate": 0}
    for name, param in model.named_parameters():
        if param.requires_grad:
            counts["adapters" if "lora_" in name else "carry_gate" if name.startswith("carry_gate.") else "gates_and_readers"] += param.numel()
    log(f"trainable: {len(names)} tensors, {counts}")
    (out_dir / "train_log.jsonl").write_text("", encoding="utf-8")
    curve, curve_at = [], set(e.get("curve_at") or [])

    def curve_point(done: int) -> None:
        if done in curve_at:
            found = evaluate(model, eval_prompts[: e.get("curve_prompts", 35)], e["passes"], e.get("coordinate"), register, carry)
            curve.append({"steps": done, **found})
            (out_dir / "eval_curve.json").write_text(json.dumps(curve, indent=1), encoding="utf-8", newline="\n")
            log(f"after {done} steps: " + " ".join(f"{k + 1}:{v:.3f}" for k, v in enumerate(found["next_token_loss_by_pass_count"])))

    curve_point(0)
    started = time.time()
    timings = train(model, batches, c, out_dir, after_step=curve_point)
    timings["seconds_training"] = round(time.time() - started, 1)
    inkling_lora.save_adapter(out_dir / "adapter.pt", model, {**adapter_meta(c), "steps_done": c["steps"], "run_id": cfg["run_id"], "git_commit": manifest["git_commit"]})
    model.requires_grad_(False)

    started = time.time()
    after = evaluate(model, eval_prompts, e["passes"], e.get("coordinate"), register, carry)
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
        "register": register,
        "carry": bool(carry is not None),
    }
    if register:
        summary["next_token_loss_before_with_register"] = hooked["next_token_loss_by_pass_count"]
        started = time.time()
        report = register_report(model, eval_prompts[: e.get("curve_prompts", 35)], register, cfg["model"]["shipped_passes"], e.get("register_controls", 20), c["seed"])
        report["seconds"] = round(time.time() - started, 1)
        (out_dir / "register.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        summary["register_report"] = report
        log(f"register: variance share {[round(v, 4) for v in report['variance_share_by_pass']]}, clearing {report['clearing']}")
    if carry is not None:
        gate, seen = [], 0
        with torch.no_grad():
            for prompt in eval_prompts[: e.get("curve_prompts", 35)]:
                ids = torch.tensor(prompt["input_ids"], device=device)
                loop = inkling_induce.bind(model, ids[None])
                state, row = loop.start, []
                for _ in range(min(e["passes"], 12) - 1):
                    new = loop.step(state)
                    state, g = carry(state.float(), new.float())
                    row.append([float(g[0, 1:].mean()), float((g[0, 1:] > 0.9).float().mean())])
                gate.append(row)
                seen += 1
        mean = torch.tensor(gate).mean(0)  # [passes - 1, 2]
        summary["carry_gate_by_pass"] = {k + 2: {"mean": float(mean[k, 0]), "share_above_0.9": float(mean[k, 1])} for k in range(mean.shape[0])}
        log(f"carry gate: {summary['carry_gate_by_pass']}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    log(f"done: {timings['seconds_per_step_median'] or float('nan'):.2f}s a step (median), peak {timings['peak_gpu_gb']} GB, {timings['steps_skipped_for_memory']} steps skipped for memory")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
