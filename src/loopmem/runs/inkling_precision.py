"""Do the model's specialist choices survive a change of numeric precision? (NOTES/decisions.md D122.)

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_precision configs/<run>.yaml

A difference of one part in ten thousand in the state flips a choice of experts at about one position in twenty
within the shipped three passes (D121), and a flipped choice is the one thing that separates two runs (D114).
Two runtimes of the same weights differ by more than that as a matter of course: here the same official
checkpoint is run in bfloat16 and in float32, the two precisions the library offers, on the same prompts. For
every pass and position: whether some core layer chose different experts, how far apart the two states are, and
at the shipped pass count how the two outputs compare (KL, the top token, the next-token loss).

The bfloat16 model is run first (if the driver did not work at that precision the run would end early and
cheaply); what it produced is kept in memory and compared when the float32 model has run. The checkpoint is
loaded by the library both times, which keeps in float32 the modules the library says must stay there.

This says how sensitive the model's choices are to arithmetic, not how any particular production runtime
behaves. Passes beyond the trained count are EXTRAPOLATION. Outputs: ``summary.json``, ``tables.md``,
``manifest.json``, ``per_prompt.jsonl``.
"""

import copy
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.hooks.inkling_capture import run_recorded
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, load_model, select_prompts
from loopmem.runs.inkling_twin_routing import differ
from loopmem.runs.toy_summary import fmt, table


@torch.no_grad()
def run_prompt(model, prompt: dict, passes: int, shipped: int) -> dict:
    """What one precision produces for one prompt, on the CPU in float32: the experts of every pass, the states, and
    the log-probabilities with the shipped number of passes."""
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))
    loop = inkling_loop.bind(model, ids[None])
    states, records = run_recorded(loop, passes)
    log_p = torch.log_softmax(loop.readout(states[shipped - 1])[0].float(), dim=-1)
    return {
        "experts": [r["experts"].cpu() for r in records],  # per pass: [layers, 1, positions, top_k]
        "states": states[:, 0].float().cpu(),  # [passes, positions, dim]
        "log_p": log_p.cpu(),
        "library_difference": float((model(input_ids=ids[None]).logits[0].float() - loop.readout(states[model.config.loop_num_passes - 1])[0].float()).abs().max()),
    }


def compare(a: dict, b: dict, input_ids: list[int], far: float) -> dict:
    """``a`` against ``b`` (the reference) for one prompt, first position left out."""
    ids = torch.tensor(input_ids)
    flips = torch.stack([differ(x, y).any(dim=0)[1:] for x, y in zip(a["experts"], b["experts"])])  # [passes, positions - 1]
    distance = (torch.linalg.vector_norm((a["states"] - b["states"])[:, 1:].double(), dim=-1) / torch.linalg.vector_norm(b["states"][:, 1:].double(), dim=-1))
    p, q = b["log_p"].double(), a["log_p"].double()
    kl = (p.exp() * (p - q)).sum(-1)[1:]
    loss = lambda x: float(-x[1:-1].gather(-1, ids[2:, None]).sum())  # noqa: E731
    return {
        "positions": int(flips.shape[1]),
        "flips_by_pass": flips.sum(dim=1).tolist(),
        "flipped_by_then": torch.cummax(flips.int(), dim=0).values.sum(dim=1).tolist(),
        "apart_by_pass": (distance > far).sum(dim=1).tolist(),
        "distance_sum_by_pass": distance.sum(dim=1).tolist(),
        "distance": distance.numpy().astype(np.float32),
        "kl_sum": float(kl.sum()),
        "top_token_same": int((p.argmax(-1) == q.argmax(-1))[1:].sum()),
        "loss_sum_reference": loss(p),
        "loss_sum": loss(q),
        "loss_positions": len(input_ids) - 2,
    }


def summarise(found: list[dict], passes: int) -> dict:
    positions = sum(f["positions"] for f in found)
    distance = np.concatenate([f["distance"] for f in found], axis=1)
    loss_positions = sum(f["loss_positions"] for f in found)
    return {
        "prompts": len(found),
        "positions": positions,
        "share_of_positions_with_a_different_expert_choice_in_the_pass": [sum(f["flips_by_pass"][k] for f in found) / positions for k in range(passes)],
        "share_with_one_in_that_pass_or_an_earlier_one": [sum(f["flipped_by_then"][k] for f in found) / positions for k in range(passes)],
        "share_of_positions_apart_by_pass": [sum(f["apart_by_pass"][k] for f in found) / positions for k in range(passes)],
        "median_distance_by_pass": np.median(distance, axis=1).tolist(),
        "prompts_with_a_different_expert_choice_within_the_shipped_passes": None,
        "output_at_the_shipped_count": {
            "kl_from_the_reference": sum(f["kl_sum"] for f in found) / positions,
            "top_token_same": sum(f["top_token_same"] for f in found) / positions,
            "next_token_loss_reference": sum(f["loss_sum_reference"] for f in found) / loss_positions,
            "next_token_loss": sum(f["loss_sum"] for f in found) / loss_positions,
        },
    }


def tables(summary: dict, extrapolation: str, shipped: int, far: float, names: tuple[str, str]) -> str:
    out = summary["output_at_the_shipped_count"]
    text = (
        "# Do the model's specialist choices survive a change of numeric precision?\n\nGenerated by `loopmem.runs.inkling_precision`. "
        f"The same official checkpoint run in {names[0]} and in {names[1]} (the reference), {summary['positions']} positions on {summary['prompts']} prompts, first positions left out. "
        f"**EXTRAPOLATION** past {shipped} passes: {extrapolation}. Apart: more than {far:g} of the state away.\n\n"
    )
    text += table(
        ["pass", "positions where a core layer chose other experts in this pass, %", "in this pass or an earlier one, %", "positions apart after it, %", "median distance between the two states"],
        [
            [k + 1, fmt(100 * summary["share_of_positions_with_a_different_expert_choice_in_the_pass"][k], 2), fmt(100 * summary["share_with_one_in_that_pass_or_an_earlier_one"][k], 2),
             fmt(100 * summary["share_of_positions_apart_by_pass"][k], 2), f"{summary['median_distance_by_pass'][k]:.1e}"]
            for k in range(len(summary["median_distance_by_pass"]))
        ],
    )  # fmt: skip
    text += (
        f"\nWith the shipped {shipped} passes: the two outputs have the same top token at {fmt(100 * out['top_token_same'], 2)}% of positions; KL from the {names[1]} output to the "
        f"{names[0]} one {out['kl_from_the_reference']:.2e} nats; next-token loss {fmt(out['next_token_loss_reference'], 4)} ({names[1]}) and {fmt(out['next_token_loss'], 4)} ({names[0]}). "
        f"{summary['prompts_with_a_different_expert_choice_within_the_shipped_passes']} of {summary['prompts']} prompts have a different expert choice somewhere within the shipped passes.\n"
    )
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    c = cfg["precision"]
    shipped = cfg["model"]["shipped_passes"]
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    kept: dict = {}
    prompts, manifest = None, {}
    for dtype in (c["other"], c["reference"]):  # the other precision first: a failure there is the cheap one
        model, tokenizer, loaded_as = load_model({**cfg, "model": {**cfg["model"], "dtype": dtype}})
        if prompts is None:
            prompts = select_prompts(cfg, tokenizer)
        started = time.time()
        kept[dtype] = [run_prompt(model, p, c["passes"], shipped) for p in prompts]
        worst = max(x["library_difference"] for x in kept[dtype])
        log(f"{dtype}: {len(prompts)} prompts in {time.time() - started:.0f}s; largest difference between the driver and the library's forward {worst:.2e}")
        manifest[dtype] = {"loaded_as": loaded_as, "largest_difference_between_driver_and_library": worst, "device": str(device_of(model))}
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    found = [compare(a, b, p["input_ids"], c["far"]) for a, b, p in zip(kept[c["other"]], kept[c["reference"]], prompts)]
    summary = summarise(found, c["passes"])
    summary["prompts_with_a_different_expert_choice_within_the_shipped_passes"] = sum(f["flipped_by_then"][shipped - 1] > 0 for f in found)
    extrapolation = f"the checkpoint was trained at {shipped} passes; every other pass count is out of distribution"
    (out_dir / "manifest.json").write_text(json.dumps({
        "run_id": cfg["run_id"], "config": config_path, "config_sha256": file_sha256(Path(config_path)), "git_commit": git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"], "precision": c, "by_precision": manifest, "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts], "extrapolation": extrapolation,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__}, "host": {"platform": platform.platform()},
    }, indent=1), encoding="utf-8", newline="\n")  # fmt: skip
    rows = [{"id": p["id"], "category": p["category"], **{k: v for k, v in f.items() if k != "distance"}} for p, f in zip(prompts, found)]
    (out_dir / "per_prompt.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "summary.json").write_text(json.dumps(copy.deepcopy(summary), indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, extrapolation, shipped, c["far"], (c["other"], c["reference"])), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
