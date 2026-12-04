"""What makes two nearby runs jump apart: the experts they choose (NOTES/decisions.md D113).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_twin_routing configs/<run>.yaml

Two runs of the same prompt from states 1e-4 apart either come together down to rounding or, at some position,
jump to about a tenth of the state apart, and every later position of the prompt follows (D98). A pass is a
continuous map of the state except for one step: each core layer picks its experts by a hard top-k. A choice that
flips between the two runs would give exactly such a jump. The twin run did not record the experts, so that was
a guess. This run tests it twice:

- **by looking.** The unperturbed run and its twin are both run with the experts of every pass recorded. For
  every position: the pass in which its distance from the unperturbed run first exceeds a threshold, and whether
  in that pass some core layer chose different experts in the two runs, at that position or at an earlier one of
  the prompt (attention is causal, so an earlier position's flip reaches later ones);
- **by forcing.** A second twin starts from the same perturbed state and is made to use, in every pass and core
  layer, the experts the unperturbed run chose (the mixing weights are still its own). If the flips are what
  separates the runs, this twin stays with the unperturbed run.

The perturbation is the frozen one of the twin runs (``twin_rel_eps``), drawn with the same seeds, so the free twin
here is the twin of ``loopmem.runs.inkling_twin`` on the same prompts. Any pass count other than the trained one is
EXTRAPOLATION and is labelled so. Outputs: ``prompts/<id>.json``, ``raw/<id>.npz``, ``summary.json``, ``tables.md``,
``manifest.json``; the run resumes.
"""

import json
import platform
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.hooks.inkling_capture import run_recorded, step_recorded
from loopmem.metrics.perturbation import random_perturbation
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, generator, load_model, select_prompts, to_jsonable
from loopmem.runs.toy_summary import fmt, table


def differ(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Whether two records of chosen experts, ``[layers, 1, positions, top_k]`` (unordered), differ: ``[layers,
    positions]``."""
    return (a.sort(dim=-1).values != b.sort(dim=-1).values).any(dim=-1)[:, 0]


@torch.no_grad()
def analyse_prompt(model, prompt: dict, c: dict, rel_eps: float) -> tuple[dict, dict]:
    """One prompt: the unperturbed run, a free twin and a twin with the unperturbed run's experts."""
    t0 = time.time()
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))
    loop = inkling_loop.bind(model, ids[None])
    passes = c["passes"]
    states, records = run_recorded(loop, passes)  # [passes, 1, positions, dim]
    nudge = random_perturbation(states[0], rel_eps, generator(c["seed"] * 1_000_003 + zlib.crc32(prompt["id"].encode())))
    free, forced, flips = [states[0] + nudge], [states[0] + nudge], []
    for k in range(1, passes):  # pass k + 1 reads the state of pass k
        state, record = step_recorded(loop, free[-1], k)
        free.append(state)
        flips.append(differ(record["experts"], records[k]["experts"]))  # [layers, positions]
        forced.append(step_recorded(loop, forced[-1], k, forced_experts=records[k]["experts"])[0])
    distance = lambda twin: (torch.linalg.vector_norm((torch.stack(twin) - states)[:, 0, 1:].double(), dim=-1) / torch.linalg.vector_norm(states[:, 0, 1:].double(), dim=-1)).cpu().numpy()  # noqa: E731
    free_d, forced_d = distance(free), distance(forced)  # [passes, positions - 1]
    flip = torch.stack(flips)[:, :, 1:].cpu().numpy()  # [passes - 1, layers, positions - 1]; row i is pass i + 2
    far = c["far"]
    record = {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": len(prompt["input_ids"]),
        "positions": int(free_d.shape[1]),
        "passes": passes,
        "free_twin_positions_apart_at_the_end": int((free_d[-1] > far).sum()),
        "forced_twin_positions_apart_at_the_end": int((forced_d[-1] > far).sum()),
        "cells_with_a_different_expert_choice": int(flip.any(axis=1).sum()),
        "seconds": round(time.time() - t0, 1),
    }
    return record, {"free": free_d.astype(np.float32), "forced": forced_d.astype(np.float32), "flip": flip.any(axis=1), "flip_layers": flip.sum(axis=1).astype(np.int16)}


def summarise(out_dir: Path, ids: list[str], far: float, near: float) -> dict:
    """Pooled over prompts. A position *separates* in the first pass after which its distance exceeds ``far``; a
    flip *explains* it when, in that pass, some core layer chose differently at that position or an earlier one."""
    out: dict = {"prompts": len(ids), "far": far, "near": near}
    free_end, forced_end, events, explained_here, explained_before, explained_by_then, quiet_cells, quiet_flips, prompts_free, prompts_forced = [], [], 0, 0, 0, 0, 0, 0, 0, 0
    by_pass_free, by_pass_forced = [], []
    for i in ids:
        with np.load(out_dir / "raw" / f"{i}.npz") as z:
            free, forced, flip = z["free"], z["forced"], z["flip"]
        free_end.append(free[-1])
        forced_end.append(forced[-1])
        by_pass_free.append(free)
        by_pass_forced.append(forced)
        prompts_free += int((free[-1] > far).any())
        prompts_forced += int((forced[-1] > far).any())
        apart = free > far  # [passes, positions]
        seen_before = np.logical_or.accumulate(flip, axis=1)  # a flip at this position or an earlier one, per pass
        seen_by_then = np.logical_or.accumulate(seen_before, axis=0)  # ... in this pass or an earlier one
        for position in range(free.shape[1]):
            if apart[:, position].any():
                first = int(apart[:, position].argmax())  # index of the state: pass first + 1
                if first >= 1:
                    events += 1
                    explained_here += int(flip[first - 1, position])
                    explained_before += int(seen_before[first - 1, position])
                    explained_by_then += int(seen_by_then[first - 1, position])
            elif free[-1, position] < near:
                quiet_cells += flip.shape[0]
                quiet_flips += int(flip[:, position].sum())
    free_end, forced_end = np.concatenate(free_end), np.concatenate(forced_end)
    free_all, forced_all = np.concatenate(by_pass_free, axis=1), np.concatenate(by_pass_forced, axis=1)
    out.update(
        positions=int(free_end.size),
        free_twin={
            "share_of_positions_apart_at_the_end": float((free_end > far).mean()),
            "prompts_with_a_position_apart": prompts_free,
            "median_distance_by_pass": np.median(free_all, axis=1).tolist(),
            "share_apart_by_pass": (free_all > far).mean(axis=1).tolist(),
        },
        forced_twin={
            "share_of_positions_apart_at_the_end": float((forced_end > far).mean()),
            "prompts_with_a_position_apart": prompts_forced,
            "median_distance_by_pass": np.median(forced_all, axis=1).tolist(),
            "share_apart_by_pass": (forced_all > far).mean(axis=1).tolist(),
            "largest_distance_at_the_end": float(forced_end.max()),
        },
        separations={
            "positions_that_separate": events,
            "with_a_different_expert_choice_at_that_position_in_that_pass": explained_here / events if events else None,
            "with_one_at_that_position_or_an_earlier_one_in_that_pass": explained_before / events if events else None,
            "with_one_at_that_position_or_an_earlier_one_in_that_pass_or_an_earlier_pass": explained_by_then / events if events else None,
        },
        positions_that_stay_together={
            "cells": quiet_cells,
            "share_of_cells_with_a_different_expert_choice": quiet_flips / quiet_cells if quiet_cells else None,
        },
    )
    return out


def tables(summary: dict, extrapolation: str, rel_eps: float) -> str:
    free, forced, sep, quiet = summary["free_twin"], summary["forced_twin"], summary["separations"], summary["positions_that_stay_together"]
    text = (
        "# What makes two nearby runs jump apart\n\nGenerated by `loopmem.runs.inkling_twin_routing`. "
        f"**EXTRAPOLATION:** {extrapolation}. {summary['positions']} positions on {summary['prompts']} prompts (first positions left out), float32. "
        f"Both twins start from the state of pass 1 moved at every position by {rel_eps:g} of its length. The free twin chooses its own experts; the forced "
        f"twin is given the unperturbed run's choice in every core layer of every pass. Apart: more than {summary['far']:g} of the state away.\n\n"
    )
    text += table(
        ["", "free twin", "twin with the unperturbed run's experts"],
        [
            ["positions apart after the last pass, %", fmt(100 * free["share_of_positions_apart_at_the_end"], 2), fmt(100 * forced["share_of_positions_apart_at_the_end"], 2)],
            ["prompts with a position apart", free["prompts_with_a_position_apart"], forced["prompts_with_a_position_apart"]],
            ["median distance after the last pass", f"{free['median_distance_by_pass'][-1]:.1e}", f"{forced['median_distance_by_pass'][-1]:.1e}"],
        ],
    )
    text += "\nBy pass:\n\n"
    text += table(
        ["after pass", "free twin: apart, %", "forced twin: apart, %", "free twin: median distance", "forced twin: median distance"],
        [[k + 1, fmt(100 * free["share_apart_by_pass"][k], 2), fmt(100 * forced["share_apart_by_pass"][k], 2), f"{free['median_distance_by_pass'][k]:.1e}", f"{forced['median_distance_by_pass'][k]:.1e}"] for k in range(len(free["share_apart_by_pass"]))],
    )
    text += (
        f"\nOf the {sep['positions_that_separate']} positions of the free twin that separate, {fmt(100 * (sep['with_a_different_expert_choice_at_that_position_in_that_pass'] or 0), 1)}% "
        f"do so in a pass in which a core layer chose different experts at that very position, and {fmt(100 * (sep['with_one_at_that_position_or_an_earlier_one_in_that_pass'] or 0), 1)}% "
        f"in a pass with such a difference at that position or an earlier one ({fmt(100 * (sep['with_one_at_that_position_or_an_earlier_one_in_that_pass_or_an_earlier_pass'] or 0), 1)}% counting earlier passes too). At positions that stay within {summary['near']:g} of the unperturbed run, "
        f"{fmt(100 * (quiet['share_of_cells_with_a_different_expert_choice'] or 0), 3)}% of the (pass, position) cells have a different expert choice.\n"
    )
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    rel_eps = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]["twin_rel_eps"]
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    model, tokenizer, loaded_as = load_model(cfg)
    prompts = select_prompts(cfg, tokenizer)
    shipped = cfg["model"]["shipped_passes"]
    extrapolation = cfg["model"].get("training_note") or f"the checkpoint was trained at {shipped} passes; every quantity at another pass count is out of distribution"
    c = cfg["twin"]
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"],
        "twin": c,
        "twin_rel_eps": rel_eps,
        "loaded_as": loaded_as,
        "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts],
        "extrapolation": extrapolation,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device_of(model)), "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(prompts)} prompts, {c['passes']} passes, three runs each")
    for index, prompt in enumerate(prompts):
        target = out_dir / "prompts" / f"{prompt['id']}.json"
        if target.exists() or len(prompt["input_ids"]) < 3:
            continue
        record, arrays = analyse_prompt(model, prompt, c, rel_eps)
        np.savez_compressed(out_dir / "raw" / f"{prompt['id']}.npz", **arrays)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(prompts)}] {prompt['id']} ({record['n_tokens']} tokens): {record['seconds']:.0f}s, apart {record['free_twin_positions_apart_at_the_end']} free, {record['forced_twin_positions_apart_at_the_end']} forced")
    done = [p["id"] for p in prompts if (out_dir / "prompts" / f"{p['id']}.json").exists()]
    summary = json.loads(json.dumps(to_jsonable(summarise(out_dir, done, c["far"], c["near"]))))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, extrapolation, rel_eps), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
