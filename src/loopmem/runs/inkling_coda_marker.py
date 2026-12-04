"""Do the output layers key on the marker coordinate? (Plan revision, prediction 4a.2; NOTES/decisions.md D118.)

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_coda_marker configs/<run>.yaml

Written down on 2026-11-25, before any run past three passes: at one or two passes the output layers receive a
block-3 state that still carries the marker (coordinate 2027 at about +30), and setting that one coordinate to its
pass-3 value in the state they read should move the two-pass output towards the three-pass one by more than the same
edit on a matched random coordinate. It was never tested.

For every prompt the model is run to three passes. For n = 1 and 2, in the state the output layers read with n
passes, one coordinate of block 3 is given the value it has after pass 3, and the output is compared with the
three-pass output: how much of the KL from the three-pass output to the n-pass output the edit removes (positive:
moved towards it). The marker coordinate, next to two kinds of control: random coordinates given their own pass-3
value (the same edit elsewhere), and random coordinates moved by as much as the marker is moved (an edit of the
marker's size elsewhere). First positions left out.

One and two passes are EXTRAPOLATION for a checkpoint trained at three. Outputs: ``prompts/<id>.json``,
``summary.json``, ``tables.md``, ``manifest.json``; the run resumes.
"""

import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, load_model, select_prompts, to_jsonable
from loopmem.runs.toy_summary import fmt, table


@torch.no_grad()
def analyse_prompt(model, prompt: dict, coordinate: int, controls: list[int]) -> dict:
    t0 = time.time()
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))
    loop = inkling_loop.bind(model, ids[None])
    hidden = loop.hidden
    states = loop.run(3)  # [3, 1, positions, 2 * hidden]
    log_p = [torch.log_softmax(loop.readout(s)[0].double(), dim=-1) for s in states]
    target = log_p[2]
    kl = lambda q: float((target.exp() * (target - q)).sum(-1)[1:].sum())  # noqa: E731  from the three-pass output
    out = {"id": prompt["id"], "category": prompt["category"], "n_tokens": len(prompt["input_ids"]), "positions": len(prompt["input_ids"]) - 1, "by_passes": {}}
    for n in (1, 2):
        state = states[n - 1]
        base = kl(log_p[n - 1])
        shift = states[2][0, :, hidden + coordinate] - state[0, :, hidden + coordinate]  # what the marker is moved by, per position

        def edited(index: int, value: torch.Tensor) -> float:
            changed = state.clone()
            changed[0, :, hidden + index] = value
            return base - kl(torch.log_softmax(loop.readout(changed)[0].double(), dim=-1))

        out["by_passes"][n] = {
            "kl_from_the_three_pass_output": base,
            "removed_by_the_marker": edited(coordinate, states[2][0, :, hidden + coordinate]),
            "removed_by_other_coordinates_given_their_pass_3_value": [edited(j, states[2][0, :, hidden + j]) for j in controls],
            "removed_by_other_coordinates_moved_as_far_as_the_marker": [edited(j, state[0, :, hidden + j] + shift) for j in controls],
            "marker_value": float(state[0, 1:, hidden + coordinate].mean()),
            "marker_value_after_pass_3": float(states[2][0, 1:, hidden + coordinate].mean()),
        }
    out["seconds"] = round(time.time() - t0, 1)
    return out


def summarise(records: list[dict]) -> dict:
    """Sums over positions of all prompts: the share of the KL from the three-pass output that each edit removes."""
    out: dict = {"prompts": len(records), "positions": int(sum(r["positions"] for r in records)), "by_passes": {}}
    for n in ("1", "2"):
        rows = [r["by_passes"][n] for r in records]
        base = sum(x["kl_from_the_three_pass_output"] for x in rows)
        share = lambda values: [float(v / base) for v in values]  # noqa: E731
        own = share(np.sum([x["removed_by_other_coordinates_given_their_pass_3_value"] for x in rows], axis=0))
        sized = share(np.sum([x["removed_by_other_coordinates_moved_as_far_as_the_marker"] for x in rows], axis=0))
        marker = float(sum(x["removed_by_the_marker"] for x in rows) / base)
        positions = out["positions"]
        out["by_passes"][n] = {
            "kl_from_the_three_pass_output": base / positions,
            "share_removed_by_the_marker": marker,
            "other_coordinates_given_their_pass_3_value": {"min": min(own), "median": float(np.median(own)), "max": max(own)},
            "other_coordinates_moved_as_far_as_the_marker": {"min": min(sized), "median": float(np.median(sized)), "max": max(sized)},
            "marker_exceeds_every_control_of_the_first_kind": bool(marker > max(own)),
            "marker_exceeds_every_control_of_the_second_kind": bool(marker > max(sized)),
            "marker_value": float(np.mean([x["marker_value"] for x in rows])),
            "marker_value_after_pass_3": float(np.mean([x["marker_value_after_pass_3"] for x in rows])),
        }
    return out


def tables(summary: dict, extrapolation: str, coordinate: int, n_controls: int) -> str:
    text = (
        "# Do the output layers key on the marker coordinate?\n\nGenerated by `loopmem.runs.inkling_coda_marker`. "
        f"**EXTRAPOLATION:** {extrapolation}. {summary['positions']} positions on {summary['prompts']} prompts (first positions left out), float32. "
        f"In the state the output layers read with n passes, coordinate {coordinate} of block 3 is given its value after pass 3. Shown: the share of the KL from "
        f"the three-pass output to the n-pass output that the edit removes (negative: it moves the output away), next to {n_controls} random coordinates of block 3.\n\n"
    )
    rng = lambda c: f"{fmt(c['min'], 4)} to {fmt(c['max'], 4)} (median {fmt(c['median'], 4)})"  # noqa: E731
    text += table(
        ["passes", "KL from the three-pass output, nats", "marker: from, to", "share removed by the marker", "other coordinates given their own pass-3 value", "other coordinates moved as far as the marker", "marker above every control (first kind / second kind)"],
        [
            [n, fmt(e["kl_from_the_three_pass_output"], 3), f"{fmt(e['marker_value'], 1)}, {fmt(e['marker_value_after_pass_3'], 1)}", fmt(e["share_removed_by_the_marker"], 4), rng(e["other_coordinates_given_their_pass_3_value"]),
             rng(e["other_coordinates_moved_as_far_as_the_marker"]), f"{'yes' if e['marker_exceeds_every_control_of_the_first_kind'] else 'no'} / {'yes' if e['marker_exceeds_every_control_of_the_second_kind'] else 'no'}"]
            for n, e in summary["by_passes"].items()
        ],
    )  # fmt: skip
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    model, tokenizer, loaded_as = load_model(cfg)
    prompts = select_prompts(cfg, tokenizer)
    c = cfg["marker"]
    hidden = model.model.config.hidden_size
    controls = random.Random(c["seed"]).sample([j for j in range(hidden) if j != c["coordinate"]], c["controls"])
    shipped = cfg["model"]["shipped_passes"]
    extrapolation = f"the checkpoint was trained at {shipped} passes; one and two passes are out of distribution"
    manifest = {
        "run_id": cfg["run_id"], "config": config_path, "config_sha256": file_sha256(Path(config_path)), "git_commit": git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"], "marker": c, "control_coordinates": controls, "loaded_as": loaded_as, "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts], "extrapolation": extrapolation,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device_of(model)), "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None},
    }  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    for index, prompt in enumerate(prompts):
        target = out_dir / "prompts" / f"{prompt['id']}.json"
        if target.exists() or len(prompt["input_ids"]) < 3:
            continue
        record = analyse_prompt(model, prompt, c["coordinate"], controls)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(prompts)}] {prompt['id']} ({record['n_tokens']} tokens): {record['seconds']:.0f}s")
    records = [json.loads((out_dir / "prompts" / f"{p['id']}.json").read_text(encoding="utf-8")) for p in prompts if (out_dir / "prompts" / f"{p['id']}.json").exists()]
    summary = json.loads(json.dumps(to_jsonable(summarise(records))))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, extrapolation, c["coordinate"], c["controls"]), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
