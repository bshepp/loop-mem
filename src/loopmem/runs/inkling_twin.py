"""Twin trajectories: every prompt run twice, the second time from a slightly perturbed state (NOTES/decisions.md D96).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_twin configs/<run>.yaml

The brief's trajectory classes (LOOPMEM.md section 5) include "chaotic": two runs from states differing by a tiny
perturbation separate exponentially. The capture runner makes one run per prompt, so that class could not be
assigned from its stored states (``loopmem.runs.inkling_classes``). Here every prompt is run to the configured
number of passes twice: once as it is, once with the state of pass 1 (the first state there is: pass 1 reads no
message) moved, at every position, by a random direction of the frozen relative size (``twin_rel_eps`` in
``thresholds.yaml``). Everything is in float32.

Per prompt, for every position but the first, in two forms of the state (as it is, and as the next pass reads it:
each block sum normalised):

- the relative distance between the two runs after every pass;
- the frozen classifier's statistics and class for every window in the config (a window of w passes is what the
  classifier sees: the states after passes 1 to w);
- the growth of the whole perturbation from one pass to the next (norm over all positions);
- at chosen pass counts, the two outputs: KL from the unperturbed output to the perturbed one, whether the top
  token agrees, and the next-token loss of both.

Any pass count other than the trained one is EXTRAPOLATION and is labelled so. Outputs: ``prompts/<id>.json``,
``raw/<id>.npz`` (per position), ``summary.json``, ``tables.md``, ``manifest.json``; the run resumes.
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
from loopmem.interventions.counter_swap import reader_view
from loopmem.metrics.classify import load_thresholds
from loopmem.metrics.perturbation import random_perturbation
from loopmem.metrics.run_analysis import analyse_run
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, generator, load_model, select_prompts, to_jsonable
from loopmem.runs.toy_summary import fmt, table

FORMS = ("state", "reader_view")
LABELS = ("converged", "cyclic", "chaotic", "drifting", "unclassified")


@torch.no_grad()
def analyse_prompt(model, prompt: dict, c: dict, thresholds, rel_eps: float) -> tuple[dict, dict]:
    """One prompt run twice. ``c`` is the config's ``twin`` section. Returns the record and the per-position arrays."""
    t0 = time.time()
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))
    loop = inkling_loop.bind(model, ids[None])
    passes = c["passes"]
    states = loop.run(passes)[:, 0]  # [passes, positions, dim]
    nudge = random_perturbation(loop.start, rel_eps, generator(c["seed"] * 1_000_003 + zlib.crc32(prompt["id"].encode())))
    twin = [loop.start + nudge]
    for _ in range(passes - 1):
        twin.append(loop.step(twin[-1]))
    twin = torch.stack(twin)[:, 0]
    gap = torch.linalg.vector_norm((twin - states)[:, 1:].flatten(1).double(), dim=-1)  # the whole perturbation, first position left out
    windows = [w for w in c["windows"] if w <= passes]
    record = {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": len(prompt["input_ids"]),
        "positions": len(prompt["input_ids"]) - 1,
        "passes": passes,
        "growth_of_the_whole_perturbation_by_pass": (gap[1:] / gap[:-1]).tolist(),
        "forms": {},
        "decode": {},
    }
    arrays = {}
    for form in FORMS:
        x, y = (states[:, 1:], twin[:, 1:]) if form == "state" else (reader_view(states[:, 1:], loop.hidden), reader_view(twin[:, 1:], loop.hidden))
        run = analyse_run(x.float(), y.float(), first_pass=1, report_passes=list(range(1, passes + 1)), windows=windows, thresholds=thresholds)
        arrays[f"{form}/twin_distance"] = run["twin_distance"].astype(np.float32)
        arrays[f"{form}/relative_step"] = run["relative_step"].astype(np.float32)
        entry = {"labels": {}, "rules_met": {}}
        for w in run["labels"]:
            codes = np.array([LABELS.index(name) for name in run["labels"][w]], dtype=np.int8)
            arrays[f"{form}/labels/{w}"] = codes
            arrays[f"{form}/separation_rate/{w}"] = run["statistics"][w]["separation_rate"].astype(np.float32)
            entry["labels"][w] = {name: int((codes == i).sum()) for i, name in enumerate(LABELS)}
            entry["rules_met"][w] = {name: int(holds.sum()) for name, holds in run["rules_met"][w].items()}
        record["forms"][form] = entry
    loss = lambda log_p: float(-log_p[1:-1].gather(-1, ids[2:, None]).mean())  # noqa: E731
    for n in c["decode_pass_counts"]:
        if n > passes:
            continue
        a = torch.log_softmax(loop.readout(states[n - 1][None])[0].double(), dim=-1)
        b = torch.log_softmax(loop.readout(twin[n - 1][None])[0].double(), dim=-1)
        record["decode"][n] = {
            "kl_from_the_unperturbed_output": float((a.exp() * (a - b)).sum(-1)[1:].mean()),
            "top_token_agrees": float((a.argmax(-1) == b.argmax(-1))[1:].float().mean()),
            "next_token_loss": loss(a),
            "next_token_loss_of_the_twin": loss(b),
        }
    record["seconds"] = round(time.time() - t0, 1)
    return record, arrays


def summarise(out_dir: Path, ids: list[str], chaos_rate: float) -> dict:
    """Pooled over positions: class shares per window (with the chaotic class), the distance between the two runs
    by pass, the growth of the whole perturbation, and the outputs."""
    records = [json.loads((out_dir / "prompts" / f"{i}.json").read_text(encoding="utf-8")) for i in ids]
    out: dict = {"prompts": len(records), "positions": int(sum(r["positions"] for r in records)), "forms": {}}
    if not records:
        return out
    out["passes"] = records[0]["passes"]
    raw = [np.load(out_dir / "raw" / f"{i}.npz") for i in ids]
    for form in FORMS:
        distance = np.concatenate([z[f"{form}/twin_distance"] for z in raw], axis=1)  # [passes, positions]
        step = np.concatenate([z[f"{form}/relative_step"] for z in raw], axis=1)
        windows = {}
        for w in sorted(int(k) for k in records[0]["forms"][form]["labels"]):
            codes = np.concatenate([z[f"{form}/labels/{w}"] for z in raw])
            rate = np.concatenate([z[f"{form}/separation_rate/{w}"] for z in raw])
            windows[w] = {
                "share": {name: float(np.mean(codes == i)) for i, name in enumerate(LABELS)},
                "median_separation_rate": float(np.nanmedian(rate)),
                "share_with_rate_above_the_threshold": float(np.mean(rate > chaos_rate)),
            }
        out["forms"][form] = {
            "windows": windows,
            "median_twin_distance_by_pass": np.nanmedian(distance, axis=1).tolist(),
            "share_of_positions_where_the_twin_is_nearer_than_at_the_start": (distance < distance[:1]).mean(axis=1).tolist(),
            "median_relative_step_by_pass": [None if np.isnan(row).all() else float(np.nanmedian(row)) for row in step],
        }
    for z in raw:
        z.close()
    growth = np.array([r["growth_of_the_whole_perturbation_by_pass"] for r in records])  # [prompts, passes - 1]
    out["growth_of_the_whole_perturbation_by_pass"] = {"median": np.median(growth, axis=0).tolist(), "share_of_prompts_below_1": (growth < 1).mean(axis=0).tolist()}
    weights = np.array([r["positions"] for r in records], dtype=float)
    out["decode"] = {
        n: {key: float(np.average([r["decode"][n][key] for r in records], weights=weights)) for key in records[0]["decode"][n]} for n in records[0]["decode"]
    }
    return out


def tables(summary: dict, extrapolation: str, rel_eps: float, chaos_rate: float) -> str:
    text = (
        "# Twin trajectories: the same prompts run from a slightly perturbed state\n\nGenerated by `loopmem.runs.inkling_twin`. "
        f"**EXTRAPOLATION:** {extrapolation}. {summary['positions']} positions on {summary['prompts']} prompts (first positions left out), "
        f"{summary.get('passes', 0)} passes, float32. The twin starts from the state of pass 1 moved at every position by {rel_eps:g} of its length in a random "
        f"direction. Chaotic, by the frozen rule: the log distance between the two runs grows by more than {chaos_rate:g} a pass until they are a tenth of "
        "the state apart.\n"
    )
    names = {"state": "The state as it is (both block sums)", "reader_view": "The state as the next pass reads it (each block sum normalised)"}
    for form, f in summary["forms"].items():
        text += f"\n## {names[form]}\n\nClass of every position, by the number of passes the classifier sees:\n\n"
        text += table(
            ["passes seen", *(f"{name}, %" for name in LABELS), "median growth rate of the log distance, per pass", "share with a rate above the threshold, %"],
            [
                [w, *(fmt(100 * e["share"][name], 1) for name in LABELS), fmt(e["median_separation_rate"], 3), fmt(100 * e["share_with_rate_above_the_threshold"], 1)]
                for w, e in f["windows"].items()
            ],
        )
        text += "\nBy pass (medians over positions):\n\n"
        growth = summary["growth_of_the_whole_perturbation_by_pass"]["median"]
        text += table(
            ["after pass", "distance between the two runs, relative to the state", "share of positions nearer than at the start, %", "relative step of the unperturbed run",
             "growth of the whole perturbation in this pass (median over prompts)"],
            [
                [k + 1, f"{f['median_twin_distance_by_pass'][k]:.2e}", fmt(100 * f["share_of_positions_where_the_twin_is_nearer_than_at_the_start"][k], 1),
                 "" if f["median_relative_step_by_pass"][k] is None else fmt(f["median_relative_step_by_pass"][k], 3), "" if k == 0 else fmt(growth[k - 1], 3)]
                for k in range(summary["passes"])
            ],
        )  # fmt: skip
    text += "\n## The outputs of the two runs\n\n"
    text += table(
        ["with this many passes", "KL from the unperturbed output to the twin's, nats", "top token agrees, %", "next-token loss", "next-token loss of the twin"],
        [[n, f"{d['kl_from_the_unperturbed_output']:.2e}", fmt(100 * d["top_token_agrees"], 2), fmt(d["next_token_loss"], 4), fmt(d["next_token_loss_of_the_twin"], 4)] for n, d in summary["decode"].items()],
    )
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    thresholds = load_thresholds(Path("thresholds.yaml"))  # refuses a file that is not frozen
    rel_eps = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]["twin_rel_eps"]
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    model, tokenizer, loaded_as = load_model(cfg)
    prompts = select_prompts(cfg, tokenizer)
    shipped = cfg["model"]["shipped_passes"]
    extrapolation = cfg["model"].get("training_note") or f"the checkpoint was trained at {shipped} passes; every quantity at another pass count is out of distribution"
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"],
        "twin": cfg["twin"],
        "twin_rel_eps": rel_eps,
        "thresholds": vars(thresholds),
        "thresholds_yaml_sha256": file_sha256(Path("thresholds.yaml")),
        "loaded_as": loaded_as,
        "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts],
        "extrapolation": extrapolation,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device_of(model)), "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(prompts)} prompts, {sum(len(p['input_ids']) for p in prompts)} tokens, {cfg['twin']['passes']} passes, twice")
    for index, prompt in enumerate(prompts):
        target = out_dir / "prompts" / f"{prompt['id']}.json"
        if target.exists() or len(prompt["input_ids"]) < 3:
            continue
        record, arrays = analyse_prompt(model, prompt, cfg["twin"], thresholds, rel_eps)
        np.savez_compressed(out_dir / "raw" / f"{prompt['id']}.npz", **arrays)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(prompts)}] {prompt['id']} ({record['n_tokens']} tokens): {record['seconds']:.0f}s")
    done = [p["id"] for p in prompts if (out_dir / "prompts" / f"{p['id']}.json").exists()]
    summary = json.loads(json.dumps(to_jsonable(summarise(out_dir, done, thresholds.chaos_rate))))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, extrapolation, rel_eps, thresholds.chaos_rate), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
