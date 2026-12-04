"""Is Inkling's round of three exact once its expert choices repeat? (NOTES/decisions.md D116.)

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_periodic_routing configs/<run>.yaml

Past its three trained passes Inkling 2 Mini goes round them again and again, but not exactly: after 33 passes
the state is still 12% away from where it was three passes earlier, and under the frozen thresholds 3.5% of
positions are cyclic (D95, D98). The routing test (D114) showed that the hard choice of experts is the one
thing that separates two nearby runs. The same choice could be what keeps the round from closing: if the experts
of pass k and of pass k + 3 differ at a position, the state cannot return there.

So every prompt is run twice to the configured number of passes:

- **free**: as the model runs;
- **periodic routing**: passes 1 to 6 as the model runs them, and from pass 7 on every core layer is made to use
  the experts of the pass three before it (so the experts of passes 4, 5 and 6 repeat for ever; the mixing weights
  remain each pass's own).

For both: the relative distance of every state to the state three passes earlier, the relative step, the frozen
classifier's class of every position (no twin: "chaotic" is not assigned), how often the free run's experts differ
from those three passes earlier, and the next-token loss at chosen pass counts. First positions left out.

EXTRAPOLATION: every pass count but the trained one is out of distribution. Outputs: ``prompts/<id>.json``,
``raw/<id>.npz``, ``summary.json``, ``tables.md``, ``manifest.json``; the run resumes.
"""

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.hooks.inkling_capture import run_recorded, step_recorded
from loopmem.metrics.classify import load_thresholds
from loopmem.metrics.run_analysis import analyse_run
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, load_model, select_prompts, to_jsonable
from loopmem.runs.inkling_twin_routing import differ
from loopmem.runs.toy_summary import fmt, table

LABELS = ("converged", "cyclic", "chaotic", "drifting", "unclassified")
PERIOD, TEMPLATE_FROM = 3, 4  # the experts of passes 4, 5 and 6 are the ones repeated


@torch.no_grad()
def analyse_prompt(model, prompt: dict, c: dict, thresholds) -> tuple[dict, dict]:
    t0 = time.time()
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))
    loop = inkling_loop.bind(model, ids[None])
    passes = c["passes"]
    free, records = run_recorded(loop, passes)  # [passes, 1, positions, dim]; record k is pass k + 1
    start = TEMPLATE_FROM + PERIOD - 1  # the last pass run freely in the periodic run
    periodic = list(free[:start])
    for k in range(start, passes):  # pass k + 1 reads the state of pass k, with the experts of pass k + 1 - 3
        template = records[TEMPLATE_FROM - 1 + (k + 1 - TEMPLATE_FROM) % PERIOD]["experts"]
        periodic.append(step_recorded(loop, periodic[-1], k, forced_experts=template)[0])
    periodic = torch.stack(periodic)
    lag = lambda x: (torch.linalg.vector_norm((x[PERIOD:] - x[:-PERIOD])[:, 0, 1:].double(), dim=-1) / torch.linalg.vector_norm(x[:-PERIOD, 0, 1:].double(), dim=-1)).cpu().numpy()  # noqa: E731
    step = lambda x: (torch.linalg.vector_norm((x[1:] - x[:-1])[:, 0, 1:].double(), dim=-1) / torch.linalg.vector_norm(x[:-1, 0, 1:].double(), dim=-1)).cpu().numpy()  # noqa: E731
    # how often the free run chooses other experts than three passes earlier: [passes - 3, positions - 1]
    changed = torch.stack([differ(records[k]["experts"], records[k - PERIOD]["experts"]).any(dim=0) for k in range(PERIOD, passes)])[:, 1:].cpu().numpy()
    arrays = {"free/return": lag(free).astype(np.float32), "periodic/return": lag(periodic).astype(np.float32), "free/step": step(free).astype(np.float32), "periodic/step": step(periodic).astype(np.float32), "free/experts_changed": changed}
    record = {"id": prompt["id"], "category": prompt["category"], "n_tokens": len(prompt["input_ids"]), "positions": len(prompt["input_ids"]) - 1, "passes": passes, "loss": {}, "labels": {}}
    loss = lambda state: float(-torch.log_softmax(loop.readout(state)[0].double(), dim=-1)[1:-1].gather(-1, ids[2:, None]).sum())  # noqa: E731
    for name, states in (("free", free), ("periodic", periodic)):
        record["loss"][name] = {n: loss(states[n - 1]) for n in c["decode_pass_counts"] if n <= passes}
        run = analyse_run(states[:, 0, 1:].float(), None, first_pass=1, report_passes=[1], windows=[passes], thresholds=thresholds)
        codes = np.array([LABELS.index(x) for x in run["labels"][passes]], dtype=np.int8)
        arrays[f"{name}/labels"] = codes
        record["labels"][name] = {label: int((codes == i).sum()) for i, label in enumerate(LABELS)}
    record["loss_positions"] = len(prompt["input_ids"]) - 2
    record["seconds"] = round(time.time() - t0, 1)
    return record, arrays


def summarise(out_dir: Path, ids: list[str]) -> dict:
    records = [json.loads((out_dir / "prompts" / f"{i}.json").read_text(encoding="utf-8")) for i in ids]
    raw = [np.load(out_dir / "raw" / f"{i}.npz") for i in ids]
    out: dict = {"prompts": len(ids), "positions": int(sum(r["positions"] for r in records)), "passes": records[0]["passes"] if records else 0}
    weight = sum(r["loss_positions"] for r in records)
    for name in ("free", "periodic"):
        back = np.concatenate([z[f"{name}/return"] for z in raw], axis=1)  # [passes - 3, positions]; row i is pass i + 4
        steps = np.concatenate([z[f"{name}/step"] for z in raw], axis=1)
        codes = np.concatenate([z[f"{name}/labels"] for z in raw])
        out[name] = {
            "median_return_after_three_passes_by_pass": np.median(back, axis=1).tolist(),
            "share_of_positions_returning_within_1_percent_at_the_last_pass": float((back[-1] < 0.01).mean()),
            "median_step_by_pass": np.median(steps, axis=1).tolist(),
            "classes_at_the_last_pass": {label: float(np.mean(codes == i)) for i, label in enumerate(LABELS)},
            "next_token_loss_by_pass_count": {n: sum(r["loss"][name][n] for r in records) / weight for n in records[0]["loss"][name]},
        }
    changed = np.concatenate([z["free/experts_changed"] for z in raw], axis=1)
    out["free"]["share_of_positions_whose_experts_differ_from_three_passes_before_by_pass"] = changed.mean(axis=1).tolist()
    for z in raw:
        z.close()
    return out


def tables(summary: dict, extrapolation: str) -> str:
    free, periodic = summary["free"], summary["periodic"]
    text = (
        "# Is the round of three exact once the expert choices repeat?\n\nGenerated by `loopmem.runs.inkling_periodic_routing`. "
        f"**EXTRAPOLATION:** {extrapolation}. {summary['positions']} positions on {summary['prompts']} prompts (first positions left out), {summary['passes']} passes, float32. "
        "Free: as the model runs. Periodic routing: from pass 7 on every core layer uses the experts of the pass three before it. "
        "Classes by the frozen thresholds, without a twin.\n\n"
    )
    text += table(
        ["at the last pass", "free", "periodic routing"],
        [
            ["median distance to the state three passes before", fmt(free["median_return_after_three_passes_by_pass"][-1], 4), fmt(periodic["median_return_after_three_passes_by_pass"][-1], 4)],
            ["positions returning within 1%, %", fmt(100 * free["share_of_positions_returning_within_1_percent_at_the_last_pass"], 1), fmt(100 * periodic["share_of_positions_returning_within_1_percent_at_the_last_pass"], 1)],
            *[[f"{label}, %", fmt(100 * free["classes_at_the_last_pass"][label], 1), fmt(100 * periodic["classes_at_the_last_pass"][label], 1)] for label in ("converged", "cyclic", "unclassified")],
        ],
    )
    text += "\nBy pass (medians over positions):\n\n"
    back_f, back_p, changed = free["median_return_after_three_passes_by_pass"], periodic["median_return_after_three_passes_by_pass"], free["share_of_positions_whose_experts_differ_from_three_passes_before_by_pass"]
    text += table(
        ["pass", "free: distance to three passes before", "periodic routing: the same", "free: positions whose experts differ from three passes before, %"],
        [[k + 4, fmt(back_f[k], 4), fmt(back_p[k], 4), fmt(100 * changed[k], 1)] for k in range(len(back_f))],
    )
    text += "\nNext-token loss:\n\n"
    counts = list(free["next_token_loss_by_pass_count"])
    text += table(["passes", *counts], [["free", *(fmt(free["next_token_loss_by_pass_count"][n], 3) for n in counts)], ["periodic routing", *(fmt(periodic["next_token_loss_by_pass_count"][n], 3) for n in counts)]])
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    thresholds = load_thresholds(Path("thresholds.yaml"))
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    model, tokenizer, loaded_as = load_model(cfg)
    prompts = select_prompts(cfg, tokenizer)
    shipped = cfg["model"]["shipped_passes"]
    extrapolation = cfg["model"].get("training_note") or f"the checkpoint was trained at {shipped} passes; every quantity at another pass count is out of distribution"
    c = cfg["periodic"]
    manifest = {
        "run_id": cfg["run_id"], "config": config_path, "config_sha256": file_sha256(Path(config_path)), "git_commit": git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"], "periodic": c, "loaded_as": loaded_as, "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts], "extrapolation": extrapolation,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device_of(model)), "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None},
    }  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(prompts)} prompts, {c['passes']} passes, two runs each")
    for index, prompt in enumerate(prompts):
        target = out_dir / "prompts" / f"{prompt['id']}.json"
        if target.exists() or len(prompt["input_ids"]) < 3:
            continue
        record, arrays = analyse_prompt(model, prompt, c, thresholds)
        np.savez_compressed(out_dir / "raw" / f"{prompt['id']}.npz", **arrays)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(prompts)}] {prompt['id']} ({record['n_tokens']} tokens): {record['seconds']:.0f}s, cyclic {record['labels']['free']['cyclic']} free, {record['labels']['periodic']['cyclic']} periodic")
    done = [p["id"] for p in prompts if (out_dir / "prompts" / f"{p['id']}.json").exists()]
    summary = json.loads(json.dumps(to_jsonable(summarise(out_dir, done))))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, extrapolation), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
