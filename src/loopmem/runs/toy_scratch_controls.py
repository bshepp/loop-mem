"""The toys' scratch-subspace test again, with controls of the right size (NOTES/decisions.md D79, D81).

    uv run python -m loopmem.runs.toy_scratch_controls configs/phase1_toy_battery.yaml [output folder]

Phase 1 matched every candidate subspace with 20 random subspaces of the same dimension and the same variance, the
variance pooled over the passes. Mean ablation replaces a subspace's content by the mean of one pass, so what it
removes is variance within a pass, and on Inkling the candidates' edits came out 1.4 to 3.5 times as large as their
controls'. This run measures the same candidates of the same pointer-task models on the same prompts against three
kinds of control:

- ``pooled``: the controls of Phase 1, as they were (the same seeds). Their numbers should be those of the battery.
- ``within``: random subspaces matched on the variance within a pass (the mean of the per-pass covariances).
- ``resized``: the Phase 1 control subspaces with every edit rescaled, prompt by prompt, to the size of the
  candidate's edit. Not mean ablation for the control; the comparison per unit of change.

For each: the size of the candidate's edit over its median control's, the four conditions and the verdict, with the
frozen ``scratch_much_less_ratio``. Nothing is fitted and no threshold is touched. One json per model (a model whose
json exists is skipped), then ``summary.json`` and ``tables.md``.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.interventions.memory_tests import scratch_conditions, scratch_verdict
from loopmem.interventions.subspace import captured_variance, matched_random_subspace, orthonormalise, project
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.toy_battery import rounded, scratch_setup
from loopmem.runs.toy_summary import fmt, table
from loopmem.toy.analysis import Loaded, generator, load

KINDS = ("pooled", "within", "resized")
BY_CONSTRUCTION = "antisymmetric_b2_minus_b3"


def edit_sizes(setup: dict, basis: torch.Tensor) -> list[float]:
    """Root-sum-square of what mean ablation removes inside ``basis`` at the query positions, over all prompts: one
    number per state a pass produced (the edits between passes, then the edit of the last state)."""
    states, queries = setup["real_states"], setup["queries"]
    means = states[:, :, queries].mean(dim=(1, 2), keepdim=True)
    removed = project((states[:, :, queries] - means).double(), basis.double())
    return removed.pow(2).sum(dim=(1, 2, 3)).sqrt().tolist()


@torch.no_grad()
def measure(setup: dict, basis: torch.Tensor, match: torch.Tensor | None = None) -> dict:
    """The four measurements for one subspace, as ``section_scratch`` takes them; with ``match`` the edits are
    rescaled to the size of the same edits inside ``match``."""
    loop, clean = setup["loop"], setup["clean"]
    report = scratch_conditions(
        loop, basis.to(clean.dtype), setup["means"], n_passes=setup["passes"], input_state=setup["input_state"], positions=setup["queries"],
        scored=setup["scored"], match=None if match is None else match.to(clean.dtype),
    )  # fmt: skip
    variance = report["state_variance"]
    return {
        "input_variance": report["input_variance"],
        "state_variance_first_passes": variance[1 - loop.first_pass : 3 - loop.first_pass],
        "effect_between_max": max(report["effect_between"]),
        "effect_between": report["effect_between"],
        "effect_last": report["effect_last"],
    }


@torch.no_grad()
def model_report(loaded: Loaded, cfg: dict, much_less: float) -> dict:
    """Every candidate of one pointer-task model against the three kinds of control."""
    c = cfg["scratch"]
    setup = scratch_setup(loaded, cfg)
    pooled = setup["covariance"]
    real = setup["real_states"][:, :, setup["queries"]]
    within = torch.stack([torch.cov(s.flatten(0, 1).double().T) for s in real]).mean(0)  # variance within a pass
    out = {}
    for label, raw in setup["candidates"].items():
        basis = orthonormalise(raw)
        candidate = measure(setup, basis)
        own_sizes = edit_sizes(setup, basis)
        entry: dict = {
            "dim": int(basis.shape[0]),
            "variance_share_pooled": float(captured_variance(pooled, basis) / torch.trace(pooled)),
            "variance_share_within": float(captured_variance(within, basis) / torch.trace(within)),
            "candidate": candidate,
            "last_over_between": candidate["effect_last"] / candidate["effect_between_max"] if candidate["effect_between_max"] > 0 else None,
            "controls": {},
        }
        subspaces = {
            "pooled": [matched_random_subspace(pooled, basis, generator(c["seed"] + i)) for i in range(c["n_controls"])],
            "within": [matched_random_subspace(within, basis, generator(c["seed"] + i)) for i in range(c["n_controls"])],
        }
        subspaces["resized"] = subspaces["pooled"]
        for kind in KINDS:
            controls = [measure(setup, b, match=basis if kind == "resized" else None) for b in subspaces[kind]]
            sizes = np.array([edit_sizes(setup, b) for b in subspaces[kind]])  # of the plain edit, before any rescaling
            keep = ("input_variance", "state_variance_first_passes", "effect_between_max", "effect_last")
            verdict = scratch_verdict(candidate, controls, much_less)
            entry["controls"][kind] = {
                "each": [{key: x[key] for key in keep} for x in controls],
                "effect_between_max": {"min": min(x["effect_between_max"] for x in controls), "max": max(x["effect_between_max"] for x in controls)},
                "effect_last": {"min": min(x["effect_last"] for x in controls), "max": max(x["effect_last"] for x in controls)},
                "input_variance_min": min(x["input_variance"] for x in controls),
                # the candidate's plain edit over the median control's plain edit, per state edited; the last entry is the last state
                "edit_size_ratio": (np.array(own_sizes) / np.median(sizes, axis=0)).tolist(),
                "verdict": verdict,
            }
        out[label] = entry
    return out


def against_battery(report: dict, stored: dict, much_less: float) -> dict:
    """How the ``pooled`` numbers of this run compare with the battery's stored scratch section for the same model."""
    worst, verdicts_same, compared = 0.0, True, 0
    for label, entry in report.items():
        old = stored[label]
        for key in ("effect_between_max", "effect_last", "input_variance"):
            a, b = entry["candidate"][key], old[key]
            worst = max(worst, abs(a - b) / max(abs(b), 1e-6))
            compared += 1
        verdicts_same &= scratch_verdict(old, old["random_controls"]["each"], much_less) == entry["controls"]["pooled"]["verdict"]
    return {"numbers_compared": compared, "largest_relative_difference": worst, "verdicts_identical": verdicts_same}


def summarise(reports: dict) -> dict:
    """The counts the predictions of D81 are scored on."""
    cases = [(model, label, entry) for model, report in reports.items() for label, entry in report["candidates"].items()]
    off = lambda e: max(abs(np.log(r)) for r in e["controls"]["pooled"]["edit_size_ratio"]) > np.log(1.2)  # noqa: E731
    flips = {kind: {"3": 0, "4": 0} for kind in ("within", "resized")}
    for _, _, e in cases:
        base = e["controls"]["pooled"]["verdict"]
        for kind in flips:
            other = e["controls"][kind]["verdict"]
            flips[kind]["3"] += base["3_read_by_next_pass"] != other["3_read_by_next_pass"]
            flips[kind]["4"] += base["4_output_reads_much_less"] != other["4_output_reads_much_less"]
    built = [(m, e) for m, label, e in cases if label == BY_CONSTRUCTION]
    others = [(m, label, e) for m, label, e in cases if label != BY_CONSTRUCTION]
    ratios = [r for _, _, e in cases for r in e["controls"]["pooled"]["edit_size_ratio"]]
    found = {
        "models": len(reports),
        "candidates": len(cases),
        "A1": {
            "numbers_compared": sum(r["against_battery"]["numbers_compared"] for r in reports.values()),
            "largest_relative_difference": max(r["against_battery"]["largest_relative_difference"] for r in reports.values()),
            "verdicts_identical": all(r["against_battery"]["verdicts_identical"] for r in reports.values()),
        },
        "A2": {
            "candidates_with_an_edit_more_than_20_percent_off_its_median_pooled_control": sum(off(e) for _, _, e in cases),
            "candidates": len(cases),
            "edit_size_ratio_pooled": {"median": float(np.median(ratios)), "min": min(ratios), "max": max(ratios)},
            "edit_size_ratio_within": {
                "median": float(np.median([r for _, _, e in cases for r in e["controls"]["within"]["edit_size_ratio"]])),
                "min": min(r for _, _, e in cases for r in e["controls"]["within"]["edit_size_ratio"]),
                "max": max(r for _, _, e in cases for r in e["controls"]["within"]["edit_size_ratio"]),
            },
        },
        "A3": {kind: {"models_with_the_subspace": len(built), "accepted_in": sorted(m for m, e in built if e["controls"][kind]["verdict"]["qualifies"])} for kind in KINDS},
        "A4": {kind: sorted(f"{m}:{label}" for m, label, e in others if e["controls"][kind]["verdict"]["qualifies"]) for kind in KINDS},
        "A5": {kind: {**counts, "of": len(cases)} for kind, counts in flips.items()},
        "conditions_passed": {
            kind: {key: sum(e["controls"][kind]["verdict"][key] for _, _, e in cases) for key in ("1_low_variance_in_input", "3_read_by_next_pass", "4_output_reads_much_less", "qualifies")}
            for kind in KINDS
        },
    }
    return rounded(json.loads(json.dumps(found, default=lambda x: x.item())), 8)  # plain numbers, ready for json


def tables(reports: dict, summary: dict, much_less: float) -> str:
    yes = lambda flag: "yes" if flag else "no"  # noqa: E731
    span = lambda d: f"{fmt(d['min'], 3)} to {fmt(d['max'], 3)}"  # noqa: E731
    rows = []
    for model, report in reports.items():
        for label, e in report["candidates"].items():
            c = e["controls"]
            ratios = c["pooled"]["edit_size_ratio"]
            rows.append(
                [
                    model, label, e["dim"], f"{fmt(min(ratios), 2)} to {fmt(max(ratios), 2)}", f"{fmt(min(c['within']['edit_size_ratio']), 2)} to {fmt(max(c['within']['edit_size_ratio']), 2)}",
                    fmt(e["candidate"]["effect_between_max"], 3), *(span(c[kind]["effect_between_max"]) for kind in KINDS),
                    fmt(e["candidate"]["effect_last"], 3), *(span(c[kind]["effect_last"]) for kind in KINDS),
                    *(" ".join(yes(c[kind]["verdict"][key])[0] for key in ("1_low_variance_in_input", "2_variance_appears_in_loop", "3_read_by_next_pass", "4_output_reads_much_less")) + (" *" if c[kind]["verdict"]["qualifies"] else "") for kind in KINDS),
                ]
            )  # fmt: skip
    s = summary
    text = (
        "# The toys' scratch-subspace test with controls of the right size\n\nGenerated by `loopmem.runs.toy_scratch_controls`. "
        f"{s['models']} pointer-task models, {s['candidates']} candidate subspaces, 20 controls each. Condition 4 uses the frozen ratio {much_less}. "
        "Controls: `pooled` are those of Phase 1 (variance matched over all passes together); `within` are matched on the variance within a pass; "
        "`resized` are the Phase 1 subspaces with each edit rescaled to the size of the candidate's edit. The edit-size ratio is the candidate's "
        "plain edit over its median control's, range over the states edited. In the last three columns: conditions 1 to 4 as y or n, and * if the "
        "subspace qualifies.\n\n"
    )
    text += table(
        ["model", "candidate subspace", "dim", "edit-size ratio, pooled controls", "edit-size ratio, within-pass controls", "3: effect between passes",
         "controls: pooled", "within", "resized", "4: effect at the output", "controls: pooled", "within", "resized", "verdict: pooled", "within", "resized"],
        rows,
    )  # fmt: skip
    a2 = s["A2"]
    text += "\n## Against the predictions\n\n"
    text += table(
        ["", "Number"],
        [
            ["A1: this run's pooled numbers against the battery's", f"largest relative difference {fmt(s['A1']['largest_relative_difference'], 6)} over {s['A1']['numbers_compared']} numbers; verdicts identical: {yes(s['A1']['verdicts_identical'])}"],
            ["A2: candidates whose edit is more than 20% off its median pooled control's, at some state", f"{a2['candidates_with_an_edit_more_than_20_percent_off_its_median_pooled_control']} of {a2['candidates']}"],
            ["edit-size ratio with pooled controls: median (range)", f"{fmt(a2['edit_size_ratio_pooled']['median'], 2)} ({fmt(a2['edit_size_ratio_pooled']['min'], 2)} to {fmt(a2['edit_size_ratio_pooled']['max'], 2)})"],
            ["edit-size ratio with within-pass controls: median (range)", f"{fmt(a2['edit_size_ratio_within']['median'], 2)} ({fmt(a2['edit_size_ratio_within']['min'], 2)} to {fmt(a2['edit_size_ratio_within']['max'], 2)})"],
            *[[f"A3: models that accept the by-construction subspace, {kind} controls", f"{len(s['A3'][kind]['accepted_in'])} of {s['A3'][kind]['models_with_the_subspace']}" + (f" ({', '.join(s['A3'][kind]['accepted_in'])})" if s["A3"][kind]["accepted_in"] else "")] for kind in KINDS],
            *[[f"A4: other candidates that qualify, {kind} controls", f"{len(s['A4'][kind])}" + (f" ({', '.join(s['A4'][kind])})" if s["A4"][kind] else "")] for kind in KINDS],
            *[[f"A5: verdicts that change from pooled to {kind} controls, condition 3 and condition 4", f"{s['A5'][kind]['3']} and {s['A5'][kind]['4']} of {s['A5'][kind]['of']} each"] for kind in ("within", "resized")],
            *[[f"conditions passed with {kind} controls: 1, 3, 4, all four", ", ".join(str(v) for v in s["conditions_passed"][kind].values())] for kind in KINDS],
        ],
    )  # fmt: skip
    return text


def main(config_path: str, output: str | None = None) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    base = Path(cfg["output_dir"])
    out = Path(output) if output else base / "scratch_controls_v1"
    (out / "models").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", 3) * 2)
    much_less = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]["scratch_much_less_ratio"]
    manifest = json.loads((base / "train_manifest.json").read_text(encoding="utf-8"))["models"]
    commit = git_commit()
    reports = {}
    for model_id, entry in manifest.items():
        spec = entry["spec"]
        if spec["task"] != "ptr" or spec["arch"] not in ("iter", "msg"):
            continue
        target = out / "models" / f"{model_id}.json"
        if not target.exists():
            t0 = time.time()
            report = model_report(load(Path(entry["checkpoint"])), cfg, much_less)
            stored = json.loads((base / "battery" / f"{model_id}.json").read_text(encoding="utf-8"))["sections"]["scratch"]
            result = {
                "id": model_id,
                "git_commit": commit,
                "config_sha256": file_sha256(Path(config_path)),
                "checkpoint_sha256": file_sha256(Path(entry["checkpoint"])),
                "much_less": much_less,
                "candidates": rounded(report, 8),
                "against_battery": against_battery(report, stored, much_less),
                "seconds": round(time.time() - t0, 1),
            }
            target.write_text(json.dumps(result), encoding="utf-8", newline="\n")
            log(f"{model_id}: {len(report)} candidates, {result['seconds']:.0f}s; against the battery: {result['against_battery']}")
        reports[model_id] = json.loads(target.read_text(encoding="utf-8"))
    summary = summarise(reports)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out / "tables.md").write_text(tables(reports, summary, much_less), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
