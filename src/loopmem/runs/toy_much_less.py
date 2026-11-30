"""Choose the "much less" cut-off of the scratch-subspace test by the rule in ``thresholds.yaml``.

    uv run python -m loopmem.runs.toy_much_less results/phase1

Reads the scratch sections of ``battery/*.json`` and writes ``much_less_fit.json``. The cases are candidate subspaces
whose status follows from how the toy model is built, not from a measurement:

* ``antisymmetric_b2_minus_b3`` (msg): the output layers take b2 + b3, so they cannot read it at all. Much less.
* ``answer_at_last_pass``: the subspace a linear probe for the final answer reads in the last state. Declared in
  advance as read by the output layers. Not much less.
* ``symmetric_b2_plus_b3`` (msg): everything the output layers read of the state. Not much less. This case was added
  after the first two models had been previewed; the fit is therefore reported with and without it, and the cut-off
  is taken from the set declared in advance.

Models with an even seed are for fitting, models with an odd seed are held out, as for the trajectory classes.
"""

import json
import sys
from pathlib import Path

import numpy as np

from loopmem.metrics.threshold_fit import fit_cutoff
from loopmem.runs.common import git_commit

GRID = [0.05, 0.1, 0.2, 0.33, 0.5]  # thresholds.yaml: selection_rule.subspace_tests.much_less
DECLARED = {"antisymmetric_b2_minus_b3": True, "answer_at_last_pass": False}
ADDED_LATER = {"symmetric_b2_plus_b3": False}


def cases(out_dir: Path, status: dict) -> list[dict]:
    manifest = json.loads((out_dir / "train_manifest.json").read_text(encoding="utf-8"))["models"]
    rows = []
    for path in sorted((out_dir / "battery").glob("*.json")):
        scratch = json.loads(path.read_text(encoding="utf-8"))["sections"].get("scratch")
        if not scratch:
            continue
        seed = manifest[path.stem]["spec"]["seed"]
        for label, much_less in status.items():
            if label not in scratch:
                continue
            e = scratch[label]
            rows.append(
                {
                    "model": path.stem,
                    "candidate": label,
                    "split": "fit" if seed % 2 == 0 else "held_out",
                    "much_less_by_construction": much_less,
                    "effect_between_max": e["effect_between_max"],
                    "effect_last": e["effect_last"],
                    "ratio": e["last_over_between"],  # None when ablating between passes had no effect at all
                }
            )
    return rows


def fit(rows: list[dict]) -> dict:
    usable = [r for r in rows if r["ratio"] is not None]
    result = fit_cutoff(
        np.array([r["ratio"] for r in usable], dtype=float),
        np.array([r["much_less_by_construction"] for r in usable], dtype=bool),
        np.array([r["split"] for r in usable], dtype=object),
        GRID,
    )
    result["by_cutoff"] = {str(k): v for k, v in result["by_cutoff"].items()}
    result["n_cases"] = len(usable)
    result["left_out_no_effect_between_passes"] = [f"{r['model']}:{r['candidate']}" for r in rows if r["ratio"] is None]
    return result


def main(out_dir: str) -> None:
    out = Path(out_dir)
    declared = cases(out, DECLARED)
    with_added = cases(out, {**DECLARED, **ADDED_LATER})
    report = {
        "git_commit": git_commit(),
        "grid": GRID,
        "declared_in_advance": fit(declared),
        "with_case_added_after_preview": fit(with_added),
        "cases": with_added,
    }
    report["cutoff"] = report["declared_in_advance"]["cutoff"]
    (out / "much_less_fit.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    for name in ("declared_in_advance", "with_case_added_after_preview"):
        r = report[name]
        print(f"{name}: cutoff {r['cutoff']} fit {r['fit_score']:.3f} held out {r['held_out_score']:.3f} tied {r['n_tied']}/{len(GRID)} cases {r['n_cases']}")
    for row in with_added:
        print(f"  {row['model']:22s} {row['candidate']:28s} {row['split']:8s} between {row['effect_between_max']:.4g} last {row['effect_last']:.4g} ratio {row['ratio']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
