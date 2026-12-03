"""The frozen trajectory classes on the stored states of a capture (NOTES/decisions.md D93).

    uv run python -m loopmem.runs.inkling_classes results/phase4/inkling_pass33_v1

No model is loaded. A capture stores, for a seeded sample of positions, the state after every pass (both block
sums). Each such position is one trajectory. The classifier of LOOPMEM.md section 5 is applied to it with the
thresholds frozen in ``thresholds.yaml``, in two forms of the state: as stored, and as the next pass reads it (each
block sum normalised). First positions are left out, as everywhere else.

A *window* of w passes is what the classifier is allowed to see: the states after passes 1 to w. No twin run was
made (a second run from a perturbed state), so the class "chaotic" cannot be assigned here; this is said in the
output. Next to the classes, without any threshold: by pass, the median relative step and the median relative
distance to the state two, three and six passes earlier (how exact a return is).

Passes beyond the count the checkpoint was trained with are EXTRAPOLATION; the label comes from the capture's
manifest. Writes ``classes.json`` and ``classes.md`` into the folder.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from loopmem.interventions.counter_swap import reader_view
from loopmem.metrics.classify import Thresholds, load_thresholds
from loopmem.metrics.run_analysis import STATISTICS, analyse_run
from loopmem.runs.toy_summary import fmt, table

FORMS = ("state", "reader_view")
LABELS = ("converged", "cyclic", "chaotic", "drifting", "unclassified")
LAGS = (1, 2, 3, 6)
WINDOWS = (8, 16, 32, 64, 128)


def return_by_pass(states: torch.Tensor, lag: int) -> np.ndarray:
    """``|S_k - S_{k-lag}| / |S_{k-lag}|`` for every pass k, ``[passes, positions]``, NaN where there is no such
    earlier state."""
    out = np.full(tuple(states.shape[:2]), np.nan)
    if lag < states.shape[0]:
        distance = torch.linalg.vector_norm(states[lag:] - states[:-lag], dim=-1) / torch.linalg.vector_norm(states[:-lag], dim=-1)
        out[lag:] = distance.double().numpy()
    return out


def analyse(folder: Path, thresholds: Thresholds) -> dict:
    """Classes, rules met and statistics per window, and the returns by pass, for both forms of the state."""
    found = {form: {"labels": {}, "rules": {}, "statistics": {}, "returns": {lag: [] for lag in LAGS}} for form in FORMS}
    categories, prompts, passes, windows = [], 0, None, []
    for path in sorted((folder / "raw").glob("*.npz")):
        if path.stem == "message_means":
            continue
        with np.load(path) as arrays:
            positions, states = arrays["sample/positions"], arrays["sample/states"]
        keep = positions != 0
        if not keep.any():
            continue
        states = torch.from_numpy(states[:, keep]).float()
        if passes is None:
            passes = states.shape[0]
            windows = [w for w in WINDOWS if w < passes] + [passes]
        record = folder / "prompts" / f"{path.stem}.json"
        category = json.loads(record.read_text(encoding="utf-8")).get("category", "") if record.exists() else ""
        categories += [category] * int(keep.sum())
        prompts += 1
        hidden = states.shape[-1] // 2
        for form in FORMS:
            x = states if form == "state" else reader_view(states, hidden)
            run = analyse_run(x, None, first_pass=1, report_passes=[1], windows=windows, thresholds=thresholds)
            f = found[form]
            for w in run["labels"]:
                f["labels"].setdefault(w, []).append(run["labels"][w])
                for name, holds in run["rules_met"][w].items():
                    f["rules"].setdefault(w, {}).setdefault(name, []).append(holds)
                for name in STATISTICS:
                    f["statistics"].setdefault(w, {}).setdefault(name, []).append(run["statistics"][w][name])
            for lag in LAGS:
                f["returns"][lag].append(return_by_pass(x, lag))
    if passes is None:
        raise ValueError(f"no stored states in {folder / 'raw'}")
    categories = np.array(categories)
    out = {"passes": passes, "positions": len(categories), "prompts": prompts, "windows": windows, "forms": {}}
    for form, f in found.items():
        by_window = {}
        for w in windows:
            if w not in f["labels"]:
                continue  # too few states for the tail
            labels = np.concatenate(f["labels"][w])
            entry = {
                "share": {name: float(np.mean(labels == name)) for name in LABELS},
                "rule_met": {name: float(np.mean(np.concatenate(holds))) for name, holds in f["rules"][w].items()},
                "median": {name: float(np.nanmedian(np.concatenate(values))) for name, values in f["statistics"][w].items() if name != "separation_rate"},
            }
            if w == windows[-1]:
                entry["share_by_category"] = {c: {name: float(np.mean(labels[categories == c] == name)) for name in LABELS} for c in sorted(set(categories))}
            by_window[w] = entry
        medians = {}
        for lag in LAGS:
            joined = np.concatenate(f["returns"][lag], axis=1)  # [passes, positions]
            medians[lag] = [None if np.isnan(row).all() else float(np.nanmedian(row)) for row in joined]
        out["forms"][form] = {"windows": by_window, "median_return_by_pass": medians}
    return out


def tables(result: dict) -> str:
    t = result["thresholds"]
    text = (
        "# Trajectory classes from stored states\n\nGenerated by `loopmem.runs.inkling_classes`. No model was run. "
        f"**EXTRAPOLATION:** {result.get('extrapolation') or 'passes beyond the trained count are out of distribution'}. "
        f"{result['positions']} positions on {result['prompts']} prompts (a seeded sample; first positions left out), {result['passes']} passes. "
        f"Frozen thresholds: a criterion must hold over the last {t['tail']} steps; converged: relative step below {t['converged_step']}; cyclic: relative "
        f"distance to the state 2 to {t['max_lag']} passes earlier below {t['converged_step']}; drifting: cosine between consecutive updates above "
        f"{t['drift_update_cosine']} and smallest over largest update above {t['drift_step_ratio']}. **No twin run was made, so no trajectory can be "
        "called chaotic here.** A window of w passes is what the classifier sees: the states after passes 1 to w.\n"
    )
    names = {"state": "The state as stored (both block sums)", "reader_view": "The state as the next pass reads it (each block sum normalised)"}
    for form, f in result["forms"].items():
        text += f"\n## {names[form]}\n\n"
        rows = [
            [w, *(fmt(100 * e["share"][name], 1) for name in ("converged", "cyclic", "drifting", "unclassified")), fmt(e["median"]["step"], 3), fmt(e["median"]["return_distance"], 3),
             fmt(e["median"]["update_cosine"], 2)]
            for w, e in f["windows"].items()
        ]  # fmt: skip
        text += table(
            ["window (passes)", "converged, %", "cyclic, %", "drifting, %", "unclassified, %", "median largest step in the tail", "median best return in the tail (lags 2 to 8)",
             "median smallest update cosine in the tail"],
            rows,
        )  # fmt: skip
        returns = f["median_return_by_pass"]
        text += "\nMedian over positions, by pass, of the relative distance to an earlier state:\n\n"
        text += table(
            ["pass", *("to the pass before (the step)" if lag == 1 else f"to {lag} passes before" for lag in returns)],
            [[k + 1, *(fmt(returns[lag][k], 3) if returns[lag][k] is not None else "" for lag in returns)] for k in range(result["passes"])],
        )
    return text


def main(folder: str, thresholds_path: str = "thresholds.yaml") -> None:
    path = Path(folder)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    thresholds = load_thresholds(Path(thresholds_path))  # refuses a file that is not frozen
    result = analyse(path, thresholds)
    result.update(run=manifest["run_id"], extrapolation=manifest.get("extrapolation"), thresholds=vars(thresholds), twin="none: the class chaotic cannot be assigned")
    result = json.loads(json.dumps(result))  # keys as text, as they are read back
    (path / "classes.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    text = tables(result)
    (path / "classes.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
