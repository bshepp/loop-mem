"""The published limiting-behaviour detector on the series a Huginn run kept, next to our classifier.

    uv run python -m loopmem.runs.huginn_published_detector results/phase2/gpu_v1

Reads ``series/<prompt>.npz`` (one minus the cosine to the state after 128 and after 512 recurrences, for every
recurrence and position) and ``prompts/<prompt>.json`` (our classes), and writes ``published_detector.json`` and
``published_detector.md`` into the run directory. No model is loaded.

For each final recurrence and each closeness threshold: how many positions the published rule gives each label,
in how many prompts at least one position is not a fixed point, and how its verdict falls against ours at the same
window. The first position of every prompt (the begin-of-text token) is left out, as everywhere in Phase 2.

The settings are the published ones: a lookback of 32 and a fraction of 0.9, with the closeness of the paper (0.05)
and of the notebook in the authors' repository (0.01). See ``loopmem.metrics.published_detector``.
"""

import json
import sys
from pathlib import Path

import numpy as np

from loopmem.metrics.published_detector import LABELS, classify_cosine_series, window_before

LOOKBACK = 32
FRACTION = 0.9
CLOSENESS = (0.05, 0.01)


def analyse(run_dir: Path, closeness: tuple = CLOSENESS, lookback: int = LOOKBACK, fraction: float = FRACTION) -> dict:
    out: dict = {"lookback": lookback, "fixed_point_fraction": fraction, "settings": {}}
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "prompts").glob("*.json"))}
    series = {p.stem: p for p in sorted((run_dir / "series").glob("*.npz"))}
    names = [name for name in records if name in series]
    out["n_prompts"] = len(names)
    out["prompts_without_series"] = sorted(set(records) - set(series))
    for name in names:
        with np.load(series[name]) as data:
            arrays = {key: data[key] for key in data.files if key.startswith("one_minus_cosine_to_")}
        record = records[name]
        for key, array in arrays.items():
            final = int(key.rsplit("_", 1)[1])
            ours = record["labels"].get(str(final))
            for c in closeness:
                entry = out["settings"].setdefault(
                    f"final{final}_closeness{c}",
                    {
                        "final": final, "closeness": c, "positions": 0, "prompts": 0, "prompts_with_other_than_fixed_point": 0,
                        "labels": dict.fromkeys(LABELS, 0), "by_category": {},
                        "against_ours": {"ours_converged": dict.fromkeys(LABELS, 0), "ours_not_converged": dict.fromkeys(LABELS, 0)},
                        "other_than_fixed_point": [],
                    },
                )  # fmt: skip
                found = classify_cosine_series(window_before(array, lookback)[:, 1:], c, fraction)
                labels = found["label"]
                entry["positions"] += len(labels)
                entry["prompts"] += 1
                entry["prompts_with_other_than_fixed_point"] += int((labels != "fixed_point").any())
                by = entry["by_category"].setdefault(record["category"], {"positions": 0, "other_than_fixed_point": 0, "prompts": 0, "prompts_with": 0})
                by["positions"] += len(labels)
                by["other_than_fixed_point"] += int((labels != "fixed_point").sum())
                by["prompts"] += 1
                by["prompts_with"] += int((labels != "fixed_point").any())
                for index, label in enumerate(labels):
                    entry["labels"][label] += 1
                    if ours is not None:
                        side = "ours_converged" if ours[index + 1] == "converged" else "ours_not_converged"
                        entry["against_ours"][side][label] += 1
                    if label != "fixed_point":
                        entry["other_than_fixed_point"].append(
                            {
                                "prompt": name, "position": index + 1, "label": label, "ours": None if ours is None else ours[index + 1],
                                "n_close": int(found["n_close"][index]), "amplitude": float(found["amplitude"][index]),
                                "frequency": float(found["frequency"][index]), "gradient": float(found["gradient"][index]),
                            }
                        )  # fmt: skip
    return out


def percent(part: int, whole: int) -> str:
    return "n/a" if not whole else f"{100 * part / whole:.2f}%"


def tables(result: dict) -> str:
    lines = [
        "# The published detector on this run's series",
        "",
        f"{result['n_prompts']} prompts. Lookback {result['lookback']} recurrences before the final one, fixed-point fraction "
        f"{result['fixed_point_fraction']}. The first position of every prompt is left out. `[measured]`",
        "",
        "| Final recurrence | Closeness | Positions | Fixed point | Orbit | Slider | Unknown | Not a fixed point | Prompts with one |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in result["settings"].values():
        labels, n = entry["labels"], entry["positions"]
        other = n - labels["fixed_point"]
        lines.append(
            f"| {entry['final']} | {entry['closeness']} | {n} | {labels['fixed_point']} | {labels['orbit']} | {labels['slider']} | "
            f"{labels['unknown']} | {other} ({percent(other, n)}) | {entry['prompts_with_other_than_fixed_point']} of {entry['prompts']} "
            f"({percent(entry['prompts_with_other_than_fixed_point'], entry['prompts'])}) |"
        )
    lines += [
        "",
        "## Against our classifier at the same window",
        "",
        "| Final recurrence | Closeness | Ours: converged | of those, published: not a fixed point | Ours: not converged | of those, published: fixed point |",
        "|---|---|---|---|---|---|",
    ]
    for entry in result["settings"].values():
        yes, no = entry["against_ours"]["ours_converged"], entry["against_ours"]["ours_not_converged"]
        n_yes, n_no = sum(yes.values()), sum(no.values())
        lines.append(
            f"| {entry['final']} | {entry['closeness']} | {n_yes} | {n_yes - yes['fixed_point']} ({percent(n_yes - yes['fixed_point'], n_yes)}) | "
            f"{n_no} | {no['fixed_point']} ({percent(no['fixed_point'], n_no)}) |"
        )
    lines += ["", "## By category (not a fixed point: positions, prompts)", "", "| Final | Closeness | Category | Positions | Not a fixed point | Prompts with one |", "|---|---|---|---|---|---|"]
    for entry in result["settings"].values():
        for category, by in entry["by_category"].items():
            lines.append(
                f"| {entry['final']} | {entry['closeness']} | {category} | {by['positions']} | {by['other_than_fixed_point']} "
                f"({percent(by['other_than_fixed_point'], by['positions'])}) | {by['prompts_with']} of {by['prompts']} |"
            )
    return "\n".join(lines) + "\n"


def main(run_dir: str) -> None:
    directory = Path(run_dir)
    result = analyse(directory)
    (directory / "published_detector.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    (directory / "published_detector.md").write_text(tables(result), encoding="utf-8", newline="\n")
    print(tables(result))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
