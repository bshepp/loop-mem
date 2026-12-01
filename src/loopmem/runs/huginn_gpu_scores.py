"""The numbers the predictions of NOTES/decisions.md D59 are scored on, from the files of the Huginn GPU runs.

    uv run python -m loopmem.runs.huginn_gpu_scores results/phase2/gpu_v1 [results/phase2/gpu_bf16_v1]

No model is loaded. Reads the per-prompt records (and ``published_detector.json`` if
``loopmem.runs.huginn_published_detector`` has been run), writes ``d59_scores.json`` and ``d59_scores.md`` into
the first directory. The first position of every prompt is left out, as everywhere in Phase 2.

- G2: positions our classifier does not call converged at the last window, and prompts with at least one, in all
  and by category and prompt length.
- G3: what the published detector calls the same positions (closeness 0.05, final recurrence 128).
- G4: mean and median relative step at recurrence 32.
- G5 (with a second directory, the bf16 run): the step at 32 and later in both precisions, on the prompts both
  runs have.
"""

import json
import sys
from pathlib import Path

import numpy as np

LENGTHS = ((0, 16), (17, 48), (49, 96), (97, 100000))


def load(directory: Path) -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((directory / "prompts").glob("*.json"))}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share of k in n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float((p + z * z / (2 * n)) / d - half), float((p + z * z / (2 * n)) / d + half))


def unsettled(records: dict, window: str) -> dict:
    """G2: how many positions are not labelled converged at ``window``, and in how many prompts."""

    def empty() -> dict:
        return {"prompts": 0, "prompts_with": 0, "positions": 0, "not_converged": 0, "labels": {}}

    out = {"window": int(window), "all": empty(), "by_category": {}, "by_length": {}}
    for r in records.values():
        if window not in r["labels"]:
            continue
        labels = r["labels"][window][1:]
        low, high = next(b for b in LENGTHS if b[0] <= r["n_tokens"] <= b[1])
        bucket = f"{low} to {high} tokens" if high < 100000 else f"{low} tokens and more"
        for entry in (out["all"], out["by_category"].setdefault(r["category"], empty()), out["by_length"].setdefault(bucket, empty())):
            entry["prompts"] += 1
            entry["positions"] += len(labels)
            other = [x for x in labels if x != "converged"]
            entry["not_converged"] += len(other)
            entry["prompts_with"] += bool(other)
            for x in other:
                entry["labels"][x] = entry["labels"].get(x, 0) + 1
    return out


def step_at(records: dict, recurrences: list[int], names: list[str] | None = None) -> dict:
    """Mean and median relative step over positions at the given recurrences (those the records report)."""
    out = {}
    for recurrence in recurrences:
        values = []
        for name, r in records.items():
            if (names is None or name in names) and recurrence in r["report_steps"]:
                row = r["relative_step"][r["report_steps"].index(recurrence)][1:]
                values += [v for v in row if v is not None]
        if values:
            a = np.array(values, dtype=float)
            out[recurrence] = {"positions": len(a), "mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "max": float(a.max())}
    return out


def scores(first: Path, second: Path | None) -> dict:
    records = load(first)
    windows = sorted({w for r in records.values() for w in r["labels"]}, key=int)
    out = {"run": first.name, "n_prompts": len(records), "g2": {w: unsettled(records, w) for w in windows[-3:]}, "g4": step_at(records, [16, 32, 64, 128, 256, 512])}
    detector = first / "published_detector.json"
    if detector.exists():
        entry = json.loads(detector.read_text(encoding="utf-8"))["settings"].get("final128_closeness0.05")
        if entry:
            ours = entry["against_ours"]["ours_not_converged"]
            out["g3"] = {
                "positions": entry["positions"], "not_fixed_point": entry["positions"] - entry["labels"]["fixed_point"], "labels": entry["labels"],
                "prompts": entry["prompts"], "prompts_with": entry["prompts_with_other_than_fixed_point"],
                "ours_not_converged_at_128": sum(ours.values()), "of_those_published_fixed_point": ours["fixed_point"],
            }  # fmt: skip
    if second is not None:
        other = load(second)
        shared = sorted(set(records) & set(other))
        recurrences = [16, 32, 64, 128, 256, 512]
        out["g5"] = {"other_run": second.name, "prompts_in_both": len(shared), "float32": step_at(records, recurrences, shared), "other": step_at(other, recurrences, shared)}
    return out


def percent(k: int, n: int) -> str:
    return "n/a" if not n else f"{100 * k / n:.2f}%"


def tables(s: dict) -> str:
    lines = [f"# Numbers for the predictions of D59, run {s['run']}", "", f"{s['n_prompts']} prompts. The first position of every prompt is left out. `[measured]`", ""]
    for window, g2 in s["g2"].items():
        lines += [
            f"## G2: positions not labelled converged at window {window}",
            "",
            "| Group | Prompts | Prompts with one | Positions | Not converged | 95% interval (positions) | Labels |",
            "|---|---|---|---|---|---|---|",
        ]
        for title, groups in (("all", {"all": g2["all"]}), ("category", g2["by_category"]), ("length", g2["by_length"])):
            for name, e in groups.items():
                low, high = wilson(e["not_converged"], e["positions"])
                labels = ", ".join(f"{k}: {v}" for k, v in sorted(e["labels"].items())) or "none"
                lines.append(
                    f"| {name} | {e['prompts']} | {e['prompts_with']} ({percent(e['prompts_with'], e['prompts'])}) | {e['positions']} | "
                    f"{e['not_converged']} ({percent(e['not_converged'], e['positions'])}) | {100 * low:.2f}% to {100 * high:.2f}% | {labels} |"
                )
        lines.append("")
    if "g3" in s:
        g3 = s["g3"]
        lines += [
            "## G3: the published detector (closeness 0.05, last 32 of 128 recurrences)",
            "",
            f"Not a fixed point: {g3['not_fixed_point']} of {g3['positions']} positions ({percent(g3['not_fixed_point'], g3['positions'])}), "
            f"in {g3['prompts_with']} of {g3['prompts']} prompts ({percent(g3['prompts_with'], g3['prompts'])}). Labels: {g3['labels']}.",
            "",
            f"Of the {g3['ours_not_converged_at_128']} positions our classifier does not call converged at window 128, it calls "
            f"{g3['of_those_published_fixed_point']} a fixed point ({percent(g3['of_those_published_fixed_point'], g3['ours_not_converged_at_128'])}).",
            "",
        ]
    lines += ["## G4: relative step by recurrence, all positions", "", "| Recurrence | Positions | Mean | Median | 90th percentile | Largest |", "|---|---|---|---|---|---|"]
    for recurrence, e in s["g4"].items():
        lines.append(f"| {recurrence} | {e['positions']} | {e['mean']:.3g} | {e['median']:.3g} | {e['p90']:.3g} | {e['max']:.3g} |")
    if "g5" in s:
        g5 = s["g5"]
        lines += [
            "",
            f"## G5: the same prompts in float32 and in {g5['other_run']} ({g5['prompts_in_both']} prompts in both)",
            "",
            "| Recurrence | float32 mean | float32 median | other mean | other median |",
            "|---|---|---|---|---|",
        ]
        for recurrence, e in g5["float32"].items():
            o = g5["other"].get(recurrence)
            lines.append(f"| {recurrence} | {e['mean']:.3g} | {e['median']:.3g} | " + (f"{o['mean']:.3g} | {o['median']:.3g} |" if o else "n/a | n/a |"))
    return "\n".join(lines) + "\n"


def main(first: str, second: str | None = None) -> None:
    directory = Path(first)
    result = scores(directory, Path(second) if second else None)
    (directory / "d59_scores.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    text = tables(result)
    (directory / "d59_scores.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
