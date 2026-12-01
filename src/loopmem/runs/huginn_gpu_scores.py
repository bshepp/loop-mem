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

Two counts that no prediction of D59 was about are given as well, because the note needs them next to the
classifier's labels: the positions still moving at the last recurrence by the size of their step, and what the
prompts started from two initial states end at.
"""

import json
import sys
from pathlib import Path

import numpy as np

LENGTHS = ((0, 16), (17, 48), (49, 96), (97, 100000))
NOISE = 1e-5  # a relative step at or below this is float32 noise (the pilot measured about 1e-6)
STEP_SIZES = (1e-5, 1e-4, 1e-3, 1e-2)
APART = 1e-3  # two runs of one prompt end apart at a position when further from each other than this


def load(directory: Path) -> dict:
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((directory / "prompts").glob("*.json"))
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share of k in n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (
        float((p + z * z / (2 * n)) / d - half),
        float((p + z * z / (2 * n)) / d + half),
    )


def resampled(
    per_prompt: list[tuple[int, int]], draws: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for a share of positions, from resampling whole prompts. ``per_prompt``: (positions, positions
    counted) for each prompt. The positions of one prompt are not independent draws: a position on an orbit carries
    every later one with it. An interval that treats them as independent is several times too narrow."""
    a = np.asarray(per_prompt, dtype=float).reshape(-1, 2)
    if not a[:, 0].sum():
        return (float("nan"), float("nan"))
    pick = np.random.default_rng(seed).integers(0, len(a), size=(draws, len(a)))
    share = a[pick, 1].sum(1) / np.maximum(a[pick, 0].sum(1), 1)
    return (float(np.quantile(share, 0.025)), float(np.quantile(share, 0.975)))


def unsettled(records: dict, window: str) -> dict:
    """G2: how many positions are not labelled converged at ``window``, and in how many prompts. Each group also
    gets a 95% interval for its share of positions (prompts resampled) and for its share of prompts (Wilson)."""
    per_prompt: dict[int, list] = {}

    def empty() -> dict:
        entry = {
            "prompts": 0,
            "prompts_with": 0,
            "positions": 0,
            "not_converged": 0,
            "labels": {},
        }
        per_prompt[id(entry)] = [entry, []]
        return entry

    out = {"window": int(window), "all": empty(), "by_category": {}, "by_length": {}}
    for r in records.values():
        if window not in r["labels"]:
            continue
        labels = r["labels"][window][1:]
        low, high = next(b for b in LENGTHS if b[0] <= r["n_tokens"] <= b[1])
        bucket = (
            f"{low} to {high} tokens" if high < 100000 else f"{low} tokens and more"
        )
        for entry in (
            out["all"],
            out["by_category"].setdefault(r["category"], empty()),
            out["by_length"].setdefault(bucket, empty()),
        ):
            entry["prompts"] += 1
            entry["positions"] += len(labels)
            other = [x for x in labels if x != "converged"]
            entry["not_converged"] += len(other)
            entry["prompts_with"] += bool(other)
            per_prompt[id(entry)][1].append((len(labels), len(other)))
            for x in other:
                entry["labels"][x] = entry["labels"].get(x, 0) + 1
    for entry, counts in per_prompt.values():
        entry["positions_interval"] = resampled(counts)
        entry["prompts_interval"] = wilson(entry["prompts_with"], entry["prompts"])
    return out


def step_at(
    records: dict, recurrences: list[int], names: list[str] | None = None
) -> dict:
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
            out[recurrence] = {
                "positions": len(a),
                "mean": float(a.mean()),
                "median": float(np.median(a)),
                "p90": float(np.quantile(a, 0.9)),
                "max": float(a.max()),
            }
    return out


def still_moving(records: dict) -> dict:
    """Positions whose step at the last reported recurrence is above each of ``STEP_SIZES``, with the label our
    classifier gives them at the last window, and the prompts that have one above the noise level."""
    out = {
        "positions": 0,
        "prompts": 0,
        "prompts_with_one_above_noise": 0,
        "above": {f"{s:g}": {"positions": 0, "labels": {}} for s in STEP_SIZES},
    }
    counts = []
    for r in records.values():
        window = max(r["labels"], key=int)
        steps, labels = r["relative_step"][-1][1:], r["labels"][window][1:]
        pairs = [(s, x) for s, x in zip(steps, labels) if s is not None]
        out["recurrence"], out["window"] = r["report_steps"][-1], int(window)
        out["positions"] += len(pairs)
        out["prompts"] += 1
        out["prompts_with_one_above_noise"] += any(s > NOISE for s, _ in pairs)
        counts.append((len(pairs), sum(s > NOISE for s, _ in pairs)))
        for size in STEP_SIZES:
            entry = out["above"][f"{size:g}"]
            for s, x in pairs:
                if s > size:
                    entry["positions"] += 1
                    entry["labels"][x] = entry["labels"].get(x, 0) + 1
    out["above_noise_interval"] = resampled(counts)
    return out


def two_starts(records: dict) -> dict:
    """The prompts also run from a second initial state: where the two runs end apart, and whether the first run is
    settled there (two end states) or still moving (the two runs are somewhere on an orbit)."""
    out = {
        "prompts": 0,
        "positions": 0,
        "same_final_top1": 0,
        "apart_anywhere": 0,
        "apart_only_where_moving": [],
        "apart_where_settled": [],
    }
    finals = []
    for name, r in records.items():
        if "second_seed" not in r:
            continue
        distance, steps = (
            r["second_seed"]["relative_distance"][-1][1:],
            r["relative_step"][-1][1:],
        )
        finals += distance
        out["prompts"] += 1
        out["positions"] += len(distance)
        out["same_final_top1"] += bool(r["second_seed"]["same_final_top1"])
        apart = [p + 1 for p, d in enumerate(distance) if d > APART]
        if not apart:
            continue
        out["apart_anywhere"] += 1
        settled = [p for p in apart if steps[p - 1] <= NOISE]
        entry = {
            "id": name,
            "category": r["category"],
            "n_tokens": r["n_tokens"],
            "positions_apart": len(apart),
            "first": apart[0],
            "largest_distance": max(distance),
        }
        if settled:
            out["apart_where_settled"].append(
                {
                    **entry,
                    "positions_apart_and_settled": len(settled),
                    "first_settled": settled[0],
                }
            )
        else:
            out["apart_only_where_moving"].append(entry)
    if finals:
        out["median_final_distance"] = float(np.median(finals))
    return out


def scores(first: Path, second: Path | None) -> dict:
    records = load(first)
    windows = sorted({w for r in records.values() for w in r["labels"]}, key=int)
    out = {
        "run": first.name,
        "n_prompts": len(records),
        "g2": {w: unsettled(records, w) for w in windows[-3:]},
        "g4": step_at(records, [16, 32, 64, 128, 256, 512]),
    }
    out["still_moving"], out["two_starts"] = still_moving(records), two_starts(records)
    detector = first / "published_detector.json"
    if detector.exists():
        entry = json.loads(detector.read_text(encoding="utf-8"))["settings"].get(
            "final128_closeness0.05"
        )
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
        out["g5"] = {
            "other_run": second.name,
            "prompts_in_both": len(shared),
            "float32": step_at(records, recurrences, shared),
            "other": step_at(other, recurrences, shared),
        }
    return out


def percent(k: int, n: int) -> str:
    return "n/a" if not n else f"{100 * k / n:.2f}%"


def tables(s: dict) -> str:
    lines = [
        f"# Numbers for the predictions of D59, run {s['run']}",
        "",
        f"{s['n_prompts']} prompts. The first position of every prompt is left out. `[measured]`",
        "",
    ]
    for window, g2 in s["g2"].items():
        lines += [
            f"## G2: positions not labelled converged at window {window}",
            "",
            "| Group | Prompts | Prompts with one | 95% interval (prompts) | Positions | Not converged | 95% interval (positions, prompts resampled) | Labels |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for title, groups in (
            ("all", {"all": g2["all"]}),
            ("category", g2["by_category"]),
            ("length", g2["by_length"]),
        ):
            for name, e in groups.items():
                (low, high), (plow, phigh) = (
                    e["positions_interval"],
                    e["prompts_interval"],
                )
                labels = (
                    ", ".join(f"{k}: {v}" for k, v in sorted(e["labels"].items()))
                    or "none"
                )
                lines.append(
                    f"| {name} | {e['prompts']} | {e['prompts_with']} ({percent(e['prompts_with'], e['prompts'])}) | {100 * plow:.2f}% to {100 * phigh:.2f}% | "
                    f"{e['positions']} | {e['not_converged']} ({percent(e['not_converged'], e['positions'])}) | {100 * low:.2f}% to {100 * high:.2f}% | {labels} |"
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
    lines += [
        "## G4: relative step by recurrence, all positions",
        "",
        "| Recurrence | Positions | Mean | Median | 90th percentile | Largest |",
        "|---|---|---|---|---|---|",
    ]
    for recurrence, e in s["g4"].items():
        lines.append(
            f"| {recurrence} | {e['positions']} | {e['mean']:.3g} | {e['median']:.3g} | {e['p90']:.3g} | {e['max']:.3g} |"
        )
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
            lines.append(
                f"| {recurrence} | {e['mean']:.3g} | {e['median']:.3g} | "
                + (f"{o['mean']:.3g} | {o['median']:.3g} |" if o else "n/a | n/a |")
            )
    m = s["still_moving"]
    if m["positions"]:
        low, high = m["above_noise_interval"]
        lines += [
            "",
            f"## Positions still moving at recurrence {m['recurrence']}, by the size of the step",
            "",
            f"{m['prompts_with_one_above_noise']} of {m['prompts']} prompts ({percent(m['prompts_with_one_above_noise'], m['prompts'])}) have a position whose step is above {NOISE:g}. "
            f"95% interval for the share of positions above {NOISE:g}, prompts resampled: {100 * low:.2f}% to {100 * high:.2f}%.",
            "",
            f"| Step above | Positions | Share of {m['positions']} | Label at window {m['window']} |",
            "|---|---|---|---|",
        ]
        for size, e in m["above"].items():
            labels = (
                ", ".join(f"{k}: {v}" for k, v in sorted(e["labels"].items())) or "none"
            )
            lines.append(
                f"| {size} | {e['positions']} | {percent(e['positions'], m['positions'])} | {labels} |"
            )
    t = s["two_starts"]
    if t["prompts"]:
        lines += [
            "",
            "## Prompts run from two initial states",
            "",
            f"{t['prompts']} prompts, {t['positions']} positions. Median distance between the two end states: {t['median_final_distance']:.2g} of the state's length. "
            f"Same top-1 token at every position: {t['same_final_top1']} prompts. The two runs end more than {APART:g} apart at some position in {t['apart_anywhere']} prompts: "
            f"in {len(t['apart_only_where_moving'])} only at positions where the first run is still moving, in {len(t['apart_where_settled'])} at positions where it is settled.",
            "",
            "| Prompt | Category | Tokens | Positions apart | First | Largest distance | Of those, settled in the first run | First settled |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for e in t["apart_where_settled"] + t["apart_only_where_moving"]:
            lines.append(
                f"| `{e['id']}` | {e['category']} | {e['n_tokens']} | {e['positions_apart']} | {e['first']} | {e['largest_distance']:.3g} | "
                f"{e.get('positions_apart_and_settled', 0)} | {e.get('first_settled', '–')} |"
            )
    return "\n".join(lines) + "\n"


def main(first: str, second: str | None = None) -> None:
    directory = Path(first)
    result = scores(directory, Path(second) if second else None)
    (directory / "d59_scores.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8", newline="\n"
    )
    text = tables(result)
    (directory / "d59_scores.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
