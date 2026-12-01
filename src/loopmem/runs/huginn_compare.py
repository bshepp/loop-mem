"""Two Huginn Phase 2 runs on the same prompts, set against each other: does the result depend on where it was run?

    uv run python -m loopmem.runs.huginn_compare results/phase2/local_v1 results/phase2/gpu_smoke_v1

For every prompt both runs have: the classes at every window, the relative step at the reported recurrences, the
top-1 token of the coda decode, and the leading Jacobian eigenvalue where both runs computed one. Writes
``compare_<name of the first run>.md`` and ``.json`` into the second run's directory. The first position of every
prompt is left out, as everywhere in Phase 2.

The relative step is compared only where the first run's step is above ``floor`` (default 1e-3): below that a
step is a difference of nearly equal numbers, and two machines that round differently need not agree on it.
"""

import json
import sys
from pathlib import Path

import numpy as np


def load(directory: Path) -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((directory / "prompts").glob("*.json"))}


def compare(first: dict, second: dict, floor: float = 1e-3, tolerance: float = 0.01) -> dict:
    shared = sorted(set(first) & set(second))
    out = {
        "prompts": shared, "floor": floor, "tolerance": tolerance, "positions": 0,
        "classes": {}, "step": {"compared": 0, "beyond_tolerance": 0, "largest": 0.0, "differences": []},
        "below_floor": {"compared": 0, "largest_absolute": 0.0},
        "top1": {"compared": 0, "different": 0}, "eigenvalues": [], "per_prompt": {},
    }  # fmt: skip
    for name in shared:
        a, b = first[name], second[name]
        out["positions"] += a["n_tokens"] - 1
        mine = {"class_differences": 0, "largest_step_difference": 0.0}
        for window in sorted(set(a["labels"]) & set(b["labels"]), key=int):
            entry = out["classes"].setdefault(window, {"compared": 0, "different": 0, "pairs": {}})
            for x, y in zip(a["labels"][window][1:], b["labels"][window][1:]):
                entry["compared"] += 1
                if x != y:
                    entry["different"] += 1
                    entry["pairs"][f"{x} -> {y}"] = entry["pairs"].get(f"{x} -> {y}", 0) + 1
                    mine["class_differences"] += 1
        steps_a = np.array(a["relative_step"], dtype=float)[:, 1:]
        steps_b = np.array(b["relative_step"], dtype=float)[:, 1:]
        both = np.isfinite(steps_a) & np.isfinite(steps_b)
        above = both & (steps_a > floor)
        relative = np.abs(steps_a[above] - steps_b[above]) / steps_a[above]
        out["step"]["compared"] += int(above.sum())
        out["step"]["beyond_tolerance"] += int((relative > tolerance).sum())
        out["step"]["differences"] += relative.tolist()
        if relative.size:
            mine["largest_step_difference"] = float(relative.max())
            out["step"]["largest"] = max(out["step"]["largest"], float(relative.max()))
        below = both & ~above
        out["below_floor"]["compared"] += int(below.sum())
        if below.any():
            out["below_floor"]["largest_absolute"] = max(out["below_floor"]["largest_absolute"], float(np.abs(steps_a[below] - steps_b[below]).max()))
        top_a, top_b = np.array(a["coda_top1"])[:, 1:], np.array(b["coda_top1"])[:, 1:]
        out["top1"]["compared"] += int(top_a.size)
        out["top1"]["different"] += int((top_a != top_b).sum())
        for step in sorted(set(a.get("jacobian", {})) & set(b.get("jacobian", {}))):
            for which in sorted(set(a["jacobian"][step]) & set(b["jacobian"][step])):
                ea, eb = a["jacobian"][step][which], b["jacobian"][step][which]
                if ea["n_returned"] and eb["n_returned"]:
                    la, lb = np.hypot(ea["real"][0], ea["imag"][0]), np.hypot(eb["real"][0], eb["imag"][0])
                    out["eigenvalues"].append(
                        {"prompt": name, "at": step, "map": which, "first": float(la), "second": float(lb), "converged": [ea["converged"], eb["converged"]]}
                    )
        out["per_prompt"][name] = mine
    differences = np.array(out["step"].pop("differences"))
    out["step"]["median"] = float(np.median(differences)) if differences.size else None
    return out


def tables(result: dict, first: str, second: str) -> str:
    step = result["step"]
    lines = [
        f"# {second} against {first}",
        "",
        f"{len(result['prompts'])} prompts in both runs, {result['positions']} positions (the first of each prompt left out). `[measured]`",
        "",
        "## Classes",
        "",
        "| Window | Positions | Different class | Which |",
        "|---|---|---|---|",
    ]
    for window, entry in result["classes"].items():
        which = ", ".join(f"{k}: {v}" for k, v in entry["pairs"].items()) or "none"
        lines.append(f"| {window} | {entry['compared']} | {entry['different']} | {which} |")
    lines += [
        "",
        "## Relative step at the reported recurrences",
        "",
        f"Where the first run's step is above {result['floor']:g}: {step['compared']} values compared, "
        + (f"median relative difference {step['median']:.2e}, largest {step['largest']:.2e}, " if step["compared"] else "")
        + f"{step['beyond_tolerance']} beyond {100 * result['tolerance']:g}%.",
        "",
        f"Below it: {result['below_floor']['compared']} values, largest absolute difference {result['below_floor']['largest_absolute']:.2e}.",
        "",
        "## Decoded top-1 token (coda), every decoded recurrence and position",
        "",
        f"{result['top1']['different']} of {result['top1']['compared']} differ.",
        "",
        "## Leading Jacobian eigenvalue (modulus)",
        "",
        "| Prompt | At | Map | First run | Second run | Difference | Converged (first, second) |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in result["eigenvalues"]:
        lines.append(
            f"| {e['prompt']} | {e['at']} | {e['map']} | {e['first']:.4f} | {e['second']:.4f} | {abs(e['first'] - e['second']):.1e} | "
            f"{'yes' if e['converged'][0] else 'no'}, {'yes' if e['converged'][1] else 'no'} |"
        )
    if not result["eigenvalues"]:
        lines.append("| none in both runs | | | | | | |")
    return "\n".join(lines) + "\n"


def main(first_dir: str, second_dir: str) -> None:
    first, second = Path(first_dir), Path(second_dir)
    result = compare(load(first), load(second))
    (second / f"compare_{first.name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    text = tables(result, first.name, second.name)
    (second / f"compare_{first.name}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2])
