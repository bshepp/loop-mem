"""Two Inkling Phase 3 runs on the same prompts, set against each other: does the result depend on where it ran?

    uv run python -m loopmem.runs.inkling_compare results/phase3/cpu_v1 results/phase3/gpu_smoke_v1

No model is loaded. For every prompt both runs have, every array of ``raw/<id>.npz`` that both hold with the same
shape is compared:

- arrays of choices (token ids, expert indices, top-1 agreement): the share of entries that are the same. The
  router returns the experts it chose in no fixed order, so ``experts`` is compared as sets, per pass, layer and
  position;
- arrays of numbers: the largest absolute difference, and the relative difference at the entries where the first
  run's value is above ``floor`` in size (below it a value such as a KL of 1e-9 is a difference of nearly equal
  numbers, and two machines need not agree on it): its median, its largest value and the share above
  ``tolerance``.

Arrays are grouped by the part of the record they belong to. The position tests are compared from the json
records: the same control positions, and the mean effect of each. Writes ``compare_<name of the first run>.md``
and ``.json`` into the second run's directory.
"""

import json
import sys
from pathlib import Path

import numpy as np

FLOOR, TOLERANCE = 1e-3, 0.01


def group_of(key: str) -> str:
    """The part of the record an array belongs to: ``metric/state_relative_step`` and ``decode/top1`` stand alone
    (they are what a prediction names), everything else goes by its first component."""
    if key in ("metric/state_relative_step", "decode/top1", "experts", "experts_top1"):
        return key
    head = key.split("/")[0]
    return "/".join(key.split("/")[:2]) if head == "routing" else head


def compare_arrays(a: np.ndarray, b: np.ndarray, key: str, floor: float) -> dict:
    if a.dtype.kind in "iub":
        if key == "experts":  # unordered choices: the same set at a pass, layer and position
            same = (np.sort(a, axis=-1) == np.sort(b, axis=-1)).all(-1)
        else:
            same = a == b
        return {"kind": "choices", "entries": int(same.size), "same": int(same.sum())}
    a, b = a.astype(np.float64), b.astype(np.float64)
    difference = np.abs(a - b)
    large = np.abs(a) > floor
    relative = difference[large] / np.abs(a[large])
    return {
        "kind": "numbers",
        "entries": int(a.size),
        "largest_absolute": float(difference.max()) if a.size else 0.0,
        "relative": relative,
    }


def compare(first: Path, second: Path, floor: float = FLOOR, tolerance: float = TOLERANCE) -> dict:
    ids = sorted(
        {p.stem for p in (first / "raw").glob("*.npz")} & {p.stem for p in (second / "raw").glob("*.npz")} - {"message_means"}
    )
    groups: dict = {}
    skipped: dict = {}
    positions = 0
    per_prompt = {}
    for pid in ids:
        a, b = np.load(first / "raw" / f"{pid}.npz"), np.load(second / "raw" / f"{pid}.npz")
        positions += int(a["decode/top1"].shape[1])
        worst = 0.0
        for key in sorted(set(a.files) | set(b.files)):
            if key not in a.files or key not in b.files or a[key].shape != b[key].shape:
                skipped[key] = skipped.get(key, 0) + 1
                continue
            result = compare_arrays(a[key], b[key], key, floor)
            g = groups.setdefault((group_of(key), result["kind"]), {"arrays": 0, "entries": 0, "same": 0, "largest_absolute": 0.0, "relative": []})
            g["arrays"] += 1
            g["entries"] += result["entries"]
            if result["kind"] == "choices":
                g["same"] += result["same"]
            else:
                g["largest_absolute"] = max(g["largest_absolute"], result["largest_absolute"])
                g["relative"].append(result["relative"])
                if key == "metric/state_relative_step" and result["relative"].size:
                    worst = float(result["relative"].max())
        per_prompt[pid] = {"largest_relative_difference_of_the_step": worst}
    choices, numbers = {}, {}  # one part of the record can hold both kinds (a KL and a top-1 agreement)
    for (name, kind), g in sorted(groups.items()):
        if kind == "choices":
            choices[name] = {"arrays": g["arrays"], "entries": g["entries"], "same": g["same"], "different": g["entries"] - g["same"]}
        else:
            relative = np.concatenate(g["relative"]) if g["relative"] else np.zeros(0)
            numbers[name] = {
                "arrays": g["arrays"],
                "entries": g["entries"],
                "largest_absolute": g["largest_absolute"],
                "compared_above_floor": int(relative.size),
                "median_relative": float(np.median(relative)) if relative.size else None,
                "largest_relative": float(relative.max()) if relative.size else None,
                "beyond_tolerance": int((relative > tolerance).sum()),
            }
    return {
        "first": first.name,
        "second": second.name,
        "prompts": ids,
        "positions": positions,
        "floor": floor,
        "tolerance": tolerance,
        "choices": choices,
        "numbers": numbers,
        "arrays_in_one_run_only_or_of_another_shape": skipped,
        "records": compare_records(first, second, ids),
        "per_prompt": per_prompt,
    }


def compare_records(first: Path, second: Path, ids: list[str]) -> dict:
    """From the json records: what each run says about its own hooks, and the position tests."""
    out = {"library_forward": {}, "positions": {"entries": 0, "same_control_positions": 0, "largest_absolute_kl_difference": 0.0, "largest_relative_kl_difference": 0.0}}
    for name, directory in (("first", first), ("second", second)):
        values = []
        for pid in ids:
            path = directory / "prompts" / f"{pid}.json"
            if path.exists():
                value = json.loads(path.read_text(encoding="utf-8")).get("library_forward_max_abs_logit_difference")
                if value is not None:
                    values.append(value)
        out["library_forward"][name] = {"prompts": len(values), "largest": max(values, default=None)}
    p = out["positions"]
    for pid in ids:
        paths = [d / "prompts" / f"{pid}.json" for d in (first, second)]
        if not all(x.exists() for x in paths):
            continue
        a, b = (json.loads(x.read_text(encoding="utf-8")).get("positions") for x in paths)
        if not a or not b:
            continue
        for cls in set(a) & set(b):
            for k in set(a[cls]) & set(b[cls]):
                ea = [a[cls][k]["candidate"], *a[cls][k]["controls"]]
                eb = [b[cls][k]["candidate"], *b[cls][k]["controls"]]
                for x, y in zip(ea, eb):
                    p["entries"] += 1
                    p["same_control_positions"] += int(x["positions"] == y["positions"])
                    if x["kl_mean"] is None or y["kl_mean"] is None:
                        continue
                    difference = abs(x["kl_mean"] - y["kl_mean"])
                    p["largest_absolute_kl_difference"] = max(p["largest_absolute_kl_difference"], difference)
                    if abs(x["kl_mean"]) > FLOOR:
                        p["largest_relative_kl_difference"] = max(p["largest_relative_kl_difference"], difference / abs(x["kl_mean"]))
    return out


def tables(c: dict) -> str:
    text = f"# `{c['second']}` against `{c['first']}`\n\nGenerated by `loopmem.runs.inkling_compare`. `[measured]`\n\n"
    text += (
        f"{len(c['prompts'])} prompts both runs have, {c['positions']} positions. Relative differences are taken where the "
        f"value in `{c['first']}` is above {c['floor']:g} in size; the tolerance is {c['tolerance']:g}.\n\n"
    )
    text += "## Choices\n\n| Arrays | Entries | Different | Share the same |\n|---|---|---|---|\n"
    for name, g in c["choices"].items():
        text += f"| `{name}` | {g['entries']} | {g['different']} | {100 * g['same'] / g['entries']:.4f}% |\n"
    text += "\n## Numbers\n\n| Arrays | Entries | Largest absolute difference | Compared above the floor | Median relative difference | Largest | Beyond the tolerance |\n|---|---|---|---|---|---|---|\n"
    for name, g in c["numbers"].items():
        median = "–" if g["median_relative"] is None else f"{g['median_relative']:.1e}"
        largest = "–" if g["largest_relative"] is None else f"{g['largest_relative']:.1e}"
        text += f"| `{name}` | {g['entries']} | {g['largest_absolute']:.1e} | {g['compared_above_floor']} | {median} | {largest} | {g['beyond_tolerance']} |\n"
    r = c["records"]
    text += "\n## From the records\n\n"
    for name in ("first", "second"):
        run = c[name]
        entry = r["library_forward"][name]
        if entry["prompts"]:
            text += f"- `{run}`: largest difference between the driver's logits and the library's forward, over {entry['prompts']} prompts: {entry['largest']:.2e}.\n"
    p = r["positions"]
    if p["entries"]:
        text += (
            f"- Position tests: {p['entries']} candidate and control sets; the same positions drawn in {p['same_control_positions']}; "
            f"largest difference of a mean KL {p['largest_absolute_kl_difference']:.1e} absolute, {p['largest_relative_kl_difference']:.1e} relative.\n"
        )
    if c["arrays_in_one_run_only_or_of_another_shape"]:
        text += "- Arrays in one run only, or of another shape, and in how many prompts: " + ", ".join(f"`{k}` {v}" for k, v in sorted(c["arrays_in_one_run_only_or_of_another_shape"].items())) + ".\n"
    worst = sorted(c["per_prompt"].items(), key=lambda kv: -kv[1]["largest_relative_difference_of_the_step"])[:5]
    text += "\nPrompts with the largest relative difference of the step: " + ", ".join(f"`{k}` {v['largest_relative_difference_of_the_step']:.1e}" for k, v in worst) + ".\n"
    return text


def main(first: str, second: str) -> None:
    a, b = Path(first), Path(second)
    result = compare(a, b)
    (b / f"compare_{a.name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    text = tables(result)
    (b / f"compare_{a.name}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
