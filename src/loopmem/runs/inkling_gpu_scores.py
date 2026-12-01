"""The numbers the predictions of NOTES/decisions.md D66 (C1 to C6) are scored on, from the files of an Inkling
capture (``loopmem.runs.inkling_phase3``).

    uv run python -m loopmem.runs.inkling_gpu_scores results/phase3/gpu_v1 [name of the output, default d66_scores]

No model is loaded. Reads the per-prompt records (``prompts/*.json``) and arrays (``raw/*.npz``); writes
``d66_scores.json`` and ``d66_scores.md`` into the directory. The tables are the same for a run at another pass
count (D72), which gives the name of its output as a second argument. The first position of every prompt is left out: its
state depends on the first token alone.

A mean over positions is given with a 95% interval from resampling whole prompts: the positions of one prompt are
not independent draws. Medians of the step are given the same way.

- C1: the driver's logits against the library's forward, per prompt.
- C2: the weight the cross-pass readers put on block 3, and the tracked coordinate of block 3 after each pass.
- C3: the relative step from pass to pass, overall and by category.
- C4: message necessity and the depth-wise reference, on the prompts that have them.
- C5: experts shared between consecutive passes, and the cost of forcing pass 1's experts.
- C6: the mean message at low-information positions next to random positions.

Categories whose name ends in ``_long`` are the prompts the pilot did not have; the main numbers are also given for
them and for the others apart.
"""

import json
import sys
from pathlib import Path

import numpy as np

READERS = ("query", "key", "value", "mlp")
VARIANTS = ("mean_all", "mean_query", "mean_key", "mean_value", "mean_mlp", "other_prompt", "no_message")
DRAWS = 2000


def collect(directory: Path) -> list[dict]:
    """Per prompt: the sums and counts every table is built from, over the positions after the first."""
    out = []
    for path in sorted((directory / "prompts").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        z = np.load(directory / "raw" / f"{record['id']}.npz")
        n = record["n_tokens"] - 1
        coordinate = z["coordinate/b3"][:, 1:, 0].astype(np.float64)  # [passes, positions]
        row = {
            "id": record["id"],
            "category": record["category"],
            "n": n,
            "library": record.get("library_forward_max_abs_logit_difference"),
            "beta3": z["channel/beta3"][..., 1:].astype(np.float64).mean(1).sum(-1),  # [reading passes, readers]
            "beta3_by_layer": z["channel/beta3"][..., 1:].astype(np.float64).sum(-1),  # [reading passes, layers, readers]
            "coordinate_sum": coordinate.sum(-1),
            "coordinate_positive": (coordinate > 0).sum(-1),
            "step": z["metric/state_relative_step"][:, 1:],  # [passes - 1, positions]
            "shared": z["routing/shared_with_previous_pass"][..., 1:].astype(np.float64).mean(1).sum(-1),  # [passes - 1]
            "nll": z["decode/next_token_nll"][:, 1:].sum(-1),  # [pass counts]; positions 1.. predict tokens 2..
            "nll_n": max(n - 1, 0),
            "tested": {},
            "positions": record.get("positions"),
        }
        for key in z.files:
            if key.endswith("/kl") and key.split("/")[0] in ("necessity", "depth", "routing"):
                row["tested"][key[:-3]] = (float(z[key][1:].sum()), float(z[key[:-2] + "top1_same"][1:].sum()))
        out.append(row)
    return out


def ratio(rows: list[dict], numerator, denominator=lambda r: r["n"], draws: int = DRAWS, seed: int = 0) -> dict:
    """A pooled mean (sum of numerators over sum of denominators) with a 95% interval from resampling prompts."""
    a = np.array([numerator(r) for r in rows], dtype=float)
    b = np.array([denominator(r) for r in rows], dtype=float)
    if not len(a) or not b.sum():
        return {"mean": None, "low": None, "high": None, "prompts": len(a)}
    pick = np.random.default_rng(seed).integers(0, len(a), size=(draws, len(a)))
    means = a[pick].sum(1) / np.maximum(b[pick].sum(1), 1e-300)
    return {"mean": float(a.sum() / b.sum()), "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)), "prompts": len(a)}


def median(rows: list[dict], index: int, draws: int = 300, seed: int = 0) -> dict:
    """The median relative step over positions, with a 95% interval from resampling prompts."""
    parts = [r["step"][index] for r in rows if r["n"]]
    if not parts:
        return {"median": None, "low": None, "high": None}
    rng = np.random.default_rng(seed)
    medians = [float(np.median(np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))]))) for _ in range(draws)]
    return {"median": float(np.median(np.concatenate(parts))), "low": float(np.quantile(medians, 0.025)), "high": float(np.quantile(medians, 0.975))}


def position_cases(rows: list[dict]) -> dict:
    """For each class of positions and reading pass: the cases (one per prompt) that have controls, and in how many
    the candidate costs more than every control set."""
    out: dict = {}
    for r in rows:
        for name, by_pass in (r["positions"] or {}).items():
            for reading, entry in by_pass.items():
                controls = [c["kl_mean"] for c in entry["controls"]]
                if entry["candidate"]["kl_mean"] is None or not controls or any(c is None for c in controls):
                    continue
                e = out.setdefault(name, {}).setdefault(reading, {"cases": 0, "above_every_control": 0, "above_the_median_control": 0, "candidate": [], "controls": []})
                e["cases"] += 1
                e["above_every_control"] += int(entry["candidate"]["kl_mean"] > max(controls))
                e["above_the_median_control"] += int(entry["candidate"]["kl_mean"] > float(np.median(controls)))
                e["candidate"].append(entry["candidate"]["kl_mean"])
                e["controls"].append(float(np.mean(controls)))
    for by_pass in out.values():
        for e in by_pass.values():
            e["candidate_mean_kl"], e["control_mean_kl"] = float(np.mean(e.pop("candidate"))), float(np.mean(e.pop("controls")))
    return out


def scores(directory: Path) -> dict:
    rows = collect(directory)
    passes = len(rows[0]["coordinate_sum"])
    categories = list(dict.fromkeys(r["category"] for r in rows))
    groups = {
        "all": rows,
        "categories of the pilot": [r for r in rows if not r["category"].endswith("_long")],
        "long categories": [r for r in rows if r["category"].endswith("_long")],
    }
    groups = {name: group for name, group in groups.items() if group}  # a run of the pilot's prompts has no long ones
    tested = [r for r in rows if any(k.startswith("necessity/mean_all") for k in r["tested"])]
    library = [r["library"] for r in rows if r["library"] is not None]

    def kl(group: list[dict], key: str) -> dict:
        have = [r for r in group if key in r["tested"]]
        return {**ratio(have, lambda r: r["tested"][key][0]), "top1_same": ratio(have, lambda r: r["tested"][key][1])["mean"]}

    def necessity(group: list[dict]) -> dict:
        return {variant: {f"read_by_pass{k}": kl(group, f"necessity/{variant}/read_by_pass{k}") for k in range(2, passes + 1)} for variant in VARIANTS}

    out = {
        "prompts": len(rows),
        "positions": int(sum(r["n"] for r in rows)),
        "by_category": {c: {"prompts": sum(1 for r in rows if r["category"] == c), "positions": int(sum(r["n"] for r in rows if r["category"] == c))} for c in categories},
        "C1": {"prompts_checked": len(library), "largest": max(library, default=None), "prompts_above_1e-3": sum(1 for x in library if x >= 1e-3)},
        "C2": {
            "weight_on_block3": {
                name: {f"read_by_pass{k + 2}": {reader: ratio(group, lambda r, k=k, i=i: r["beta3"][k, i]) for i, reader in enumerate(READERS)} for k in range(passes - 1)}
                for name, group in groups.items()
            },
            "weight_on_block3_by_layer": {
                f"read_by_pass{k + 2}": (sum(r["beta3_by_layer"][k] for r in rows) / max(sum(r["n"] for r in rows), 1)).tolist() for k in range(passes - 1)
            },  # [layers][readers], all prompts
            "coordinate": {
                name: {
                    f"after_pass{k + 1}": {**ratio(group, lambda r, k=k: r["coordinate_sum"][k]), "share_positive": ratio(group, lambda r, k=k: r["coordinate_positive"][k])["mean"]}
                    for k in range(passes)
                }
                for name, group in groups.items()
            },
        },
        "C3": {
            "overall": {name: {f"pass{k + 1}_to_{k + 2}": median(group, k) for k in range(passes - 1)} for name, group in groups.items()},
            "by_category": {
                c: {f"pass{k + 1}_to_{k + 2}": float(np.median(np.concatenate([r["step"][k] for r in rows if r["category"] == c]))) for k in range(passes - 1)}
                for c in categories
            },
        },
        "C4": {
            "prompts_tested": len(tested),
            "positions_tested": int(sum(r["n"] for r in tested)),
            "necessity": {name: necessity([r for r in group if r in tested]) for name, group in groups.items()},
            "necessity_mean_all_by_category": {
                c: {f"read_by_pass{k}": kl([r for r in tested if r["category"] == c], f"necessity/mean_all/read_by_pass{k}") for k in range(2, passes + 1)} for c in categories
            },
            "depth": {name: {f"read_by_pass{k}": kl(group, f"depth/mean/read_by_pass{k}") for k in range(1, passes + 1)} for name, group in groups.items()},
        },
        "C5": {
            "shared_with_previous_pass": {name: {f"pass{k + 1}_and_{k + 2}": ratio(group, lambda r, k=k: r["shared"][k]) for k in range(passes - 1)} for name, group in groups.items()},
            "forced": {name: {variant: kl(group, f"routing/forced/{variant}") for variant in ("pass1_experts", "own_experts_one_position_along")} for name, group in groups.items()},
        },
        "C6": position_cases(rows),
        "next_token_loss": {name: {f"{k + 1}_passes": ratio(group, lambda r, k=k: r["nll"][k], lambda r: r["nll_n"]) for k in range(passes)} for name, group in groups.items()},
    }
    # the two ratios C4 names, at the last pass
    last = f"read_by_pass{passes}"
    all4 = out["C4"]["necessity"]["all"]["mean_all"][last]["mean"]
    depth = out["C4"]["depth"]["all"][last]["mean"]
    singles = {reader: out["C4"]["necessity"]["all"][f"mean_{reader}"][last]["mean"] for reader in READERS}
    out["C4"]["at_the_last_pass"] = {
        "message_over_depth": None if not depth or all4 is None else all4 / depth,
        "largest_single_reader_over_all_four": None if not all4 or any(v is None for v in singles.values()) else max(singles.values()) / all4,
        "largest_single_reader": None if any(v is None for v in singles.values()) else max(singles, key=singles.get),
    }
    return out


def cell(e: dict, digits: int = 3) -> str:
    if e.get("mean") is None:
        return "–"
    return f"{e['mean']:.{digits}f} ({e['low']:.{digits}f} to {e['high']:.{digits}f})"


def tables(s: dict) -> str:
    passes = len(s["C2"]["coordinate"]["all"])
    readings = [f"read_by_pass{k}" for k in range(2, passes + 1)]
    text = "# Inkling capture: the numbers the predictions are scored on\n\nGenerated by `loopmem.runs.inkling_gpu_scores`. `[measured]`\n\n"
    text += (
        f"{s['prompts']} prompts, {s['positions']} positions (the first of each prompt left out). Intervals are 95%, from resampling whole "
        "prompts. Pass counts other than the shipped one are EXTRAPOLATION.\n\n"
    )
    text += "| Category | Prompts | Positions |\n|---|---|---|\n" + "".join(f"| {c} | {v['prompts']} | {v['positions']} |\n" for c, v in s["by_category"].items())
    c1 = s["C1"]
    text += f"\n## C1. The driver against the library's forward\n\n{c1['prompts_checked']} prompts checked. Largest difference of a logit: {c1['largest']:.2e}. Prompts at or above 1e-3: {c1['prompts_above_1e-3']}.\n"
    text += "\n## C2. What the cross-pass readers weight, and the tracked coordinate\n\nMean weight on block 3 (the weight on block 2 is one minus it):\n\n"
    text += "| Prompts | Reading pass | " + " | ".join(READERS) + " |\n|---|---|" + "---|" * len(READERS) + "\n"
    for name, by_pass in s["C2"]["weight_on_block3"].items():
        for reading, by_reader in by_pass.items():
            text += f"| {name} | {reading.removeprefix('read_by_pass')} | " + " | ".join(cell(by_reader[r]) for r in READERS) + " |\n"
    by_layer = s["C2"]["weight_on_block3_by_layer"]
    text += "\nBy core layer, all prompts (reading pass: " + ", ".join(READERS) + "):\n\n"
    text += "| Core layer | " + " | ".join(f"Read by pass {k.removeprefix('read_by_pass')}" for k in by_layer) + " |\n|---|" + "---|" * len(by_layer) + "\n"
    for layer in range(len(next(iter(by_layer.values())))):
        text += f"| {layer} | " + " | ".join(", ".join(f"{v:.2f}" for v in by_layer[k][layer]) for k in by_layer) + " |\n"
    text += "\nThe tracked coordinate of block 3, RMS-normalised:\n\n| Prompts | After pass | Mean | Share of positions where it is positive |\n|---|---|---|---|\n"
    for name, by_pass in s["C2"]["coordinate"].items():
        for after, e in by_pass.items():
            text += f"| {name} | {after.removeprefix('after_pass')} | {cell(e, 2)} | {100 * e['share_positive']:.1f}% |\n"
    text += "\n## C3. The relative step from pass to pass\n\nMedian over positions:\n\n| Prompts | " + " | ".join(k.replace("pass", "pass ").replace("_to_", " to ") for k in s["C3"]["overall"]["all"]) + " |\n|---|" + "---|" * (passes - 1) + "\n"
    for name, by_step in s["C3"]["overall"].items():
        text += f"| {name} | " + " | ".join("–" if e["median"] is None else f"{e['median']:.3f} ({e['low']:.3f} to {e['high']:.3f})" for e in by_step.values()) + " |\n"
    text += "\n| Category | " + " | ".join(k.replace("pass", "pass ").replace("_to_", " to ") for k in s["C3"]["overall"]["all"]) + " | Last step larger than the one before |\n|---|" + "---|" * passes + "\n"
    for c, by_step in s["C3"]["by_category"].items():
        values = list(by_step.values())
        text += f"| {c} | " + " | ".join(f"{v:.3f}" for v in values) + f" | {'yes' if values[-1] > values[-2] else 'no'} |\n"
    c4 = s["C4"]
    text += f"\n## C4. Message necessity and the depth-wise reference\n\n{c4['prompts_tested']} prompts tested, {c4['positions_tested']} positions. KL from the unedited output, nats, mean over positions; in brackets the share of positions whose top-1 token is unchanged.\n\n"
    for name, by_variant in c4["necessity"].items():
        text += f"Prompts: {name}.\n\n| What replaces the message | " + " | ".join(f"Read by pass {r.removeprefix('read_by_pass')}" for r in readings) + " |\n|---|" + "---|" * len(readings) + "\n"
        for variant, by_pass in by_variant.items():
            cells = [("–" if by_pass[r]["mean"] is None else f"{cell(by_pass[r])} [{by_pass[r]['top1_same']:.2f}]") for r in readings]
            text += f"| {variant} | " + " | ".join(cells) + " |\n"
        text += "\n"
    text += "The same mean replacement made to what a pass reads from the prelude:\n\n| Prompts | " + " | ".join(f"Read by pass {k}" for k in range(1, passes + 1)) + " |\n|---|" + "---|" * passes + "\n"
    for name, by_pass in c4["depth"].items():
        text += f"| {name} | " + " | ".join(cell(e) for e in by_pass.values()) + " |\n"
    last = c4["at_the_last_pass"]
    if last["message_over_depth"] is not None:
        text += f"\nAt the last pass the mean message costs {last['message_over_depth']:.1f} times what the mean prelude output costs. The largest single reader group ({last['largest_single_reader']}) costs {last['largest_single_reader_over_all_four']:.2f} of the four together.\n"
    text += "\nMean message, all four readers, by category:\n\n| Category | Prompts | " + " | ".join(f"Read by pass {r.removeprefix('read_by_pass')}" for r in readings) + " |\n|---|---|" + "---|" * len(readings) + "\n"
    for c, by_pass in c4["necessity_mean_all_by_category"].items():
        text += f"| {c} | {by_pass[readings[-1]]['prompts']} | " + " | ".join(cell(by_pass[r]) for r in readings) + " |\n"
    c5 = s["C5"]
    text += "\n## C5. Routing\n\nShare of a pass's experts that the pass before also chose at the same layer and position:\n\n| Prompts | " + " | ".join(k.replace("pass", "passes ").replace("_and_", " and ") for k in c5["shared_with_previous_pass"]["all"]) + " |\n|---|" + "---|" * (passes - 1) + "\n"
    for name, by_pair in c5["shared_with_previous_pass"].items():
        text += f"| {name} | " + " | ".join(cell(e) for e in by_pair.values()) + " |\n"
    text += "\nForced routing on the later passes, KL from the unedited output:\n\n| Prompts | Pass 1's experts | Own experts moved one position along |\n|---|---|---|\n"
    for name, by_variant in c5["forced"].items():
        text += f"| {name} | {cell(by_variant['pass1_experts'])} | {cell(by_variant['own_experts_one_position_along'])} |\n"
    text += "\n## C6. Low-information positions\n\nA case is one prompt and one reading pass. The mean message is given at the positions of the class only; next to it, random sets of as many other positions.\n\n"
    text += "| Positions | Read by pass | Cases | Costs more than every random set | More than the median random set | Mean KL at later positions | Same for the random sets |\n|---|---|---|---|---|---|---|\n"
    for name, by_pass in s["C6"].items():
        for reading, e in by_pass.items():
            text += (
                f"| {name} | {reading.removeprefix('read_by_pass')} | {e['cases']} | {e['above_every_control']} ({100 * e['above_every_control'] / e['cases']:.0f}%) | "
                f"{e['above_the_median_control']} ({100 * e['above_the_median_control'] / e['cases']:.0f}%) | {e['candidate_mean_kl']:.4f} | {e['control_mean_kl']:.4f} |\n"
            )
    text += "\n## Next-token loss by pass count (EXTRAPOLATION below the shipped count)\n\nNats, mean over positions.\n\n| Prompts | " + " | ".join(("1 pass" if k == "1_passes" else k.replace("_", " ")) for k in s["next_token_loss"]["all"]) + " |\n|---|" + "---|" * passes + "\n"
    for name, by_count in s["next_token_loss"].items():
        text += f"| {name} | " + " | ".join(cell(e) for e in by_count.values()) + " |\n"
    return text


def main(directory: str, name: str = "d66_scores") -> None:
    d = Path(directory)
    result = scores(d)
    (d / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    text = tables(result)
    (d / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
