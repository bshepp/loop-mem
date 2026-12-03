"""The numbers the predictions of NOTES/decisions.md D77 and D79 are scored on: the subspace tests of the Jacobian
directions, where they were found and as subspaces of every position. The rows are named after the predictions of
D77; for a run with controls of matched size (D79) the same rows are read against those controls.

    uv run python -m loopmem.runs.inkling_subspace_scores results/phase3/subspaces_gpu_v1 [name of the output, default d77_scores]

No model is loaded. Reads ``summary.json``, ``local_summary.json`` and the per-prompt records of a finished run of
``inkling_subspaces``; writes ``d77_scores.json`` and ``d77_scores.md`` into the directory.
"""

import json
import sys
from pathlib import Path

import numpy as np

from loopmem.runs.toy_summary import fmt, table


def share(rows: list[dict], measure: str) -> dict:
    """Of the sets that have the measure: how many exceed every control, and how many the median control."""
    have = [r[measure] for r in rows if r.get(measure) and r[measure]["controls"]]
    return {
        "sets": len(have),
        "above_every_control": sum(m["controls_below"] == m["controls"] for m in have),
        "above_the_median_control": sum(m["candidate"] > m["controls_median"] for m in have),
        "median": float(np.median([m["candidate"] for m in have])) if have else None,
        "median_of_control_medians": float(np.median([m["controls_median"] for m in have])) if have else None,
        "median_ratio_to_the_median_control": float(np.median([m["candidate"] / m["controls_median"] for m in have if m["controls_median"] > 0])) if any(m["controls_median"] > 0 for m in have) else None,
    }


def held_out_edit_sizes(directory: Path) -> dict:
    """For every candidate: what its edit removes over what its median control's removes, per held-out prompt and
    edited pass; the median and the range over those. 1 means the controls' edits are as large as the candidate's."""
    ratios: dict = {}
    for path in sorted((directory / "prompts").glob("*.json")):
        for name, entry in json.loads(path.read_text(encoding="utf-8"))["subspaces"].items():
            for k, value in entry["candidate"].get("removed_share", {}).items():
                others = [c["removed_share"][k] for c in entry["controls"]]
                if others:
                    ratios.setdefault(name, []).append(value / float(np.median(others)))
    return {name: {"median": float(np.median(v)), "min": min(v), "max": max(v)} for name, v in ratios.items()}


def scores(directory: Path) -> dict:
    local = json.loads((directory / "local_summary.json").read_text(encoding="utf-8"))
    held_out = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    least = local["least"]
    tested = [r for r in local["sets"] if "skipped" not in r]
    near = [r for r in tested if r["modulus"] >= least]
    rest = [r for r in tested if r["modulus"] < least]
    linear = [r["linear"] for r in tested if r["linear"]]
    checks = [
        json.loads(path.read_text(encoding="utf-8")).get("batched_against_one_at_a_time")
        for folder in ("prompts", "local")
        for path in sorted((directory / folder).glob("*.json"))
    ]
    checks = [c for c in checks if c]
    candidates = held_out["subspaces"]

    def verdict(name: str) -> dict | None:
        return candidates[name]["verdict"] if name in candidates else None

    pooled = sorted(name for name in candidates if name.startswith("jacobian_all_"))
    return {
        "least": least,
        "sets": {"tested": len(tested), "near_or_above_1": len(near), "rest": len(rest), "not_tested": len(local["sets"]) - len(tested),
                 "prompts": len({r["prompt"] for r in tested})},  # fmt: skip
        "L1": share(near, "persistence_next"),
        "L2": {"near_or_above_1": share(near, "persistence_next"), "rest": share(rest, "persistence_next")},
        "L3": {"sets": len(linear), "edit_between_0.3_and_3_percent": sum(0.003 <= x["edit_over_state"] <= 0.03 for x in linear),
               "median_edit_over_state": float(np.median([x["edit_over_state"] for x in linear])) if linear else None},  # fmt: skip
        "L4": {"sets": len(linear), "within_20_percent": sum(x["relative_error"] < 0.2 for x in linear),
               "median_relative_error": float(np.median([x["relative_error"] for x in linear])) if linear else None},  # fmt: skip
        "L5": {"near_or_above_1": share(near, "effect_next"), "rest": share(rest, "effect_next")},
        "L6": {"near_or_above_1_at_S1": share([r for r in near if r["point"] == "S1"], "persistence_after"), "rest_at_S1": share([r for r in rest if r["point"] == "S1"], "persistence_after")},
        "L7": {"near_or_above_1": len(near), "qualify": sum(bool(r["verdict"] and r["verdict"]["qualifies"]) for r in near),
               "qualify_among_the_rest": sum(bool(r["verdict"] and r["verdict"]["qualifies"]) for r in rest)},  # fmt: skip
        "effect_last": {"near_or_above_1": share(near, "effect_last"), "rest": share(rest, "effect_last")},
        "swap": {"near_or_above_1": share(near, "donor_likeness_next"), "rest": share(rest, "donor_likeness_next")},
        "edit_size": {
            "sets": len(tested),
            "larger_than_every_control": sum(r["edit_share"]["controls_below"] == r["edit_share"]["controls"] for r in tested),
            "median_ratio_to_the_median_control": float(np.median([r["edit_share"]["candidate"] / r["edit_share"]["controls_median"] for r in tested])) if tested else None,
        },
        "matched_size": {
            measure: {"near_or_above_1": share(near, f"{measure}_matched"), "rest": share(rest, f"{measure}_matched")}
            for measure in ("effect_next", "effect_last", "persistence_next", "persistence_after")
            if any(r.get(f"{measure}_matched") for r in tested)
        },
        "held_out_prompts": held_out["prompts"],
        "G1_G2": {name: verdict(name) for name in pooled},
        "G3": verdict("reader_weights"),
        "G4": verdict("gate_inputs"),
        "G5": {"candidates": len(candidates), "qualify": sorted(name for name, c in candidates.items() if c["verdict"] and c["verdict"]["qualifies"])},
        "held_out_edit_size": held_out_edit_sizes(directory),
        "held_out_effects": {
            name: {key: {field: c["measurements"][key][field] for field in ("candidate", "controls_min", "controls_median", "controls_max")}
                   for key in ("effect_between/1", "effect_between/2", "effect_last") if key in c["measurements"]}
            for name, c in candidates.items()
        },
        "G6": {"checked": len(checks), "largest_difference": max((c["largest_difference"] for c in checks), default=None),
               "largest_value": max((c["largest_value"] for c in checks), default=None)},  # fmt: skip
    }


def tables(s: dict) -> str:
    part = lambda m: f"{m['above_every_control']} of {m['sets']}"  # noqa: E731
    text = (
        "# Subspace tests of the Jacobian directions: the numbers the predictions are scored on\n\nGenerated by `loopmem.runs.inkling_subspace_scores`. "
        f"{s['sets']['tested']} direction sets tested where they were found, on {s['sets']['prompts']} prompts: {s['sets']['near_or_above_1']} with an eigenvalue of "
        f"modulus {s['least']:g} or more and {s['sets']['rest']} below; {s['sets']['not_tested']} not tested. {s['held_out_prompts']} held-out prompts.\n\n"
        "## Where found\n\n"
    )
    rows = []
    for label, key in (("persistence in the next state", "L2"), ("output effect when the next pass reads it replaced", "L5"),
                       ("output effect when the output layers read it replaced", "effect_last"), ("swap: donor-likeness in the next state", "swap")):  # fmt: skip
        for group, title in (("near_or_above_1", f"modulus {s['least']:g} or more"), ("rest", "below")):
            m = s[key][group]
            rows.append([label, title, m["sets"], m["above_every_control"], m["above_the_median_control"], fmt(m["median"], 4), fmt(m["median_of_control_medians"], 4), fmt(m["median_ratio_to_the_median_control"], 2)])
    for group, title in (("near_or_above_1_at_S1", f"modulus {s['least']:g} or more, found at the state pass 2 reads"), ("rest_at_S1", "below, found at the state pass 2 reads")):
        m = s["L6"][group]
        rows.append(["persistence two passes on (state of pass 3)", title, m["sets"], m["above_every_control"], m["above_the_median_control"], fmt(m["median"], 4), fmt(m["median_of_control_medians"], 4), fmt(m["median_ratio_to_the_median_control"], 2)])
    titles = {"effect_next": "output effect when the next pass reads it replaced", "effect_last": "output effect when the output layers read it replaced",
              "persistence_next": "persistence in the next state", "persistence_after": "persistence two passes on (state of pass 3)"}  # fmt: skip
    for measure, groups in s["matched_size"].items():
        for group, title in (("near_or_above_1", f"modulus {s['least']:g} or more"), ("rest", "below")):
            m = groups[group]
            rows.append([f"{titles[measure]}, controls of matched size", title, m["sets"], m["above_every_control"], m["above_the_median_control"], fmt(m["median"], 4), fmt(m["median_of_control_medians"], 4), fmt(m["median_ratio_to_the_median_control"], 2)])
    text += table(["measure", "sets", "measured", "above every control", "above the median control", "median, direction", "median, controls", "median ratio of the direction to its median control"], rows)
    e = s["edit_size"]
    text += (
        f"\nSize of the edit: what mean ablation removes along a direction is larger than along every one of its controls for {e['larger_than_every_control']} of "
        f"{e['sets']} sets; the median ratio to the median control is {fmt(e['median_ratio_to_the_median_control'], 1)}.\n"
    )
    text += "\n## Against the predictions\n\n"
    verdicts = lambda v: "–" if v is None else ", ".join(f"{key.split('_')[0]}: {'yes' if flag else 'no'}" for key, flag in v.items() if key != "qualifies") + f"; qualifies: {'yes' if v['qualifies'] else 'no'}"  # noqa: E731
    text += table(
        ["", "Number"],
        [
            ["L1: sets near or above 1 whose persistence in the next state exceeds every control", part(s["L1"])],
            ["L2: median persistence in the next state, near or above 1 against the rest", f"{fmt(s['L2']['near_or_above_1']['median'], 3)} against {fmt(s['L2']['rest']['median'], 3)}"],
            ["L3: sets whose edit is 0.3% to 3% of the state's length", f"{s['L3']['edit_between_0.3_and_3_percent']} of {s['L3']['sets']} (median {fmt(None if s['L3']['median_edit_over_state'] is None else 100 * s['L3']['median_edit_over_state'], 2)}%)"],
            ["L4: sets answered within 20% of the Jacobian's answer", f"{s['L4']['within_20_percent']} of {s['L4']['sets']} (median relative error {fmt(s['L4']['median_relative_error'], 2)})"],
            ["L5: sets near or above 1 whose output effect exceeds every control", part(s["L5"]["near_or_above_1"])],
            ["L6: sets near or above 1 found at the state pass 2 reads, still missing more in the state of pass 3 than every control", part(s["L6"]["near_or_above_1_at_S1"])],
            ["L7: sets near or above 1 that meet all four conditions", f"{s['L7']['qualify']} of {s['L7']['near_or_above_1']} (among the rest: {s['L7']['qualify_among_the_rest']})"],
            *[[f"G1, G2: `{name}`, conditions", verdicts(v)] for name, v in s["G1_G2"].items()],
            ["G3: reader-weight directions, conditions", verdicts(s["G3"])],
            ["G4: gate directions, conditions", verdicts(s["G4"])],
            ["G5: candidates that qualify on the held-out prompts", f"{len(s['G5']['qualify'])} of {s['G5']['candidates']}" + (f" ({', '.join(s['G5']['qualify'])})" if s["G5"]["qualify"] else "")],
            ["G6: largest difference between batched and one-at-a-time effects, nats", f"{fmt(s['G6']['largest_difference'], 6)} over {s['G6']['checked']} checks (largest effect {fmt(s['G6']['largest_value'], 4)})"],
        ],
    )  # fmt: skip
    if s["held_out_edit_size"]:
        text += "\n## Held-out prompts: size of the edit, and the effects\n\nThe candidate's edit over its median control's (what is removed, as a share of the view), and the output effects in nats.\n\n"
        rows = []
        for name, e in s["held_out_edit_size"].items():
            effects = s["held_out_effects"].get(name, {})
            cell = lambda key: "–" if key not in effects else f"{fmt(effects[key]['candidate'], 4)} ({fmt(effects[key]['controls_min'], 4)} to {fmt(effects[key]['controls_max'], 4)})"  # noqa: E731
            rows.append([name, f"{fmt(e['median'], 2)} ({fmt(e['min'], 2)} to {fmt(e['max'], 2)})", cell("effect_between/1"), cell("effect_between/2"), cell("effect_last")])
        text += table(["candidate", "edit size over the median control's: median (range)", "effect, state of pass 1 replaced (controls)", "effect, state of pass 2 replaced (controls)",
                       "effect, last state replaced for the output layers (controls)"], rows)  # fmt: skip
    return text


def main(directory: str, name: str = "d77_scores") -> None:
    d = Path(directory)
    result = scores(d)
    (d / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    text = tables(result)
    (d / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
