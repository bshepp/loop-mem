"""Turn the Phase 1 outputs into markdown tables: ``<output_dir>/tables.md``.

    uv run python -m loopmem.runs.toy_summary results/phase1

Reads ``train_manifest.json``, ``battery/*.json`` and, if present, ``thresholds_fit.json``. The tables are the
evidence behind ``SUMMARY.md``; nothing is computed here beyond selecting, rounding and counting.
"""

import json
import sys
from pathlib import Path

from loopmem.interventions.memory_tests import scratch_verdict

DECODABLE = 0.5  # thresholds.yaml: selection_rule.probes.decodable


def fmt(x, digits: int = 2) -> str:
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if x != x:  # NaN
        return "–"
    if abs(x) >= 1000 or (abs(x) < 0.001 and x != 0):
        return f"{x:.1e}"
    return f"{x:.{digits}f}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def span(values: list[float], digits: int = 2) -> str:
    values = [v for v in values if v is not None and v == v]
    if not values:
        return "–"
    low, high = min(values), max(values)
    return fmt(low, digits) if fmt(low, digits) == fmt(high, digits) else f"{fmt(low, digits)}–{fmt(high, digits)}"


def load(out_dir: Path):
    manifest = json.loads((out_dir / "train_manifest.json").read_text(encoding="utf-8"))["models"]
    battery = {}
    for path in sorted((out_dir / "battery").glob("*.json")):
        battery[path.stem] = json.loads(path.read_text(encoding="utf-8"))["sections"]
    return manifest, battery


def key_of(entry: dict) -> tuple:
    s = entry["spec"]
    return (s["task"], s["arch"], s["variant"])


def models_table(manifest: dict) -> str:
    groups: dict[tuple, list] = {}
    for entry in manifest.values():
        groups.setdefault(key_of(entry), []).append(entry)
    rows = []
    for (task, arch, variant), entries in groups.items():
        at_trained = [min(e["accuracy_at_trained_passes"].values()) for e in entries]
        last_trained = [list(e["accuracy_at_trained_passes"].values())[-1] for e in entries]
        beyond = lambda n: span([e["accuracy_by_passes"].get(str(n)) for e in entries])
        trained = entries[0]["spec"]
        passes = f"1–{trained['n_max']}" if variant == "sampled" else str(trained["n_fixed"])
        rows.append(
            [
                task, arch, variant, passes, entries[0]["parameters"],
                f"{sum(e['solved'] for e in entries)}/{len(entries)}",
                span(last_trained, 3), span(at_trained, 3), beyond(16), beyond(64),
            ]
        )  # fmt: skip
    header = ["task", "architecture", "variant", "trained passes", "parameters", "seeds solved",
              "accuracy at largest trained count", "lowest over trained counts", "at 16 passes", "at 64 passes"]  # fmt: skip
    return table(header, rows)


def staircase_table(manifest: dict) -> str:
    """Model output by amount of sequential work and pass count: the behavioural ground truth for the probes."""
    rows = []
    for model_id, entry in manifest.items():
        s = entry["spec"]
        if s["arch"] == "untied" or s["task"].startswith("cnt"):
            continue
        work = entry["accuracy_by_work"]
        for n in ("1", "2", "3", "4", "6"):
            if n in work and work[n]:
                rows.append([model_id, n] + [fmt(v) for v in work[n].values()])
    width = max((len(r) for r in rows), default=2)
    header = ["model", "passes"] + [f"work {i}" for i in range(width - 2)]
    return table(header, [r + [""] * (width - len(r)) for r in rows])


def ripple_probe_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        content = sections.get("content")
        if not content or not ({"prefix_parity", "carry_in"} & set(content["variables"])):
            continue
        (name, entry), = content["variables"].items()
        real = [r for r in entry["by_pass"] if r["pass"] >= 1 or "untied" in model_id]
        can = [r["can_exist"]["accuracy"] for r in real if "can_exist" in r]
        cannot = [r["cannot_exist_yet"]["accuracy"] for r in real if "cannot_exist_yet" in r]
        base = [r["cannot_exist_yet"]["base_rate"] for r in real if "cannot_exist_yet" in r]
        control = [r["can_exist"]["control_accuracy"] for r in real if "can_exist" in r]
        rows.append([model_id, name, content["reach_per_pass"], span(can, 3), span(cannot, 3), span(base, 3), span(control, 3)])
    header = ["model", "variable", "reach per pass", "probe accuracy where the value can exist",
              "where it cannot exist yet", "base rate there", "shuffled-label control"]  # fmt: skip
    return table(header, rows)


def first_pass(values: list, passes: list[int], threshold: float, minimum_pass: int = 1):
    for k, v in zip(passes, values):
        if k >= minimum_pass and v is not None and v >= threshold:
            return k
    return None


def pointer_probe_table(manifest: dict, battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        content = sections.get("content")
        if not content or "answer" not in content["variables"]:
            continue
        passes = content["passes"]
        minimum = 0 if "untied" in model_id else 1
        work = manifest[model_id]["accuracy_by_work"]
        row = [model_id]
        for j in range(1, 5):
            entry = content["variables"][f"node_after_{j}_hops"]
            selectivity = [None if r is None else r["selectivity"] for r in entry["state"]]
            probe_first = first_pass(selectivity, passes, DECODABLE, minimum)
            output_first = None
            for n in sorted(work, key=int):
                if work[n].get(f"hops={j}", 0) >= 0.98:
                    output_first = int(n)
                    break
            row += [fmt(probe_first), fmt(output_first)]
        prelude = content["variables"]["node_after_1_hops"]["prelude_output"]
        row.append(fmt(None if prelude is None else prelude["selectivity"]))
        answer = content["variables"]["answer"]["state"][-1]
        row.append(fmt(None if answer is None else answer["accuracy"]))
        row.append(fmt(None if answer is None or "mlp" not in answer else answer["mlp"]["accuracy"]))
        hop_count = content["variables"]["hop_count"]
        row.append(span([None if r is None else r["selectivity"] for r in hop_count["state"][minimum:]]))
        rows.append(row)
    header = ["model"]
    for j in range(1, 5):
        header += [f"node after {j} hops: first pass decodable", f"first pass output right for {j}-hop queries"]
    header += ["node after 1 hop from the prelude output (selectivity)", "answer at the last pass: linear probe accuracy",
               "non-linear probe accuracy", "hop count from the state (selectivity)"]
    return table(header, rows)


def counter_probe_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        content = sections.get("content")
        if not content or "pass_count" not in content["variables"]:
            continue
        v = content["variables"]
        other = v.get("phase") or v.get("total")
        index = sections.get("pass_index") or {}
        rows.append(
            [
                model_id, fmt(v["pass_count"]["accuracy"]), fmt(v["pass_count"]["selectivity"]),
                fmt(other["accuracy"]), fmt(other["selectivity"]),
                fmt(index.get("accuracy")), fmt(index.get("selectivity")),
            ]
        )  # fmt: skip
    header = ["model", "pass count: accuracy", "selectivity", "target value (phase or total): accuracy", "selectivity",
              "pass-index probe on held-out prompts: accuracy", "selectivity"]  # fmt: skip
    return table(header, rows)


def pass_index_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        index = sections.get("pass_index")
        if not index:
            continue
        rows.append(
            [model_id, len(index["passes"]), fmt(index["accuracy"]), fmt(index["control_accuracy"]), fmt(index["selectivity"]),
             " ".join(fmt(r) for r in index["recall_by_pass"])]
        )  # fmt: skip
    return table(["model", "passes", "accuracy", "shuffled-label control", "selectivity", "recall by pass"], rows)


def pointer_swap_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        swap = sections.get("swap")
        if not swap or "time_shift" in swap:
            continue
        for hops, entry in swap.items():
            h = int(hops.split("=")[1])
            for k, at in entry["swap_after_pass"].items():
                shares = at["whole_state"]["predicted_by_hops_remaining"]
                best = max(shares, key=lambda r: shares[r])
                pipeline = str(at["passes_remaining"])
                links = at["links"]
                best_link = max(links, key=lambda j: links[j]["matches_prediction_for_this_link"])
                control = at["random_subspace"]
                rows.append(
                    [
                        model_id, h, k, at["passes_remaining"], fmt(at["whole_state"]["receiver_own_answer"]),
                        f"{fmt(shares[best])} (r={best})", fmt(shares.get(pipeline)),
                        f"{fmt(links[best_link]['matches_prediction_for_this_link'])} (link {best_link})",
                        fmt(links[best_link]["receiver_own_answer"]),
                        fmt(at["all_links_together"]["receiver_own_answer"]) + f" ({at['all_links_together']['dim']} dims)",
                        control["matched_to_link"],
                        fmt(control["receiver_own_answer_mean"]), fmt(control.get("candidate_variance_share")),
                        fmt(control.get("control_overlap_with_candidate_mean")),
                    ]
                )  # fmt: skip
    header = ["model", "hops", "swap after pass", "passes remaining", "whole state: share keeping own answer",
              "share matching the best prediction", "share matching the pipeline prediction (r = passes remaining)",
              "one link's subspace: best share matching its prediction", "share keeping own answer for that link",
              "all links' subspaces together: share keeping own answer", "controls matched to link", "controls: share keeping own answer", "that link's share of variance",
              "control overlap with it"]  # fmt: skip
    return table(header, rows)


def counter_swap_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        swap = sections.get("swap")
        if not swap or "time_shift" not in swap:
            continue
        for label, e in swap["time_shift"].items():
            rows.append([model_id, "time shift", label, fmt(e["matches_shifted_count"]), fmt(e["matches_unshifted_count"])])
        for label, e in swap["prompt_swap"].items():
            rows.append([model_id, "prompt swap", label, fmt(e["matches_donor_start"]), fmt(e["matches_receiver_start"])])
    header = ["model", "intervention", "detail", "share matching the prediction (shifted count / donor's start)",
              "share matching the alternative (unshifted / receiver's start)"]  # fmt: skip
    return table(header, rows)


def clear_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        clear = sections.get("clear")
        if not clear:
            continue
        for label, by_pass in clear["interventions"].items():
            cell = lambda j, key: fmt(by_pass[str(j)][key]) if str(j) in by_pass else "–"
            rows.append(
                [
                    model_id, label,
                    " ".join(cell(j, "output_accuracy_within_reach") for j in range(1, 7)),
                    " ".join(cell(j, "output_accuracy_beyond_reach") for j in range(1, 7)),
                    " ".join(cell(j, "output_accuracy_last_position") for j in range(1, 7)),
                ]
            )  # fmt: skip
    header = ["model", "what was replaced by its mean after the last trained pass",
              "output accuracy within reach, 1..6 passes later", "beyond reach", "at the last position"]  # fmt: skip
    return table(header, rows)


def clear_control_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        clear = sections.get("clear")
        if not clear:
            continue
        c = clear["random_control"]
        latch = clear["latch_probe_direction"]
        rows.append(
            [
                model_id, clear["linear_directions_found"], fmt(c["candidate_variance_share"]),
                fmt(c["control_overlap_with_candidate_mean"]), fmt(c["chance_overlap"]),
                fmt(latch["update_ratio"], 1), fmt(latch["restoring_cosine"]),
            ]
        )  # fmt: skip
    header = ["model", "linear directions found (cap 16)", "their share of state variance", "overlap of matched controls with them",
              "overlap expected by chance", "latch: update when cleared over update when intact", "cosine with what was removed"]  # fmt: skip
    return table(header, rows)


def scratch_table(battery: dict, much_less: float | None) -> str:
    rows = []
    for model_id, sections in battery.items():
        scratch = sections.get("scratch")
        if not scratch:
            continue
        for label, e in scratch.items():
            c = e["random_controls"]
            verdict = scratch_verdict(e, c["each"], much_less) if much_less is not None and "each" in c else None
            marks = ["–"] * 5 if verdict is None else [fmt(v) for v in verdict.values()]
            low = lambda key: fmt(min(x[key] for x in c["each"]), 3) if "each" in c else "–"
            rows.append(
                [
                    model_id, label, e["dim"], fmt(e["input_variance"], 3), low("input_variance"),
                    span(e["state_variance_first_passes"], 3),
                    fmt(e["effect_between_max"], 3), fmt(c["effect_between_max"]["max"], 3),
                    fmt(e["effect_last"], 3), low("effect_last"), fmt(c["effect_last"]["max"], 3),
                    fmt(e["last_over_between"], 3), fmt(e.get("variance_share")), fmt(e.get("control_overlap_with_candidate_mean")),
                ]
                + marks
            )  # fmt: skip
    header = ["model", "candidate subspace", "dim", "1: variance in the input state", "smallest among 20 controls",
              "2: variance after passes 1–2", "3: effect of ablating between passes (KL, largest)", "largest among 20 controls",
              "4: effect of ablating at the output", "smallest among 20 controls", "largest among 20 controls", "ratio 4 / 3",
              "share of state variance", "control overlap", "1 holds", "2 holds", "3 holds", "4 holds", "qualifies"]  # fmt: skip
    return table(header, rows)


def much_less_tables(out_dir: Path) -> tuple[str, float | None]:
    path = out_dir / "much_less_fit.json"
    if not path.exists():
        return "_not fitted yet_\n", None
    fit = json.loads(path.read_text(encoding="utf-8"))
    parts = [f"Cut-off chosen: **{fit['cutoff']}** (from the cases declared in advance).\n\n"]
    rows = []
    for name in ("declared_in_advance", "with_case_added_after_preview"):
        for cutoff, by_split in fit[name]["by_cutoff"].items():
            rows.append(
                [name.replace("_", " "), cutoff]
                + [f"{fmt(by_split[k]['balanced_accuracy'], 3)} (n={by_split[k]['n']})" for k in ("fit", "held_out")]
                + [fmt(by_split[k][r]) for k in ("fit", "held_out") for r in ("recall_much_less", "recall_not_much_less")]
            )
    header = ["set of cases", "cut-off", "balanced accuracy, fitting models", "held-out models", "fit: recall of much-less cases",
              "fit: recall of the others", "held out: recall of much-less cases", "held out: recall of the others"]  # fmt: skip
    parts.append(table(header, rows))
    rows = [
        [c["model"], c["candidate"], c["split"], "much less" if c["much_less_by_construction"] else "not much less",
         fmt(c["effect_between_max"], 3), fmt(c["effect_last"], 3), fmt(c["ratio"], 3)]
        for c in fit["cases"]
    ]  # fmt: skip
    header = ["model", "candidate subspace", "split", "status by construction", "effect between passes", "effect at the output", "ratio"]
    parts.append("\nCases:\n\n" + table(header, rows))
    return "".join(parts), fit["cutoff"]


def message_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        message = sections.get("message")
        if not message:
            continue
        for label, e in message["passes"].items():
            rows.append([model_id, fmt(message["clean_accuracy"], 3), label] + [fmt(e[k]["accuracy"], 3) for k in ("mean_message", "other_prompt_message", "no_message")])
    header = ["model", "clean accuracy", "message replaced", "accuracy with the mean message", "with another prompt's message", "with no message"]
    return table(header, rows)


def jacobian_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        jac, traj = sections.get("jacobian"), sections.get("trajectory")
        if not jac:
            continue
        points = jac["operating_points"]
        last = points[max(points, key=int)]
        full, one = last["full_sequence"], last["one_position"]
        errors, large = [], []
        for e in points.values():
            p = e["perturbation"]
            errors.append(abs(p["measured_rms_ratio"]["0.0001"] / p["predicted_rms_ratio"] - 1))
            large.append(p["measured_rms_ratio"]["0.1"])
        arnoldi = [e["full_sequence"]["arnoldi_max_error"] for e in points.values() if "arnoldi_max_error" in e["full_sequence"]]
        cycle = jac.get("cycle_product")
        step = last.get("relative_step_into_this_pass") or {}
        period = jac.get("reference_period_at_position")
        rows.append(
            [
                model_id, json.dumps(traj["reference_labels_scored_positions"]).replace('"', "") if traj else "–",
                jac.get("reference_label_at_position", "–") + (f" (period {period})" if period and period > 1 else ""),
                fmt(step.get("largest"), 3),
                max(points, key=int), fmt(full["spectral_radius"], 3), full["above_0.9"], full["complex_near_unit_circle"],
                full["real_near_plus_1"], full["above_1"], fmt(full["largest_singular_value"]), fmt(one["spectral_radius"], 3),
                fmt(cycle["spectral_radius"], 3) if cycle else "–",
                fmt(max(errors), 3), span(large, 3), fmt(max(arnoldi)) if arnoldi else "–",
            ]
        )  # fmt: skip
    header = ["model", "reference class of scored positions (16 prompts)", "reference class of the Jacobian's prompt at its position",
              "relative step into the operating point (largest over positions)", "operating point (pass)", "spectral radius, full sequence",
              "eigenvalues above 0.9", "complex near unit circle", "real near +1", "above 1", "largest singular value",
              "spectral radius, one position", "spectral radius of the 5-pass product",
              "perturbation ratio: largest relative gap, measured vs Jacobian", "measured ratio at 10% perturbation",
              "Arnoldi vs dense: largest error"]  # fmt: skip
    return table(header, rows)


def trajectory_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        t = sections.get("trajectory")
        if not t:
            continue
        at = lambda key, p: fmt(dict(zip(t["passes"], t[key])).get(p), 3) if t.get(key) else "–"
        rows.append(
            [
                model_id, t["n_trajectories"], json.dumps(t["reference_labels"]).replace('"', ""),
                json.dumps(t["reference_periods"]).replace('"', "") if t["reference_periods"] else "–",
                at("relative_step_median", 8), at("relative_step_median", 32), at("relative_step_median", 128),
                at("relative_step_max", 128), " ".join(fmt(v) for v in t["recurrence_at_last_pass_median"]),
            ]
        )  # fmt: skip
    header = ["model", "trajectories", "reference labels", "cycle periods", "median relative step at pass 8", "at 32", "at 128",
              "largest at 128", "median recurrence at lags 1..8, last pass"]  # fmt: skip
    return table(header, rows)


def lens_table(battery: dict) -> str:
    rows = []
    for model_id, sections in battery.items():
        lenses = sections.get("lenses")
        if not lenses or not lenses["by_pass"]:
            continue
        by_pass = lenses["by_pass"]
        rows.append(
            [
                model_id, span([r["coda_accuracy"] for r in by_pass]), span([r["logit_lens_accuracy"] for r in by_pass]),
                span([r["top1_agreement"] for r in by_pass]),
                fmt(max(abs(r["coda_accuracy"] - r["logit_lens_accuracy"]) for r in by_pass)),
            ]
        )  # fmt: skip
    header = ["model", "coda-lens accuracy over passes", "logit-lens accuracy over passes", "top-1 agreement", "largest accuracy gap at one pass"]
    return table(header, rows)


def thresholds_tables(out_dir: Path) -> str:
    path = out_dir / "thresholds_fit.json"
    if not path.exists():
        return "_not fitted yet_\n"
    fit = json.loads(path.read_text(encoding="utf-8"))
    parts = [table(["threshold", "value"], [[k, v] for k, v in fit["thresholds"].items()])]
    parts.append(
        f"\nFit score {fit['fit_score']:.4f}, held-out score {fit['held_out_score']:.4f}; "
        f"{fit['n_tied']} of {fit['n_grid']} grid points within the tie margin.\n"
    )
    parts.append("\nReference labels available: " + json.dumps(fit["reference_label_totals"]) + "\n\n")
    rows = []
    for window, by_split in fit["by_window"].items():
        for split, e in by_split.items():
            rows.append(
                [window, split, e["n_labelled"], fmt(e["balanced_accuracy"], 3)]
                + [fmt(e["recall"].get(c), 3) for c in ("converged", "cyclic", "drifting", "chaotic")]
                + [json.dumps(e["unlabelled"]).replace('"', "")]
            )
    header = ["window (passes)", "split", "labelled trajectories", "balanced accuracy", "recall: converged", "cyclic", "drifting",
              "chaotic", "labels given to trajectories without a reference"]  # fmt: skip
    parts.append(table(header, rows))
    rows = []
    for window, by_split in fit["by_window"].items():
        for truth, predicted in by_split["held_out"]["confusion"].items():
            rows.append([window, truth, json.dumps(predicted).replace('"', "")])
    parts.append("\nHeld-out confusion:\n\n" + table(["window", "reference", "classified as"], rows))
    return "".join(parts)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    manifest, battery = load(out)
    much_less_text, much_less = much_less_tables(out)
    sections = [
        ("Models", models_table(manifest)),
        ("Output accuracy by sequential work and pass count", staircase_table(manifest)),
        ("Content probes: parity and addition", ripple_probe_table(battery)),
        ("Content probes: pointer task", pointer_probe_table(manifest, battery)),
        ("Content probes: pass counter", counter_probe_table(battery)),
        ("Pass-index probe", pass_index_table(battery)),
        ("Swap test: pointer task", pointer_swap_table(battery)),
        ("Swap test: pass counter", counter_swap_table(battery)),
        ("Clear test: parity and addition", clear_table(battery)),
        ("Clear test: controls and latch", clear_control_table(battery)),
        ("Scratch-subspace conditions: pointer task", scratch_table(battery, much_less)),
        ("Scratch-subspace test: the much-less cut-off", much_less_text),
        ("Message necessity (msg)", message_table(battery)),
        ("Jacobian and perturbation", jacobian_table(battery)),
        ("Trajectories and reference labels", trajectory_table(battery)),
        ("Coda lens and logit lens", lens_table(battery)),
        ("Thresholds", thresholds_tables(out)),
    ]
    text = "# Phase 1 tables\n\nGenerated by `loopmem.runs.toy_summary` from the manifest and battery files in this folder.\n"
    for title, body in sections:
        text += f"\n## {title}\n\n{body}"
    (out / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out / 'tables.md'} ({len(text):,} characters)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
