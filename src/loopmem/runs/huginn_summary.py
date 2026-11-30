"""Turn a Phase 2 run into markdown tables: ``<output_dir>/tables.md``.

    uv run python -m loopmem.runs.huginn_summary results/phase2/local_v1

Reads ``manifest.json``, ``metrics.json`` and the per-prompt records under ``prompts/``. Nothing is computed here
beyond pooling, counting and rounding; the tables are the evidence behind the replication note.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from loopmem.runs.toy_summary import fmt, table

CLASSES = ("converged", "cyclic", "chaotic", "drifting", "unclassified")
STATISTICS = ("step", "return_distance", "separation_rate", "update_cosine", "step_ratio")


def load(out_dir: Path, prompts_dir: str = "prompts") -> tuple[dict, dict, list[dict]]:
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    order = {p["id"]: i for i, p in enumerate(manifest["prompts"])}
    records = [json.loads(p.read_text(encoding="utf-8")) for p in (out_dir / prompts_dir).glob("*.json")]
    return manifest, metrics, sorted(records, key=lambda r: order.get(r["id"], len(order)))


def run_table(manifest: dict, records: list[dict]) -> str:
    rows = []
    for category in dict.fromkeys(p["category"] for p in manifest["prompts"]):
        done = [r for r in records if r["category"] == category]
        planned = sum(p["category"] == category for p in manifest["prompts"])
        tokens = [r["n_tokens"] for r in done]
        rows.append(
            [
                category, f"{len(done)}/{planned}", sum(t - 1 for t in tokens), f"{min(tokens)}–{max(tokens)}" if tokens else "–",
                sum("perturbation" in r for r in done), sum("jacobian" in r for r in done), sum("swap" in r for r in done),
                sum("second_seed" in r for r in done), sum(len(r.get("errors", {})) for r in done),
                fmt(sum(r["seconds"]["total"] for r in done) / 3600) if done else "–",
            ]
        )  # fmt: skip
    header = ["category", "prompts done", "positions analysed (first position left out)", "tokens per prompt",
              "with perturbation table", "with Jacobian", "with swap test", "with second initial state",
              "optional sections that failed", "hours"]  # fmt: skip
    return table(header, rows)


def series_table(metrics: dict, key: str, steps_key: str, columns: tuple = ("median", "p90", "max")) -> str:
    rows = [[step] + [fmt(metrics[key][c][i], 4) for c in columns] for i, step in enumerate(metrics[steps_key])]
    return table(["recurrence"] + list(columns), rows)


def classes_table(metrics: dict) -> str:
    rows = []
    for window, entry in metrics["classes_by_window"].items():
        total = sum(entry["all"].values())
        rows.append(
            [window, total]
            + [f"{entry['all'].get(c, 0)} ({100 * entry['all'].get(c, 0) / total:.2f}%)" for c in CLASSES]
            + [entry["labelled_converged_and_meets_drift_rule"]]
        )
    return table(["recurrences seen", "positions"] + list(CLASSES) + ["labelled converged and also meets the drift rule"], rows)


def classes_by_category_table(metrics: dict, window: str) -> str:
    entry = metrics["classes_by_window"].get(window)
    if not entry:
        return "_window not reached_\n"
    rows = []
    for category, counts in entry["by_category"].items():
        total = sum(counts.values())
        rows.append([category, total] + [f"{counts.get(c, 0)} ({100 * counts.get(c, 0) / total:.1f}%)" for c in CLASSES])
    return table(["category", "positions"] + list(CLASSES), rows)


def not_converged_table(records: list[dict], window: str, limit: int = 60) -> str:
    """Every position that is not labelled converged at the given window, with the statistics the rules look at."""
    rows = []
    for r in records:
        labels = r["labels"].get(window)
        if labels is None:
            continue
        stats = r["statistics"][window]
        steps = dict(zip(r["report_steps"], np.array(r["relative_step"], dtype=float)))
        for position, label in enumerate(labels):
            if position == 0 or label == "converged":
                continue
            rows.append(
                [r["id"], r["category"], position, label]
                + [fmt(stats[k][position], 4) for k in STATISTICS]
                + [fmt(float(steps[s][position]), 4) if s in steps else "–" for s in (64, 128, 512)]
            )
    note = f"\n{len(rows)} positions; the first {limit} are shown.\n" if len(rows) > limit else f"\n{len(rows)} positions.\n"
    header = ["prompt", "category", "position", "label", "largest relative step in the tail", "smallest return distance (lags 2–8)",
              "twin separation rate per recurrence", "update cosine", "step ratio", "relative step at 64", "at 128", "at 512"]  # fmt: skip
    return table(header, rows[:limit]) + note


def decode_table(metrics: dict) -> str:
    rows = []
    for i, step in enumerate(metrics["decode_steps"]):
        rows.append(
            [
                step, fmt(metrics["coda_kl"]["median"][i], 5), fmt(metrics["coda_kl"]["max"][i], 4),
                fmt(metrics["lens_kl"]["median"][i], 5), fmt(metrics["lens_kl"]["max"][i], 4),
                fmt(metrics["top1_already_final"][i], 3), fmt(metrics["coda_and_logit_lens_same_top1"][i], 3),
            ]
        )  # fmt: skip
    header = ["recurrence", "coda-lens KL from the step before: median", "max", "logit-lens KL: median", "max",
              "share of positions whose top-1 is already the final one", "coda lens and logit lens agree on top-1"]  # fmt: skip
    return table(header, rows)


def answers_table(metrics: dict) -> str:
    rows = []
    for category, entry in metrics.get("first_answer_token", {}).items():
        rows.append([category, entry["n"], "top-1 accuracy"] + [fmt(v) for v in entry["top1_accuracy"]])
        rows.append([category, entry["n"], "mean probability"] + [fmt(v) for v in entry["mean_probability"]])
    return table(["category", "prompts", "first answer token"] + [str(s) for s in metrics["decode_steps"]], rows)


def second_seed_table(metrics: dict) -> str:
    second = metrics.get("second_seed")
    if not second:
        return "_no prompt with a second initial state yet_\n"
    rows = [[s, fmt(a, 5), fmt(b, 4)] for s, a, b in zip(second["report_steps"], second["relative_distance_median"], second["relative_distance_max"])]
    text = table(["recurrence", "relative distance between the two runs: median over positions", "max"], rows)
    return text + f"\nSame final top-1 at every position: {second['same_final_top1_everywhere']} of {second['n_prompts']} prompts.\n"


def perturbation_tables(records: list[dict]) -> str:
    """Per-recurrence ratio pooled over prompts, for every choice of injection step, size, positions and horizon."""
    cells: dict[tuple, list[float]] = {}
    by_category: dict[tuple, list[float]] = {}
    for r in records:
        for row in r.get("perturbation", []):
            for horizon, v in row["by_horizon"].items():
                cells.setdefault((row["inject_at_step"], row["rel_eps"], row["positions"], int(horizon)), []).append(v["per_recurrence"])
                if row["positions"] == "all" and row["rel_eps"] == 0.1:
                    by_category.setdefault((r["category"], row["inject_at_step"], int(horizon)), []).append(v["per_recurrence"])
    if not cells:
        return "_no perturbation table yet_\n"
    horizons = sorted({k[3] for k in cells})
    rows = []
    for inject, eps, where in sorted({k[:3] for k in cells}):
        row = [inject, eps, where, len(cells[(inject, eps, where, horizons[0])])]
        for h in horizons:
            v = cells.get((inject, eps, where, h), [])
            row.append(f"{fmt(float(np.median(v)), 3)} ({fmt(min(v), 3)}–{fmt(max(v), 3)})" if v else "–")
        rows.append(row)
    header = ["injected at recurrence", "size (share of state norm)", "positions", "prompts"]
    header += [f"per-recurrence ratio over {h} recurrences: median (range)" for h in horizons]
    text = table(header, rows)
    rows = []
    for category, inject in sorted({k[:2] for k in by_category}):
        rows.append([category, inject] + [fmt(float(np.median(by_category[(category, inject, h)])), 3) if (category, inject, h) in by_category else "–" for h in horizons])
    text += "\nBy category, size 0.1, all positions (median over prompts):\n\n"
    return text + table(["category", "injected at recurrence"] + [f"over {h}" for h in horizons], rows)


def jacobian_table(records: list[dict]) -> str:
    rows = []
    for r in records:
        steps = dict(zip(r["report_steps"], np.array(r["relative_step"], dtype=float)))
        for step, entry in r.get("jacobian", {}).items():
            at = int(step.removeprefix("step"))
            for label, v in entry.items():
                moduli = sorted(np.abs(np.array(v["real"]) + 1j * np.array(v["imag"])), reverse=True)
                rows.append(
                    [
                        r["id"], r["n_tokens"], at, label.replace("_", " "), v["dim"], fmt(v["converged"]), v["n_returned"],
                        " ".join(fmt(float(m), 3) for m in moduli), int(sum(m > 1 for m in moduli)), int(sum(m > 0.9 for m in moduli)),
                        fmt(float(np.nanmax(steps[at][1:])), 4) if at in steps else "–", fmt(v["seconds"] / 60, 1),
                    ]
                )  # fmt: skip
    if not rows:
        return "_no Jacobian run yet_\n"
    header = ["prompt", "tokens", "at recurrence", "map", "dimension", "Arnoldi converged", "eigenvalues returned",
              "moduli of the leading eigenvalues", "above 1", "above 0.9", "largest relative step into that recurrence", "minutes"]  # fmt: skip
    return table(header, rows)


def decay_rows(records: list[dict], floor: float = 1e-5) -> list[dict]:
    """For every prompt with a Jacobian: how fast the step shrinks late in the trajectory, next to the leading
    eigenvalue modulus at the latest operating point measured.

    Near a fixed point the step shrinks by the modulus of the leading eigenvalue per recurrence, so the two numbers
    come from independent measurements of the same thing. The largest step over positions is set against the
    whole-sequence map. The step of the last position is set against the one-position map there: in a causal model
    the last position, once the earlier ones have settled, moves under exactly that map (a rate above that
    eigenvalue means the earlier positions were still moving). The rate is taken over the latest pair of reported
    recurrences at which the step is still above ``floor``, clear of the float32 noise level of about 1e-6.
    """
    rows = []
    for r in records:
        if not r.get("jacobian"):
            continue
        at = max(int(step.removeprefix("step")) for step in r["jacobian"])
        entry = r["jacobian"][f"step{at}"]
        steps = np.array(r["relative_step"], dtype=float)  # [reported recurrences, positions]
        series = {"largest step over positions": ("full_sequence", np.nanmax(steps[:, 1:], axis=1)), "step of the last position": ("one_position", steps[:, -1])}
        for what, (label, values) in series.items():
            if label not in entry:
                continue
            usable = [i for i in range(1, len(values)) if values[i] > floor and values[i - 1] > floor]
            if not usable:
                continue
            i = usable[-1]
            a, b = r["report_steps"][i - 1], r["report_steps"][i]
            moduli = np.abs(np.array(entry[label]["real"]) + 1j * np.array(entry[label]["imag"]))
            rows.append(
                {
                    "prompt": r["id"], "tokens": r["n_tokens"], "what": what, "interval": (a, b), "rate": float((values[i] / values[i - 1]) ** (1 / (b - a))),
                    "map": label.replace("_", " "), "jacobian_at": at, "leading_modulus": float(moduli.max()),
                }
            )  # fmt: skip
    return rows


def decay_table(records: list[dict]) -> str:
    rows = decay_rows(records)
    if not rows:
        return "_no Jacobian run yet_\n"
    header = ["prompt", "tokens", "series", "recurrences", "shrinks per recurrence by", "map", "Jacobian at recurrence", "leading eigenvalue modulus", "difference"]
    body = [
        [r["prompt"], r["tokens"], r["what"], f"{r['interval'][0]}–{r['interval'][1]}", fmt(r["rate"], 3), r["map"], r["jacobian_at"],
         fmt(r["leading_modulus"], 3), fmt(r["rate"] - r["leading_modulus"], 3)]
        for r in rows
    ]  # fmt: skip
    return table(header, body)


def late_decay_rows(records: list[dict], floor: float = 1e-5) -> list[dict]:
    """For every prompt: how fast its largest step shrinks over the latest pair of reported recurrences at which it
    is still above ``floor``, and the positions still moving at the start of that stretch.

    The model is causal, so the Jacobian of the whole-sequence map is block triangular and its eigenvalues are those
    of the one-position maps. Near the fixed point the largest step shrinks by the largest of their moduli, and the
    first position still moving is the one whose own map holds that eigenvalue. The rate is an estimate of the
    leading eigenvalue that costs nothing beyond the trajectory; where a Jacobian was computed the two can be
    compared (the table before this one, and the slow-modes follow-up).

    ``settled`` is false for a prompt whose largest step is still above ``floor`` at the last recurrence. Such a
    prompt has not reached a fixed point, and its rate is not an estimate of anything's eigenvalue.
    """
    rows = []
    for r in records:
        steps = np.array(r["relative_step"], dtype=float)  # [reported recurrences, positions]
        if steps.ndim != 2 or steps.shape[1] < 2:
            continue
        largest = np.nanmax(steps[:, 1:], axis=1)
        usable = [i for i in range(1, len(largest)) if largest[i] > floor and largest[i - 1] > floor]
        if not usable:
            continue
        i = usable[-1]
        a, b = r["report_steps"][i - 1], r["report_steps"][i]
        moving = [p for p in range(1, steps.shape[1]) if steps[i - 1, p] > floor]
        rows.append(
            {
                "prompt": r["id"], "category": r["category"], "tokens": r["n_tokens"], "interval": (a, b),
                "rate": float((largest[i] / largest[i - 1]) ** (1 / (b - a))), "first_moving": moving[0], "n_moving": len(moving),
                "settled": bool(largest[-1] <= floor), "last_step": float(largest[-1]), "last_recurrence": r["report_steps"][-1],
            }
        )  # fmt: skip
    return sorted(rows, key=lambda row: (row["settled"], -row["rate"]))


def late_decay_table(records: list[dict], near: float) -> str:
    rows = late_decay_rows(records)
    if not rows:
        return "_no prompt yet_\n"
    settled = [row for row in rows if row["settled"]]
    close = sum(row["rate"] >= 1 - near for row in settled)
    text = (
        f"{len(rows) - len(settled)} of {len(rows)} prompts are still moving at the last recurrence: they have not reached a fixed point "
        f"and their rate estimates nothing. Of the {len(settled)} that settled, {close} have a rate within {near} of 1 (the frozen "
        "`jacobian_near_unit_circle`). For a settled prompt the rate estimates the modulus of the leading eigenvalue of the "
        "whole-sequence map; it is measured on the trajectory, not on a Jacobian. A rate taken before recurrence 48 comes from a "
        "stretch where the step is still large and says less.\n\n"
    )
    header = ["prompt", "category", "tokens", "largest step at the last recurrence", "recurrences", "largest step shrinks per recurrence by",
              f"within {near} of 1", "first position still moving at the start", "positions still moving"]  # fmt: skip
    body = [
        [r["prompt"], r["category"], r["tokens"], fmt(r["last_step"], 4) if not r["settled"] else "below 1e-5", f"{r['interval'][0]}–{r['interval'][1]}",
         fmt(r["rate"], 3), ("yes" if r["rate"] >= 1 - near else "no") if r["settled"] else "not settled", r["first_moving"], r["n_moving"]]
        for r in rows
    ]  # fmt: skip
    return text + table(header, body)


def swap_crossovers(pairs: list[dict]) -> dict:
    """Per pair, the first recurrence after the swap at which the state is nearer the trajectory it was *not* taken
    from: after a state swap, nearer the receiver's own than the donor's (how long the donor's state is remembered);
    after an injection swap, nearer the donor's than the receiver's own (how long the receiver's state resists the
    new input). None for a pair that has not crossed within the recurrences followed."""
    out = {}
    for label, near, far in (("state_swap", "relative_distance_to_own_state", "relative_distance_to_donor_state"),
                             ("injection_swap", "relative_distance_to_donor_state", "relative_distance_to_own_state")):  # fmt: skip
        out[label] = [next((e["steps_after"] for e in s[label] if e[near] < e[far]), None) for s in pairs]
    return out


def swap_tables(records: list[dict]) -> str:
    pairs = [r["swap"] for r in records if "swap" in r]
    if not pairs:
        return "_no swap test yet_\n"
    differ = [s for s in pairs if s["own_and_donor_answers_differ"]]
    text = f"{len(pairs)} pairs of equal token length; the two prompts' final top-1 tokens differ in {len(differ)}. The output rows use those {len(differ)}; the distance rows use all pairs.\n\n"
    rows = []
    for label in ("state_swap", "injection_swap"):
        steps = [e["steps_after"] for e in pairs[0][label]]
        for i, g in enumerate(steps):
            own = [s[label][i]["top1_is_own_final"] for s in differ]
            donor = [s[label][i]["top1_is_donor_final"] for s in differ]
            to_own = [s[label][i]["relative_distance_to_own_state"] for s in pairs]
            to_donor = [s[label][i]["relative_distance_to_donor_state"] for s in pairs]
            rows.append(
                [
                    label.replace("_", " "), g, f"{sum(own)}/{len(own)}" if own else "–", f"{sum(donor)}/{len(donor)}" if donor else "–",
                    fmt(float(np.median(to_own)), 4), fmt(float(np.median(to_donor)), 4),
                ]
            )  # fmt: skip
    header = ["what the receiver was given at the swap", "recurrences after", "output is the receiver's own final token",
              "output is the donor's final token", "distance to the receiver's own trajectory (median, relative)",
              "distance to the donor's trajectory"]  # fmt: skip
    crossed = swap_crossovers(pairs)
    followed = pairs[0]["state_swap"][-1]["steps_after"]
    count = lambda values: ", ".join(f"{v if v is not None else f'more than {followed}'}: {values.count(v)}" for v in sorted(set(values), key=lambda v: (v is None, v)))  # noqa: E731
    text += (
        "Recurrences until the state is nearer the trajectory it was not taken from (value: number of pairs). After a state swap, "
        f"nearer the receiver's own trajectory than the donor's: {count(crossed['state_swap'])}. After an injection swap, nearer the donor's "
        f"trajectory than the receiver's own: {count(crossed['injection_swap'])}.\n\n"
    )
    return text + table(header, rows)


def main(out_dir: str, prompts_dir: str = "prompts") -> None:
    out = Path(out_dir)
    manifest, metrics, records = load(out, prompts_dir)
    last_window = max(metrics["classes_by_window"], key=int)
    near = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]["jacobian_near_unit_circle"]
    sections = [
        ("Run", run_table(manifest, records)),
        ("Relative step by recurrence, pooled over positions", series_table(metrics, "relative_step", "report_steps")),
        ("Cosine between consecutive updates", series_table(metrics, "update_cosine", "report_steps", ("median", "p90"))),
        ("Distance to the twin started 1e-4 away (relative)", series_table(metrics, "twin_distance", "report_steps")),
        ("Trajectory classes by how many recurrences the classifier sees", classes_table(metrics)),
        (f"Classes by category at {last_window} recurrences", classes_by_category_table(metrics, last_window)),
        ("Classes by category at 128 recurrences", classes_by_category_table(metrics, "128")),
        (f"Positions not labelled converged at {last_window} recurrences", not_converged_table(records, last_window)),
        ("Decoded output by recurrence", decode_table(metrics)),
        ("First answer token", answers_table(metrics)),
        ("Two initial states, same prompt", second_seed_table(metrics)),
        ("Perturbation ratio under the choices the literature leaves open", perturbation_tables(records)),
        ("Leading Jacobian eigenvalues", jacobian_table(records)),
        ("How fast the step shrinks, against the leading eigenvalue", decay_table(records)),
        ("Late decay of the step, every prompt", late_decay_table(records, near)),
        ("State swap and injection swap", swap_tables(records)),
    ]
    text = (
        "# Phase 2 tables\n\nGenerated by `loopmem.runs.huginn_summary` from the manifest, the pooled metrics and the per-prompt "
        f"records in this folder. {len(records)} of {len(manifest['prompts'])} prompts done.\n"
    )
    for title, body in sections:
        text += f"\n## {title}\n\n{body}"
    (out / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out / 'tables.md'} ({len(text):,} characters)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:])
