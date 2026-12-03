"""The "where found" test on toys with known answers (NOTES/decisions.md D81, item C).

    uv run python -m loopmem.runs.toy_where_found results/phase1 [output folder]

On Inkling the direction of each leading eigenvalue of a pass map was cleared at the position it belongs to, next to
matched random directions, and what came back was read as "the loop carries what it holds along these directions, in
plain view of the input and the output" (results/phase3/SUMMARY.md). What the test returns when a known thing is
there had not been checked. The message-passing toys give three known things:

- **Content that must be carried.** The counter toys answer ``start + passes``. The pass count is not in the input,
  so the count has to travel through the state from pass to pass, and the output layers read it.
- **Directions the output layers cannot read.** They take ``b2 + b3``, so the antisymmetric part ``(v, -v)`` of any
  direction of the state ``[b2; b3]`` leaves the output exactly where it was. In the pointer toys trained at a fixed
  count Phase 1 found that subspace in use between passes.
- **Directions the pass does not keep**: eigenvalues from the middle of the spectrum, which a dense Jacobian gives
  on a toy and Arnoldi does not give on Inkling.

For each toy, some fresh prompts and each state a later pass reads: the dense Jacobian of the one-position pass map
at a scored position (float64), the six leading eigenvalues and three from the middle of the spectrum, and for the
direction of each (two directions for a complex pair) the test of ``loopmem.interventions.batched_tests`` at that
position: cleared by the mean of that pass, next to the frozen number of random controls matched in variance within
a pass, with plain edits and with edits of matched size. In raw state coordinates, where the eigenvalue relation
and the unreadable part are exact; and, for the direction itself, in the reader's view as on Inkling. The
antisymmetric and the symmetric part of each direction are tested as subspaces of their own.

One json per model (a model whose json exists is skipped), then ``summary.json`` and ``tables.md``.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.interventions.batched_tests import measure_rows
from loopmem.interventions.counter_swap import reader_view
from loopmem.interventions.subspace import matched_random_subspaces, orthonormalise, principal_coordinates
from loopmem.jacobian.dense import dense_jacobian
from loopmem.probes.pass_counter import class_mean_directions
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.toy_battery import analysis_passes, rounded, scored_positions
from loopmem.runs.toy_summary import fmt, table
from loopmem.toy.analysis import Loaded, generator, load
from loopmem.toy.loops import bind

TASKS = ("cnt_lin", "cnt_mod", "ptr")
SETTINGS = {"population_prompts": 512, "prompts": 8, "seed": 590000, "leading": 6, "middle_ranks": (20, 40, 60), "max_passes": 6, "max_k": 4}
MEASURES = {"edit_share": "removed_share/{k}", "effect_next": "effect_between/{k}", "effect_last": "effect_last",
            "persistence_next": "persistence/{k}/pass{next}", "persistence_after": "persistence/{k}/pass{after}"}  # fmt: skip


def flat(measure: dict, prefix: str = "") -> dict:
    """A nested measurement as ``{"a/b/c": number}``."""
    out = {}
    for key, value in measure.items():
        if isinstance(value, dict):
            out.update(flat(value, f"{prefix}{key}/"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
            out[f"{prefix}{key}"] = float(value)
    return out


def against(rows: list[dict], k: int) -> dict:
    """The first row (the candidate) next to the others (its controls), for the measures at the state of pass k."""
    candidate, controls = flat(rows[0]), [flat(r) for r in rows[1:]]
    out = {}
    for name, pattern in MEASURES.items():
        key = pattern.format(k=k, next=k + 1, after=k + 2)
        if key not in candidate:
            continue
        others = [c[key] for c in controls if key in c]
        out[name] = {
            "candidate": candidate[key],
            "controls_min": min(others),
            "controls_median": float(np.median(others)),
            "controls_max": max(others),
            "controls_below": sum(o < candidate[key] for o in others),
            "controls": len(others),
        }
    return out


def direction_sets(values: np.ndarray, vectors: np.ndarray, leading: int, middle_ranks: tuple) -> list[dict]:
    """Sets of real unit directions from a full eigendecomposition (``vectors`` has the eigenvectors as columns):
    one set per eigenvalue among the ``leading`` largest in modulus and for each rank in ``middle_ranks`` (0 is
    the largest). A complex pair gives one set of two directions, the real and the imaginary part of its
    eigenvector; its second member is skipped."""
    order = np.argsort(-np.abs(values), kind="stable")
    chosen = [(int(i), "leading") for i in order[:leading]] + [(int(order[r]), "middle") for r in middle_ranks if r < len(order)]
    out, used = [], []
    for index, group in chosen:
        value, vector = values[index], vectors[:, index]
        is_real = abs(value.imag) < 1e-9 * max(abs(value), 1e-12)
        if any(abs(value - np.conj(u)) < 1e-9 * max(abs(value), 1e-12) for u in used) and not is_real:
            continue
        used.append(value)
        parts = [vector.real] if is_real else [vector.real, vector.imag]
        rows = np.stack([p / np.linalg.norm(p) for p in parts if np.linalg.norm(p) > 1e-9])
        out.append({"eigenvalue": [float(value.real), float(value.imag)], "modulus": float(abs(value)), "real": bool(is_real), "group": group, "raw": rows})
    return out


def halves(basis: torch.Tensor, sign: int) -> torch.Tensor:
    """The part of a subspace of the state ``[b2; b3]`` that is antisymmetric (``sign`` -1: ``(v, -v)``, which the
    output layers cannot read) or symmetric (+1: ``(v, v)``) in the two block sums, as an orthonormal basis (empty
    if there is none)."""
    d = basis.shape[1] // 2
    v = (basis[:, :d] + sign * basis[:, d:]) / 2
    rows = torch.cat([v, sign * v], dim=1)
    return orthonormalise(rows) if float(rows.norm()) > 1e-6 * float(basis.norm()) else rows[:0]


def overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Share of the subspace ``a`` inside ``b``."""
    return float((a.double() @ b.double().T).pow(2).sum() / len(a))


@torch.no_grad()
def population(loaded: Loaded, passes: int, n_prompts: int, seed: int) -> dict:
    """From fresh prompts, at the scored positions: the mean state of every pass and the variance within a pass,
    raw and in the reader's view; for a counter toy the subspace that separates the counts."""
    task, model = loaded.task, loaded.model
    positions = scored_positions(loaded)
    batch = task.sample(n_prompts, generator(seed))
    states = bind(model, batch.fields, seed=seed).run(passes)[:, :, positions]  # [passes, prompts, scored, dim]
    d = model.cfg.d_model
    out = {}
    for name, x in (("raw", states), ("view", reader_view(states, d))):
        flat_states = x.flatten(1, 2)
        covariance = torch.stack([torch.cov(s.double().T) for s in flat_states]).mean(0)
        out[name] = {"means": flat_states.mean(1), "covariance": covariance, "decomposition": principal_coordinates(covariance)}
    if loaded.spec.task.startswith("cnt"):
        start = batch.truth["start"]
        counts = torch.stack([start + k for k in range(1, passes + 1)])  # [passes, prompts]
        if task.cyclic:
            counts = counts % task.modulus
        classes = {int(c): i for i, c in enumerate(sorted(set(counts.flatten().tolist())))}
        y = torch.tensor([classes[int(c)] for c in counts.flatten()])
        out["count_subspace"] = class_mean_directions(states[:, :, -1].flatten(0, 1).double(), y, len(classes)).float()
    return out


def test_point(loaded: Loaded, pop: dict, fields: torch.Tensor, k: int, passes: int, n_controls: int, settings: dict, seed: int) -> list[dict]:
    """Every direction set of one prompt at the state of pass k, tested at the last scored position."""
    model, d = loaded.model, loaded.model.cfg.d_model
    position = scored_positions(loaded)[-1]
    with torch.no_grad():
        loop = bind(model, fields, seed=seed)
        clean = loop.run(passes)
        clean_logits = loop.readout(clean[-1])
        wide = bind(model, fields.expand(n_controls + 1, -1, -1), seed=seed)
    state64 = clean[k - 1].double()
    jacobian = dense_jacobian(bind(loaded.model64, fields, seed=seed).position_map(state64, position), state64[0, position].clone())
    values, vectors = np.linalg.eig(jacobian.numpy())
    scored = torch.zeros(fields.shape[1], dtype=torch.bool)
    scored[position] = True
    antisymmetric = torch.cat([torch.eye(d), -torch.eye(d)], dim=1) / 2**0.5
    g = generator(seed + 7919 * k)

    def measure(basis: torch.Tensor, space: str, kinds: tuple) -> tuple[dict, dict]:
        p = pop[space]
        controls = [b.float() for b in matched_random_subspaces(p["covariance"], basis, n_controls, g, decomposition=p["decomposition"])]
        bases = torch.stack([basis.float(), *controls])
        out, kept = {}, {}
        for kind in kinds:
            rows, first = measure_rows(
                wide, bases, p["means"], clean, clean_logits, [k], passes, [position], scored, match_first=kind == "resized", raw=space == "raw", hidden=d
            )
            out[kind], kept = against(rows, k), first
        return out, kept

    records = []
    for item in direction_sets(values, vectors, settings["leading"], tuple(settings["middle_ranks"])):
        raw = torch.from_numpy(item["raw"]).float()
        basis = orthonormalise(raw)
        found, kept = measure(basis, "raw", ("plain", "resized"))
        edit, after = kept[k]["edit"][0].double(), kept[k]["next_difference"][0].double()
        predicted = jacobian @ edit
        record = {
            **{key: item[key] for key in ("eigenvalue", "modulus", "real", "group")},
            "k": k,
            "dim": len(basis),
            "antisymmetric_share": overlap(basis, antisymmetric),
            "count_overlap": overlap(basis, pop["count_subspace"]) if "count_subspace" in pop else None,
            "linear": {
                "edit_over_state": float(edit.norm() / state64[0, position].norm()),
                "gain_predicted": float(predicted.norm() / edit.norm()),
                "gain_found": float(after.norm() / edit.norm()),
                "relative_error": float((after - predicted).norm() / predicted.norm()),
            },
            "raw": found,
        }
        for name, sign in (("antisymmetric_part", -1), ("symmetric_part", 1)):
            part = halves(basis, sign)
            record[name] = measure(part, "raw", ("resized",))[0]["resized"] if len(part) else None
        with torch.enable_grad():
            x = clean[k - 1][0, position]
            seen = torch.stack([torch.func.jvp(lambda s: reader_view(s, d), (x,), (r,))[1] for r in raw])
        view_basis = orthonormalise(seen.detach().float())
        record["view"] = measure(view_basis, "view", ("resized",))[0]["resized"] if len(view_basis) else None
        records.append(record)
    return records


def model_report(loaded: Loaded, n_controls: int, settings: dict = SETTINGS) -> dict:
    passes = min(analysis_passes(loaded), settings["max_passes"])
    ks = list(range(1, min(passes, settings["max_k"] + 1)))
    pop = population(loaded, passes, settings["population_prompts"], settings["seed"])
    batch = loaded.task.sample(settings["prompts"], generator(settings["seed"] + 1))
    points = []
    for index in range(settings["prompts"]):
        for k in ks:
            sets = test_point(loaded, pop, batch.fields[index : index + 1], k, passes, n_controls, settings, settings["seed"] + 100 * index)
            points.append({"prompt": index, "k": k, "sets": sets})
    spec = loaded.spec
    return {
        "id": spec.id, "task": spec.task, "variant": spec.variant, "seed": spec.seed, "passes": passes, "ks": ks, "position": scored_positions(loaded)[-1],
        "count_subspace_dim": len(pop["count_subspace"]) if "count_subspace" in pop else None, "points": points,
    }  # fmt: skip


# --- summary --------------------------------------------------------------------------------------------------------


def rank_correlation(a: list[float], b: list[float]) -> float | None:
    """Spearman's rank correlation, by ranks with ties broken by order (the data are continuous)."""
    if len(a) < 3:
        return None
    ranks = lambda v: np.argsort(np.argsort(np.asarray(v))).astype(float)  # noqa: E731
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def summarise(reports: dict, near: float = 0.95) -> dict:
    """The counts the predictions of D81 (C1 to C6) are scored on."""
    sets = [(r, point, s) for r in reports.values() for point in r["points"] for s in point["sets"]]

    def persistence(space: str) -> dict:
        have = [(s["modulus"], s["raw"]["resized"]["persistence_next"] if space == "raw" else (s["view"] or {}).get("persistence_next")) for _, _, s in sets]
        have = [(m, p) for m, p in have if p]
        high = [p for m, p in have if m >= near]
        low = [p for m, p in have if m < 0.5]
        return {
            "sets": len(have),
            "rank_correlation_with_modulus": rank_correlation([m for m, _ in have], [p["candidate"] for _, p in have]),
            "median_ratio_to_modulus": float(np.median([p["candidate"] / m for m, p in have])) if have else None,
            "near_or_above_1": {"sets": len(high), "above_every_control": sum(p["controls_below"] == p["controls"] for p in high),
                                "median": float(np.median([p["candidate"] for p in high])) if high else None,
                                "median_of_control_medians": float(np.median([p["controls_median"] for p in high])) if high else None},
            "below_0.5": {"sets": len(low), "persistence_below_0.6": sum(p["candidate"] < 0.6 for p in low),
                          "median": float(np.median([p["candidate"] for p in low])) if low else None},
        }  # fmt: skip

    parts = [(r, s["antisymmetric_part"]) for r, _, s in sets if s["antisymmetric_part"]]
    fixed_pointer = [p for r, p in parts if r["task"] == "ptr" and r["variant"] == "fixed"]
    counter_points = [(r, point) for r in reports.values() if r["task"].startswith("cnt") for point in r["points"]]
    best = []
    for r, point in counter_points:
        leading = [s for s in point["sets"] if s["group"] == "leading"]
        top = max(leading, key=lambda s: s["count_overlap"])
        best.append({"overlap": top["count_overlap"], "chance": r["count_subspace_dim"] / (2 * 64), "effect_next": top["raw"]["resized"]["effect_next"],
                     "effect_last": top["raw"]["resized"]["effect_last"], "modulus": top["modulus"], "persistence_next": top["raw"]["resized"]["persistence_next"]})  # fmt: skip
    linear = [s["linear"] for _, _, s in sets]
    edit_ratio = [s["raw"]["plain"]["edit_share"]["candidate"] / s["raw"]["plain"]["edit_share"]["controls_median"] for _, _, s in sets]
    by_model = {}
    for r in reports.values():
        mine = [s for point in r["points"] for s in point["sets"]]
        lead = [s for s in mine if s["group"] == "leading"]
        by_model[r["id"]] = {
            "points": len(r["points"]),
            "sets": len(mine),
            "leading_modulus_median": float(np.median([max(s["modulus"] for s in point["sets"]) for point in r["points"]])),
            "leading_sets_near_or_above_1": sum(s["modulus"] >= near for s in lead),
            "persistence_next_median_leading": float(np.median([s["raw"]["resized"]["persistence_next"]["candidate"] for s in lead])),
            "controls_persistence_median": float(np.median([s["raw"]["resized"]["persistence_next"]["controls_median"] for s in mine])),
            "effect_next_above_every_control": sum(s["raw"]["resized"]["effect_next"]["controls_below"] == s["raw"]["resized"]["effect_next"]["controls"] for s in lead),
            "effect_last_above_every_control": sum(s["raw"]["resized"]["effect_last"]["controls_below"] == s["raw"]["resized"]["effect_last"]["controls"] for s in lead),
            "leading_sets": len(lead),
            "antisymmetric_share_median_leading": float(np.median([s["antisymmetric_share"] for s in lead])),
        }
    found = {
        "models": len(reports),
        "sets": len(sets),
        "C1_C2": {"raw": persistence("raw"), "view": persistence("view")},
        "C3": {"cases": len(parts), "largest_effect_at_the_output": max((p["effect_last"]["candidate"] for _, p in parts), default=None),
               "largest_effect_at_the_output_of_a_control": max((p["effect_last"]["controls_max"] for _, p in parts), default=None)},
        "C4": {"sets": len(fixed_pointer), "above_the_median_control": sum(p["effect_next"]["candidate"] > p["effect_next"]["controls_median"] for p in fixed_pointer),
               "above_every_control": sum(p["effect_next"]["controls_below"] == p["effect_next"]["controls"] for p in fixed_pointer)},
        "C5": {"operating_points": len(best), "with_a_leading_direction_0.3_inside_the_count_subspace": sum(b["overlap"] >= 0.3 for b in best),
               "median_best_overlap": float(np.median([b["overlap"] for b in best])) if best else None, "chance": best[0]["chance"] if best else None},
        "C6": {"operating_points": len(best), "above_every_control": sum(b["effect_next"]["controls_below"] == b["effect_next"]["controls"] for b in best),
               "above_the_median_control": sum(b["effect_next"]["candidate"] > b["effect_next"]["controls_median"] for b in best),
               "at_the_output_above_every_control": sum(b["effect_last"]["controls_below"] == b["effect_last"]["controls"] for b in best)},
        "linear": {"sets": len(linear), "within_20_percent": sum(x["relative_error"] < 0.2 for x in linear), "median_edit_over_state": float(np.median([x["edit_over_state"] for x in linear])),
                   "median_relative_error": float(np.median([x["relative_error"] for x in linear]))},
        "edit_size_over_median_control": {"median": float(np.median(edit_ratio)), "min": min(edit_ratio), "max": max(edit_ratio)},
        "by_model": by_model,
    }  # fmt: skip
    return rounded(json.loads(json.dumps(found, default=lambda x: x.item())), 6)


def tables(summary: dict) -> str:
    s = summary
    text = (
        '# The "where found" test on toys with known answers\n\nGenerated by `loopmem.runs.toy_where_found`. '
        f"{s['models']} message-passing toys, {s['sets']} direction sets (the six leading eigenvalues and three from the middle of the spectrum of the dense "
        "one-position Jacobian, at every operating point). Each is cleared at its position next to 20 controls matched in variance within a pass; "
        "comparisons of effects are against controls with edits of matched size.\n\n## By model\n\n"
    )
    text += table(
        ["model", "operating points", "leading modulus, median", "leading sets near or above 1", "persistence in the next state: leading sets, median", "controls, median",
         "leading sets whose effect exceeds every control: next pass reads", "output layers read", "antisymmetric share of the leading sets, median"],
        [[name, m["points"], fmt(m["leading_modulus_median"], 3), f"{m['leading_sets_near_or_above_1']} of {m['leading_sets']}", fmt(m["persistence_next_median_leading"], 3),
          fmt(m["controls_persistence_median"], 3), f"{m['effect_next_above_every_control']} of {m['leading_sets']}", f"{m['effect_last_above_every_control']} of {m['leading_sets']}",
          fmt(m["antisymmetric_share_median_leading"], 2)] for name, m in s["by_model"].items()],
    )  # fmt: skip
    text += "\n## Against the predictions\n\n"
    rows = []
    for space, label in (("raw", "raw coordinates"), ("view", "reader's view")):
        p = s["C1_C2"][space]
        rows += [
            [f"C1, {label}: rank correlation of persistence in the next state with the modulus", f"{fmt(p['rank_correlation_with_modulus'], 2)} over {p['sets']} sets (median persistence over modulus {fmt(p['median_ratio_to_modulus'], 2)})"],
            [f"C1, {label}: sets of modulus 0.95 or more that exceed every control", f"{p['near_or_above_1']['above_every_control']} of {p['near_or_above_1']['sets']} (median {fmt(p['near_or_above_1']['median'], 3)}; controls {fmt(p['near_or_above_1']['median_of_control_medians'], 3)})"],
            [f"C2, {label}: sets of modulus below 0.5 with a persistence below 0.6", f"{p['below_0.5']['persistence_below_0.6']} of {p['below_0.5']['sets']} (median {fmt(p['below_0.5']['median'], 3)})"],
        ]
    rows += [
        ["C3: largest output effect of an antisymmetric part when the output layers read it, nats", f"{fmt(s['C3']['largest_effect_at_the_output'], 12)} over {s['C3']['cases']} cases (largest of a control: {fmt(s['C3']['largest_effect_at_the_output_of_a_control'], 4)})"],
        ["C4: pointer toys at a fixed count: antisymmetric parts whose effect when the next pass reads them exceeds the median control", f"{s['C4']['above_the_median_control']} of {s['C4']['sets']} ({s['C4']['above_every_control']} exceed every control)"],
        ["C5: counter toys: operating points with a leading direction at least 0.3 inside the count subspace", f"{s['C5']['with_a_leading_direction_0.3_inside_the_count_subspace']} of {s['C5']['operating_points']} (median of the best {fmt(s['C5']['median_best_overlap'], 2)}; chance {fmt(s['C5']['chance'], 2)})"],
        ["C6: counter toys: that direction's effect when the next pass reads it replaced exceeds every control", f"{s['C6']['above_every_control']} of {s['C6']['operating_points']} (the median control: {s['C6']['above_the_median_control']}; at the output, every control: {s['C6']['at_the_output_above_every_control']})"],
        ["The edit: within 20% of the Jacobian's answer", f"{s['linear']['within_20_percent']} of {s['linear']['sets']} (median edit {fmt(100 * s['linear']['median_edit_over_state'], 2)}% of the state; median relative error {fmt(s['linear']['median_relative_error'], 2)})"],
        ["The plain edit over its median control's (controls matched in variance within a pass)", f"median {fmt(s['edit_size_over_median_control']['median'], 2)} ({fmt(s['edit_size_over_median_control']['min'], 2)} to {fmt(s['edit_size_over_median_control']['max'], 2)})"],
    ]  # fmt: skip
    return text + table(["", "Number"], rows)


def main(base: str, output: str | None = None) -> None:
    base_dir = Path(base)
    out = Path(output) if output else base_dir / "where_found_v1"
    (out / "models").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    n_controls = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]["random_controls_per_subspace"]
    manifest = json.loads((base_dir / "train_manifest.json").read_text(encoding="utf-8"))["models"]
    commit = git_commit()
    reports = {}
    for model_id, entry in manifest.items():
        spec = entry["spec"]
        if spec["arch"] != "msg" or spec["task"] not in TASKS:
            continue
        target = out / "models" / f"{model_id}.json"
        if not target.exists():
            t0 = time.time()
            report = rounded(model_report(load(Path(entry["checkpoint"])), n_controls), 8)
            report.update(git_commit=commit, checkpoint_sha256=file_sha256(Path(entry["checkpoint"])), settings={k: list(v) if isinstance(v, tuple) else v for k, v in SETTINGS.items()},
                          controls=n_controls, seconds=round(time.time() - t0, 1))  # fmt: skip
            target.write_text(json.dumps(report), encoding="utf-8", newline="\n")
            log(f"{model_id}: {len(report['points'])} operating points, {sum(len(p['sets']) for p in report['points'])} direction sets, {report['seconds']:.0f}s")
        reports[model_id] = json.loads(target.read_text(encoding="utf-8"))
    summary = summarise(reports)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out / "tables.md").write_text(tables(summary), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
