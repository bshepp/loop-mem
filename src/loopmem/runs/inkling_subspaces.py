"""Phase 3 step 7 on Inkling: subspace tests (NOTES/plan_revision_proposal.md, sections 2 and 4).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_subspaces configs/<run>.yaml

For every candidate subspace of the reader's view of the state (both block sums RMS-normalised, 2 x hidden numbers),
next to matched random subspaces (same dimension, same captured variance direction by direction; their number is the
frozen ``random_controls_per_subspace``):

- the four conditions of the scratch-subspace test: (1) the variance of the prelude output inside it and (2) the
  variance of the state of each pass inside it, both over the positions a finished ``inkling_phase3`` run stored (no
  model needed); (3) the output effect of replacing its content in the state of pass k as pass k+1 reads it; (4) the
  output effect of replacing it in the last state as the output layers read it. The verdict uses the frozen
  ``scratch_much_less_ratio``;
- clear: after the replacement, is the content back in the states of the later passes?
- latch: the update the next pass makes inside the subspace, with the content intact and with it cleared;
- swap: pass k+1 gets the subspace content of another prompt's state of pass k. Do the later states stay like the
  donor's, and does the output move towards the donor's?

Replacement is by the mean reader's view of that pass over the fit prompts (mean ablation); the swap is resample
ablation. Edits and scores leave out the first position, whose state depends on the first token alone. The tests run on
prompts that neither the means, the covariance nor the candidates were fitted on.

Candidates (config section ``candidates``): ``counter_run`` (the subspaces of a finished ``inkling_counter`` run),
``coordinates`` (a coordinate of both block sums, for the outlier coordinates), ``readers`` (the directions that
set the 48 cross-pass readers' weight on block 3), ``gates`` (leading directions of what the 48 message gates read
of the message), ``files`` (bases stored as ``.npy``, e.g. Jacobian directions), and two references whose status
is known in advance: ``principal`` (leading principal directions of the states, which the output layers certainly
read) and ``input_principal`` (leading principal directions of the prelude output, which fail condition 1).

Jacobian directions (config sections ``candidates.jacobian`` and ``local``). A finished ``inkling_jacobian`` run
keeps, for some eigenvalues of a pass map, a direction at one position of one prompt, in raw state coordinates.
The next pass reads the state normalised, so each direction is first carried into the reader's view by the
derivative of the normalisation at its own state: what a change of the raw state along it changes in what the pass
reads. It is then tested twice.

- Where it was found (``local``): the tests above with the edit made at that one position of that prompt, the
  output scored from that position on, next to matched random subspaces edited at the same position. With it, the
  pass's answer to the edit set against the Jacobian's (one product along the edit itself), which says whether an
  edit of this size is still inside the region the eigenvalue describes.
- As a subspace of every position (``candidates.jacobian``): per prompt and operating point, and pooled over the
  prompts, the span of the directions whose eigenvalue is near the unit circle or outside it (the frozen
  ``jacobian_near_unit_circle``), through the tests above on the held-out prompts.

On a GPU the candidate and its controls go through a pass as one batch (``tests.batched``; see
``loopmem.interventions.batched_tests``); the first prompt is also measured one subspace at a time and the largest
difference is recorded.

Outputs: ``fit.json``, ``subspaces.npz``, ``prompts/<id>.json`` and ``local/<id>.json`` (resumable),
``summary.json``, ``local_summary.json``, ``tables.md``, ``manifest.json``.
"""

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.hooks.inkling_capture import GATES
from loopmem.interventions.batched_tests import measure_rows
from loopmem.interventions.counter_swap import reader_space, reader_view
from loopmem.interventions.memory_tests import clear_test, latch_from, output_effect, scratch_verdict, swap_from
from loopmem.interventions.subspace import captured_variance, matched_random_subspaces, orthonormalise, principal_coordinates
from loopmem.probes.pass_counter import split_by_prompt
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, fit_donor, load_model, select_prompts, to_jsonable
from loopmem.runs.toy_summary import fmt, table

# --- what the stored states give: views, means, covariance, variances ---------------------------------------------


def load_views(run_dir: Path, hidden: int) -> dict:
    """Reader's views of what a Phase 3 run stored, the first position of every prompt left out:
    ``{prompt id: {"states": [passes, kept, 2 * hidden], "input": [kept, 2 * hidden]}}``. ``input`` is the prelude
    output laid out like a state (the same block sum in both halves): what the input layers alone put into the
    state's coordinates."""
    out = {}
    for path in sorted((Path(run_dir) / "raw").glob("*.npz")):
        if path.stem == "message_means":
            continue
        with np.load(path) as arrays:
            positions, states, b1 = arrays["sample/positions"], arrays["sample/states"], arrays["sample/b1"]
        keep = positions != 0
        b1 = torch.from_numpy(b1[keep]).float()
        out[path.stem] = {
            "states": reader_view(torch.from_numpy(states[:, keep]).float(), hidden),
            "input": reader_view(torch.cat([b1, b1], dim=-1), hidden),
        }
    return out


def second_moment(x: torch.Tensor) -> torch.Tensor:
    """Covariance of the rows of ``x`` with the divisor n, in float64: ``trace(B C B^T)`` is then the variance of the
    rows inside the subspace ``B``, summed over its directions (what ``variance_inside`` computes from the rows)."""
    centred = x.double() - x.double().mean(0)
    return centred.T @ centred / len(centred)


def population(views: dict, ids: list[str]) -> dict:
    """From the fit prompts: the mean view of each pass (the donor of mean ablation), the covariance of the views
    of all passes pooled (what the matched controls are matched on), the views themselves, and the covariance of
    the prelude output and of each pass's views, from which conditions 1 and 2 are read for any subspace."""
    states = torch.cat([views[i]["states"] for i in ids], dim=1)  # [passes, positions, 2 * hidden]
    pooled = states.flatten(0, 1).double()
    centred = pooled - pooled.mean(0)
    inputs = torch.cat([views[i]["input"] for i in ids])
    return {
        "means": states.mean(1),
        "covariance": centred.T @ centred / (len(centred) - 1),
        "states": states,
        "input": inputs,
        "input_covariance": second_moment(inputs),
        "state_covariances": [second_moment(s) for s in states],
    }


def variance_inside(x: torch.Tensor, basis: torch.Tensor) -> float:
    """Variance of the rows of ``x`` inside the subspace, summed over its directions."""
    centred = x.double() - x.double().mean(0)
    return float((centred @ basis.double().T).pow(2).sum(-1).mean())


def describe(basis: torch.Tensor, pop: dict) -> dict:
    """Conditions 1 and 2 for one subspace, and its share of the variance of the states."""
    cov = pop["covariance"]
    return {
        "dim": int(basis.shape[0]),
        "variance_share": float(captured_variance(cov, basis.double()) / torch.trace(cov)),
        "input_variance": float(captured_variance(pop["input_covariance"], basis.double())),
        "state_variance": [float(captured_variance(c, basis.double())) for c in pop["state_covariances"]],
    }


# --- candidates ---------------------------------------------------------------------------------------------------


def reader_directions(model) -> torch.Tensor:
    """What the cross-pass readers weigh the two blocks by. A reader with query ``q`` puts on block 3 the weight
    ``sigmoid(q . (n(b3) - n(b2)) / sqrt(hidden))``, so in the reader's view of the state it reads the single
    direction ``[-q; q]``. One per reader and core layer, orthonormalised."""
    q = model.model.message_input.query.detach().float().flatten(0, 1)  # [core layers * 4, hidden]
    return orthonormalise(torch.cat([-q, q], dim=-1))


def gate_directions(model, k: int) -> tuple[torch.Tensor, list[float]]:
    """Leading directions of what the message gates read of the message, and all singular values.

    A gate reads ``[n(x); n(m)]`` through a low-rank map; the message half of its rows are directions of the
    message. They are stacked over all gates of the core and their ``k`` leading right singular vectors ``w`` taken.
    The message is a mixture of the two block views with weights that add up to one, so in the reader's view of the
    state the direction is ``[w; w] / sqrt(2)``.
    """
    config = model.model.config
    hidden = config.hidden_size
    core = model.model.layers[config.loop_layer_index_start : config.loop_layer_index_end]
    rows = torch.cat([getattr(layer, name).down_proj.weight.detach().float()[:, hidden:] for layer in core for name in GATES])
    _, singular, vh = torch.linalg.svd(rows, full_matrices=False)
    w = vh[:k]
    return torch.cat([w, w], dim=-1) / 2**0.5, singular.tolist()


def build_candidates(c: dict, model, pop: dict, hidden: int) -> tuple[dict, dict]:
    """``{name: orthonormal basis [k, 2 * hidden]}`` and notes on how each was made. ``c`` is the config section."""
    out, notes = {}, {}
    if c.get("counter_run"):
        with np.load(Path(c["counter_run"]) / "subspaces.npz") as arrays:
            for name in arrays.files:
                if not name.startswith("control/"):
                    out[f"counter_{name}"] = torch.from_numpy(arrays[name]).float()
    for coordinate in c.get("coordinates", []):
        basis = torch.zeros(2, 2 * hidden)
        basis[0, coordinate] = basis[1, hidden + coordinate] = 1.0
        out[f"coordinate_{coordinate}"] = basis
    if c.get("readers"):
        out["reader_weights"] = reader_directions(model)
    if c.get("gates"):
        out["gate_inputs"], singular = gate_directions(model, c["gates"])
        notes["gate_inputs"] = {"singular_values_of_the_stacked_rows": singular[: 4 * c["gates"]], "rows": len(singular)}
    for name, path in (c.get("files") or {}).items():
        out[name] = torch.from_numpy(np.load(path)).float()
    if c.get("principal"):
        out["principal_directions"] = torch.linalg.eigh(pop["covariance"])[1][:, -c["principal"] :].T.float()
        notes["principal_directions"] = "reference: the output layers read these"
    if c.get("input_principal"):
        centred = pop["input"].double() - pop["input"].double().mean(0)
        out["input_principal_directions"] = torch.linalg.svd(centred, full_matrices=False)[2][: c["input_principal"]].float()
        notes["input_principal_directions"] = "reference: fails condition 1 by construction"
    return {name: orthonormalise(basis.float().cpu()) for name, basis in out.items()}, notes  # on the CPU, like the stored states


def fit(views: dict, fit_ids: list[str], candidates: dict, n_controls: int, seed: int, pop: dict | None = None, first_index: int = 0) -> dict:
    """Controls for every candidate and conditions 1 and 2 for all of them. ``pop`` is ``population(views,
    fit_ids)`` if the caller has it; ``first_index`` shifts the seeds of the controls, for a second set of
    candidates fitted on the same population."""
    pop = population(views, fit_ids) if pop is None else pop
    if "decomposition" not in pop:
        pop["decomposition"] = principal_coordinates(pop["covariance"])
    subspaces = {}
    for index, (name, basis) in enumerate(candidates.items(), start=first_index):
        g = torch.Generator().manual_seed(1000 * (seed + 1) + index)
        controls = [b.float() for b in matched_random_subspaces(pop["covariance"], basis, n_controls, g, decomposition=pop["decomposition"])]
        subspaces[name] = {
            "candidate": basis,
            "controls": controls,
            "report": {
                **describe(basis, pop),
                "controls": [describe(b, pop) for b in controls],
                "mean_overlap_of_controls_with_candidate": float(np.mean([float((b @ basis.T).pow(2).sum()) / len(basis) for b in controls])) if controls else None,
                "chance_overlap": basis.shape[0] / basis.shape[1],
            },
        }  # fmt: skip
    return {"means": pop["means"], "subspaces": subspaces, "positions": int(pop["states"].shape[1])}


# --- directions kept by a Jacobian run --------------------------------------------------------------------------------


def view_directions(state_at: torch.Tensor, directions: torch.Tensor, hidden: int) -> torch.Tensor:
    """What a change of the raw state at one position along each direction changes in the reader's view there: the
    derivative of the normalisation at ``state_at`` applied to each row of ``directions``. Not normalised. The part
    of a direction along a block sum itself comes out as nothing: the reader does not see a block's length."""
    return torch.stack([torch.func.jvp(lambda x: reader_view(x, hidden), (state_at,), (d.to(state_at),))[1] for d in directions])


def jacobian_sets(record: dict, raw: dict, clean: torch.Tensor, hidden: int, first_pass: int = 1) -> list[dict]:
    """The directions one prompt's ``inkling_jacobian`` record kept, one set per eigenvalue (one direction for a real
    eigenvalue, two for a complex pair), each carried into the reader's view at the state it was found at.

    ``raw`` holds the directions as the run stored them (``"S1/position3": [n, 2 * hidden]``, in the order of the
    record's mode-wise check); ``clean`` is the unedited run of the prompt. ``basis`` is the orthonormal basis of
    the set in the reader's view; a direction the reader does not see at all is dropped from it.
    """
    out = []
    for point, by_position in record.get("mode_checks", {}).items():
        k = int(point.removeprefix("S"))
        for position, rows in by_position.items():
            directions = torch.from_numpy(np.asarray(raw[f"{point}/position{position}"])).float()
            groups: dict = {}
            for index, row in enumerate(rows):
                groups.setdefault(tuple(row["eigenvalue"]), []).append(index)
            state_at = clean[k - first_pass][0, int(position)]
            for number, (eigenvalue, indices) in enumerate(groups.items()):
                seen = view_directions(state_at, directions[indices], hidden).float().cpu()
                out.append(
                    {
                        "name": f"{record['id']}/{point}/position{position}/{number}",
                        "prompt": record["id"],
                        "point": point,
                        "k": k,
                        "position": int(position),
                        "eigenvalue": list(eigenvalue),
                        "modulus": float(np.hypot(*eigenvalue)),
                        "real": abs(eigenvalue[1]) < 1e-9,
                        "basis": orthonormalise(seen),
                    }
                )
    return out


def collect_sets(folders: list, model, tokenizer, passes: int) -> tuple[list[dict], dict]:
    """The direction sets of finished Jacobian runs, and the prompts they belong to (``{id: prompt}``, in the order
    of the runs). When two runs examined the same position of a prompt at the same operating point, the sets of
    the first run are the ones taken."""
    sets, prompts, covered = [], {}, set()
    hidden = model.config.hidden_size
    for folder in map(Path, folders):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        selected = {p["id"]: p for p in select_prompts(yaml.safe_load(Path(manifest["config"]).read_text(encoding="utf-8")), tokenizer)}
        for path in sorted((folder / "prompts").glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            stored = folder / "raw" / f"{record['id']}.npz"
            if not stored.exists():
                continue
            prompt = prompts.setdefault(record["id"], selected[record["id"]])
            _, clean, _ = clean_run(model, prompt, passes)
            with np.load(stored) as arrays:
                found = jacobian_sets(record, {name: arrays[name] for name in arrays.files}, clean, hidden)
            found = [item for item in found if (item["prompt"], item["point"], item["position"]) not in covered]
            covered |= {(item["prompt"], item["point"], item["position"]) for item in found}
            for item in found:
                item["run"] = manifest["run_id"]
            sets += found
    return sets, prompts


def spans(sets: list[dict], least: float, per_prompt: list[str] | None = None) -> dict:
    """Subspaces of every position from the direction sets whose eigenvalue has modulus ``least`` or more: one per
    operating point over all the prompts, and one per prompt and operating point (for the prompts in
    ``per_prompt`` only, if it is given)."""
    groups: dict = {}
    for item in sets:
        if item["modulus"] >= least and len(item["basis"]):
            names = [f"jacobian_all_{item['point']}"]
            if per_prompt is None or item["prompt"] in per_prompt:
                names.append(f"jacobian_{item['prompt']}_{item['point']}")
            for name in names:
                groups.setdefault(name, []).append(item["basis"])
    return {name: orthonormalise(torch.cat(bases)) for name, bases in sorted(groups.items())}


def overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Share of the subspace ``a`` that lies inside ``b`` (1: contained; by chance: dimension of ``b`` over that of
    the space)."""
    return float((a.double() @ b.double().T).pow(2).sum() / len(a))


# --- tests that need the model --------------------------------------------------------------------------------------


def swap_output(clean_logits: torch.Tensor, edited_logits: torch.Tensor, donor_logits: torch.Tensor, scored: torch.Tensor) -> dict:
    """How far a swap moved the output from the receiver's own towards the donor's, over the scored positions:
    ``moved_towards_donor`` is 0 when the edited output is no nearer the donor's than the unedited one and 1 when it
    is the donor's (``1 - KL(donor || edited) / KL(donor || unedited)``)."""
    donor, clean, edited = (torch.log_softmax(x.double(), dim=-1) for x in (donor_logits, clean_logits, edited_logits))
    to_clean = float((donor.exp() * (donor - clean)).sum(-1)[scored].mean())
    to_edited = float((donor.exp() * (donor - edited)).sum(-1)[scored].mean())
    return {
        "kl_from_clean": output_effect(clean_logits, edited_logits, scored)["kl"],
        "kl_donor_to_clean": to_clean,
        "kl_donor_to_edited": to_edited,
        "moved_towards_donor": 1 - to_edited / to_clean if to_clean > 0 else None,
    }


@torch.no_grad()
def clean_run(model, prompt: dict, passes: int) -> tuple:
    """``(loop, states, logits)`` of the unedited model on one prompt."""
    loop = inkling_loop.bind(model, torch.tensor(prompt["input_ids"], device=device_of(model))[None])
    states = loop.run(passes)
    return loop, states, loop.readout(states[-1])


@torch.no_grad()
def test_prompt(
    model, prompt: dict, donor: tuple | None, fitted: dict, cfg: dict, passes: int, positions: list[int] | None = None, kept: dict | None = None, check: bool = False
) -> tuple[dict, tuple]:
    """Every test on one prompt, for every candidate and its controls. ``donor`` is ``(id, states, logits)`` of
    another prompt's unedited run for the swap test, or None. ``cfg`` is the config section ``tests``. Returns the
    record and this prompt's own ``(id, states, logits)``, which can serve as the donor of another.

    ``positions`` are the positions edited (default: all after the first); the output is scored from the first of
    them on, since the model is causal. With ``batched`` in ``cfg`` a candidate and its controls go through each
    pass as one batch. ``kept``, if given, is filled with what ``measure_rows`` keeps for each candidate (batched
    only). With ``match_edit_size`` in ``cfg`` (batched only) the controls' clearing edits are rescaled to the size
    of the candidate's. With ``check`` the first candidate is also measured the other way, one subspace at a time, and the
    largest difference of an output effect is recorded.
    """
    t0 = time.time()
    loop, clean, clean_logits = clean_run(model, prompt, passes)
    device, t = clean.device, clean.shape[2]
    positions = list(range(1, t)) if positions is None else positions
    scored = torch.zeros(1, t, dtype=torch.bool, device=device)
    scored[:, min(positions) :] = True
    space, means = reader_space(loop.hidden), fitted["means"].to(device)
    donor_states = donor_logits = None
    if donor is not None and cfg.get("swap", True):
        donor_states = fit_donor(donor[1], t)
        donor_logits = donor[2][:, torch.arange(t, device=device) % donor[2].shape[1]]
    wide: dict = {}  # the prompt bound as a batch of R rows, by R

    def measure_together(candidate: torch.Tensor, controls: list) -> tuple[list[dict], dict]:
        bases = torch.stack([candidate, *controls]).to(device)
        if len(bases) not in wide:
            wide[len(bases)] = inkling_loop.bind(model, torch.tensor(prompt["input_ids"], device=device)[None].expand(len(bases), -1))
        return measure_rows(
            wide[len(bases)], bases, means, clean, clean_logits, cfg["ks"], passes, positions, scored[0], donor_states, donor_logits, bool(cfg.get("match_edit_size"))
        )

    def measure(basis: torch.Tensor) -> dict:
        basis = basis.to(device)
        out: dict = {"effect_between": {}, "top1_changed_between": {}, "persistence": {}, "persistence_anywhere": {}, "latch": {}, "swap": {}}
        for k in cfg["ks"]:
            at_k, mean = clean[k - 1], means[k - 1]
            cleared = clear_test(loop, basis, mean, k, passes, positions, scored, space, clean, clean_logits)
            out["effect_between"][k], out["top1_changed_between"][k] = cleared["output"]["kl"], cleared["output"]["top1_changed"]
            later = range(k + 1, passes + 1)  # the passes whose states are compared
            out["persistence"][k] = {f"pass{j}": float(v) for j, v in zip(later, cleared["persistence"])}
            out["persistence_anywhere"][k] = {f"pass{j}": float(v) for j, v in zip(later, cleared["persistence_anywhere"])}
            # the state the next pass wrote, with the content intact (the unedited run) and cleared (the edited run)
            out["latch"][k] = latch_from(at_k, space.edit(basis, mean, positions)(at_k), clean[k], cleared["states"][k], basis, positions, space)
            if donor_states is not None:
                swapped = swap_from(loop, basis, donor_states, k, passes, positions, space, clean)
                out["swap"][k] = {
                    "donor_likeness": {f"pass{j}": float(v) for j, v in zip(later, swapped["donor_likeness"])},
                    **swap_output(clean_logits, swapped["logits"], donor_logits, scored),
                }
        last = output_effect(clean_logits, loop.readout(space.edit(basis, means[passes - 1], positions)(clean[-1])), scored)
        out["effect_last"], out["top1_changed_last"] = last["kl"], last["top1_changed"]
        return out

    subspaces, checked = {}, None
    for name, s in fitted["subspaces"].items():
        if cfg.get("batched"):
            rows, first = measure_together(s["candidate"], s["controls"])
            subspaces[name] = {"candidate": rows[0], "controls": rows[1:]}
            if kept is not None:
                kept[name] = first
            if check and checked is None:
                single = flat(measure(s["candidate"]))
                together = flat(rows[0])
                effects = [key for key in single if key.startswith(("effect_", "persistence/"))]
                checked = {"subspace": name, "largest_difference": max(abs(single[key] - together[key]) for key in effects), "largest_value": max(abs(single[key]) for key in effects)}
        else:
            subspaces[name] = {"candidate": measure(s["candidate"]), "controls": [measure(b) for b in s["controls"]]}
    record = {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": t,
        "passes": passes,
        "positions_edited": "all after the first" if positions == list(range(1, t)) else positions,
        "donor": donor[0] if donor_states is not None else None,
        "subspaces": subspaces,
        **({"batched_against_one_at_a_time": checked} if checked else {}),
        "seconds": round(time.time() - t0, 1),
    }
    return record, (prompt["id"], clean, clean_logits)


# --- summary --------------------------------------------------------------------------------------------------------


def flat(measure: dict, prefix: str = "") -> dict:
    """A nested measurement as ``{"a/b/c": number}``; entries that are not numbers are left out."""
    out = {}
    for key, value in measure.items():
        if isinstance(value, dict):
            out.update(flat(value, f"{prefix}{key}/"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
            out[f"{prefix}{key}"] = float(value)
    return out


def mean_over_prompts(measures: list[dict]) -> dict:
    rows = [flat(m) for m in measures]
    return {key: float(np.mean([r[key] for r in rows if key in r])) for key in dict.fromkeys(k for r in rows for k in r)}


def summarise(records: list[dict], reports: dict, much_less: float) -> dict:
    """For every candidate: each measurement as a mean over prompts, next to the range over its controls (each
    control first averaged over the same prompts), and the verdict of the scratch-subspace test."""
    out: dict = {"prompts": len(records), "much_less": much_less, "subspaces": {}}
    if not records:
        return out
    for name, report in reports.items():
        candidate = mean_over_prompts([r["subspaces"][name]["candidate"] for r in records])
        n_controls = len(records[0]["subspaces"][name]["controls"])
        controls = [mean_over_prompts([r["subspaces"][name]["controls"][i] for r in records]) for i in range(n_controls)]
        rows = {}
        for key, value in candidate.items():
            others = [c[key] for c in controls if key in c]
            rows[key] = {
                "candidate": value,
                "controls_min": min(others) if others else None,
                "controls_median": float(np.median(others)) if others else None,
                "controls_max": max(others) if others else None,
                "candidate_above_every_control": value > max(others) if others else None,
                "candidate_below_every_control": value < min(others) if others else None,
            }

        def for_verdict(means: dict, described: dict) -> dict:
            between = [v for key, v in means.items() if key.startswith("effect_between/")]
            return {
                "input_variance": described["input_variance"],
                "state_variance_first_passes": described["state_variance"][:2],
                "effect_between_max": max(between),
                "effect_last": means["effect_last"],
            }

        measured = for_verdict(candidate, report)
        out["subspaces"][name] = {
            "dim": report["dim"],
            "variance_share": report["variance_share"],
            "conditions": measured,
            "last_over_between": measured["effect_last"] / measured["effect_between_max"] if measured["effect_between_max"] > 0 else None,
            "verdict": scratch_verdict(measured, [for_verdict(c, d) for c, d in zip(controls, report["controls"])], much_less) if controls else None,
            "measurements": rows,
        }
    return out


def tables(summary: dict, reports: dict) -> str:
    """The summary as two tables: the four conditions with the verdict, and clear, latch and swap."""
    yes = lambda flag: "–" if flag is None else "yes" if flag else "no"  # noqa: E731
    spread = lambda row: "–" if row is None or row["controls_min"] is None else f"{fmt(row['controls_min'], 4)} to {fmt(row['controls_max'], 4)}"  # noqa: E731
    value = lambda row: "–" if row is None else fmt(row["candidate"], 4)  # noqa: E731
    conditions, memory = [], []
    for name, s in summary["subspaces"].items():
        c, m, v = s["conditions"], s["measurements"], s["verdict"] or {}
        control_inputs = [d["input_variance"] for d in reports[name]["controls"]]
        between = max((key for key in m if key.startswith("effect_between/")), key=lambda key: m[key]["candidate"])
        conditions.append(
            [
                name, s["dim"], fmt(100 * s["variance_share"], 2), fmt(c["input_variance"], 4), fmt(min(control_inputs), 4) if control_inputs else "–",
                " ".join(fmt(x, 4) for x in c["state_variance_first_passes"]), f"{fmt(c['effect_between_max'], 4)} (state of pass {between.split('/')[1]})",
                spread(m[between]), fmt(c["effect_last"], 4), spread(m["effect_last"]), fmt(s["last_over_between"], 3),
                *(yes(v.get(key)) for key in ("1_low_variance_in_input", "2_variance_appears_in_loop", "3_read_by_next_pass", "4_output_reads_much_less", "qualifies")),
            ]
        )  # fmt: skip
        for key in sorted(k for k in m if k.startswith("persistence/")):
            _, k, later = key.split("/")
            swap = m.get(f"swap/{k}/donor_likeness/{later}")
            memory.append(
                [
                    name, k, later.removeprefix("pass"), value(m[key]), spread(m[key]), value(m.get(f"persistence_anywhere/{k}/{later}")),
                    value(m.get(f"latch/{k}/update_ratio")), spread(m.get(f"latch/{k}/update_ratio")), value(m.get(f"latch/{k}/restoring_cosine")),
                    value(swap), spread(swap), value(m.get(f"swap/{k}/moved_towards_donor")), spread(m.get(f"swap/{k}/moved_towards_donor")),
                ]
            )  # fmt: skip
    text = (
        f"# Subspace tests\n\nGenerated by `loopmem.runs.inkling_subspaces`. {summary['prompts']} prompts. Output effects are KL from the "
        "unedited model, mean over positions after the first and over prompts. Ranges are over the matched random subspaces.\n\n"
        "## The four conditions\n\n"
        f"Condition 4 asks for an effect after the last pass below {summary['much_less']} times the effect between passes (frozen) and "
        "below that of every control.\n\n"
    )
    text += table(
        ["subspace", "dimensions", "% of state variance", "1: variance in the prelude output", "lowest control", "2: variance after passes 1 and 2",
         "3: effect when the next pass reads it replaced", "controls", "4: effect when the output layers read it replaced", "controls",
         "last over between", "1", "2", "3", "4", "qualifies"],
        conditions,
    )  # fmt: skip
    text += (
        "\n## Clear, latch and swap\n\nPersistence: how much of what was removed is still missing in a later state (1: the hole is "
        "still there, the content was held; 0: rewritten). Latch: size of the next pass's update inside the subspace with the content "
        "cleared over intact, and its cosine with what was removed. Swap: where the content sits between the receiver's own (0) and "
        "the donor's (1) in a later state, and how far the output moved towards the donor's.\n\n"
    )
    text += table(
        ["subspace", "edited: state of pass", "measured in the state of pass", "persistence", "controls", "persistence over the whole state",
         "latch: update ratio", "controls", "restoring cosine", "swap: donor-likeness", "controls", "output moved towards donor", "controls"],
        memory,
    )  # fmt: skip
    return text


# --- the directions where they were found ---------------------------------------------------------------------------

SET_FIELDS = ("name", "run", "prompt", "point", "k", "position", "eigenvalue", "modulus", "real")


def linear_answer(model, loop, clean: torch.Tensor, k: int, position: int, edit: torch.Tensor, next_difference: torch.Tensor) -> dict:
    """What the next pass made of an edit at one position, against what the Jacobian of the one-position map says
    for that same edit (one product). ``edit`` and ``next_difference`` are raw state changes at the position: of
    the state pass k+1 reads, and of the state it then wrote. An edit inside the region the spectrum describes is
    answered as predicted; ``edit_over_state`` is its size as a share of the state's length there, the measure the
    mode-wise check of the Jacobian run uses."""
    state = clean[k - loop.first_pass]
    x = state[0, position]
    with torch.enable_grad(), inkling_loop.reference_experts(model):
        predicted = torch.func.jvp(loop.position_map(state, position), (x,), (edit.to(x),))[1].detach()
    found, size = next_difference.to(predicted), float(torch.linalg.vector_norm(edit))
    return {
        "edit_over_state": size / float(torch.linalg.vector_norm(x)),
        "gain_predicted": float(torch.linalg.vector_norm(predicted)) / size,
        "gain_found": float(torch.linalg.vector_norm(found)) / size,
        "cosine": float(torch.nn.functional.cosine_similarity(found, predicted, dim=0)),
        "relative_error": float(torch.linalg.vector_norm(found - predicted) / torch.linalg.vector_norm(predicted)),
    }


def local_tests(model, sets: list[dict], prompts: dict, pop: dict, cfg: dict, n_controls: int, passes: int, out_dir: Path, references: dict) -> list[dict]:
    """Each direction set at its own prompt and position: the tests of ``test_prompt`` with the edit at that one
    position, next to matched random subspaces edited there too, and the pass's answer to the edit against the
    Jacobian's. One json per prompt under ``local/``; a prompt whose json exists is not run again. ``references``
    are subspaces each set's overlap is recorded with. Sets at the first position are not tested, as everywhere:
    its state depends on the first token alone. With ``matched_too`` in ``cfg`` every set is measured a second
    time against the same control subspaces with their edits rescaled to the size of the set's own edit."""
    (out_dir / "local").mkdir(parents=True, exist_ok=True)
    ids = list(prompts)
    swapping = cfg.get("swap", True) and len(ids) > 1
    records, donor = [], None
    for index, prompt_id in enumerate(ids):
        target = out_dir / "local" / f"{prompt_id}.json"
        if target.exists():
            records.append(json.loads(target.read_text(encoding="utf-8")))
            continue
        t0 = time.time()
        prompt, donor_id = prompts[prompt_id], ids[index - 1]
        if swapping and (donor is None or donor[0] != donor_id):
            _, states, logits = clean_run(model, prompts[donor_id], passes)
            donor = (donor_id, states, logits)
        loop, clean, _ = clean_run(model, prompt, passes)
        by_position: dict = {}
        for item in sets:
            if item["prompt"] == prompt_id:
                by_position.setdefault(item["position"], []).append(item)
        rows, checked, own = [], None, None
        for position, items in sorted(by_position.items()):
            usable = [item for item in items if position >= 1 and len(item["basis"])]
            for item in items:
                if item not in usable:
                    reason = "at the first position" if position < 1 else "the reader sees nothing of it"
                    rows.append({**{key: item[key] for key in SET_FIELDS}, "skipped": reason})
            if not usable:
                continue
            fitted = fit({}, [], {item["name"]: item["basis"] for item in usable}, n_controls, cfg["seed"], pop=pop, first_index=10_000 + 1000 * index + 20 * position)
            kept: dict = {}
            record, own = test_prompt(model, prompt, donor if swapping else None, fitted, cfg, passes, positions=[position], kept=kept, check=checked is None)
            checked = checked or record.get("batched_against_one_at_a_time")
            matched = None
            if cfg.get("matched_too"):  # the same again with every control's edit as large as the candidate's
                matched, _ = test_prompt(model, prompt, None, fitted, {**cfg, "match_edit_size": True, "swap": False}, passes, positions=[position])
            for item in usable:
                first = kept.get(item["name"], {}).get(item["k"])
                rows.append(
                    {
                        **{key: item[key] for key in SET_FIELDS},
                        "dim": len(item["basis"]),
                        "report": fitted["subspaces"][item["name"]]["report"],
                        "overlaps": {name: overlap(item["basis"], basis) for name, basis in references.items()},
                        "linear": linear_answer(model, loop, clean, item["k"], position, first["edit"][0], first["next_difference"][0]) if first else None,
                        **record["subspaces"][item["name"]],
                        **({"controls_of_matched_size": matched["subspaces"][item["name"]]["controls"]} if matched else {}),
                    }
                )
        out = {
            "id": prompt_id,
            "category": prompt["category"],
            "n_tokens": len(prompt["input_ids"]),
            "donor": donor_id if swapping else None,
            "sets": rows,
            **({"batched_against_one_at_a_time": checked} if checked else {}),
            "seconds": round(time.time() - t0, 1),
        }
        target.write_text(json.dumps(to_jsonable(out)), encoding="utf-8", newline="\n")
        records.append(json.loads(target.read_text(encoding="utf-8")))
        if own is not None:
            donor = own
        log(f"local [{index + 1}/{len(ids)}] {prompt_id}: {len(rows)} direction sets, {out['seconds']:.0f}s")
    return records


LOCAL_MEASURES = {
    "edit_share": "removed_share/{k}",
    "effect_next": "effect_between/{k}",
    "effect_last": "effect_last",
    "persistence_next": "persistence/{k}/pass{next}",
    "persistence_after": "persistence/{k}/pass{after}",
    "update_ratio": "latch/{k}/update_ratio",
    "restoring_cosine": "latch/{k}/restoring_cosine",
    "donor_likeness_next": "swap/{k}/donor_likeness/pass{next}",
    "moved_towards_donor": "swap/{k}/moved_towards_donor",
}


MATCHED_MEASURES = ("edit_share", "effect_next", "effect_last", "persistence_next", "persistence_after")


def local_summary(records: list[dict], much_less: float, least: float) -> dict:
    """Every direction set next to its controls, at the operating point it was found at (the state of pass k, as
    pass k+1 reads it), and counts by group: eigenvalue of modulus ``least`` or more against the rest, by operating
    point."""
    rows = []
    for record in records:
        for s in record["sets"]:
            if "skipped" in s:
                rows.append({key: s[key] for key in (*SET_FIELDS, "skipped")})
                continue
            candidate, controls = flat(s["candidate"]), [flat(c) for c in s["controls"]]
            resized = [flat(c) for c in s.get("controls_of_matched_size", [])]
            k = s["k"]

            def against(pattern: str, controls: list[dict] = controls) -> dict | None:
                key = pattern.format(k=k, next=k + 1, after=k + 2)
                if key not in candidate:
                    return None
                others = [c[key] for c in controls if key in c]
                return {
                    "candidate": candidate[key],
                    "controls_min": min(others) if others else None,
                    "controls_median": float(np.median(others)) if others else None,
                    "controls_max": max(others) if others else None,
                    "controls_below": sum(o < candidate[key] for o in others),
                    "controls": len(others),
                }

            def for_verdict(means: dict, described: dict) -> dict:
                return {
                    "input_variance": described["input_variance"],
                    "state_variance_first_passes": described["state_variance"][:2],
                    "effect_between_max": max(v for key, v in means.items() if key.startswith("effect_between/")),
                    "effect_last": means["effect_last"],
                }

            rows.append(
                {
                    **{key: s[key] for key in SET_FIELDS},
                    "n_tokens": record["n_tokens"],
                    "dim": s["dim"],
                    "variance_share": s["report"]["variance_share"],
                    "overlaps": s["overlaps"],
                    "linear": s["linear"],
                    **{name: against(pattern) for name, pattern in LOCAL_MEASURES.items()},
                    **({f"{name}_matched": against(LOCAL_MEASURES[name], resized) for name in MATCHED_MEASURES} if resized else {}),
                    "verdict": scratch_verdict(for_verdict(candidate, s["report"]), [for_verdict(c, d) for c, d in zip(controls, s["report"]["controls"])], much_less) if controls else None,
                }
            )  # fmt: skip
    tested = [r for r in rows if "skipped" not in r]
    groups = {}
    for point in sorted({r["point"] for r in tested}):
        for label, chosen in ((f"modulus {least:g} or more", lambda r: r["modulus"] >= least), (f"modulus below {least:g}", lambda r: r["modulus"] < least)):
            members = [r for r in tested if r["point"] == point and chosen(r)]
            entry: dict = {"sets": len(members), "prompts": len({r["prompt"] for r in members}), "qualify": sum(bool(r["verdict"] and r["verdict"]["qualifies"]) for r in members)}
            for name in ("effect_next", "effect_last", "persistence_next", "persistence_after", "donor_likeness_next", *(f"{m}_matched" for m in MATCHED_MEASURES)):
                have = [r[name] for r in members if r.get(name) is not None and r[name]["controls"]]
                entry[name] = {
                    "sets": len(have),
                    "above_every_control": sum(m["controls_below"] == m["controls"] for m in have),
                    "above_the_median_control": sum(m["candidate"] > m["controls_median"] for m in have),
                    "median_candidate": float(np.median([m["candidate"] for m in have])) if have else None,
                    "median_of_control_medians": float(np.median([m["controls_median"] for m in have])) if have else None,
                }
            groups[f"{point}, {label}"] = entry
    return {"least": least, "much_less": much_less, "sets": rows, "groups": groups}


def local_tables(summary: dict) -> str:
    """The local tests as tables: every direction set next to its controls, then the counts by group."""
    one = lambda m, digits=4: "–" if m is None else f"{fmt(m['candidate'], digits)} ({fmt(m['controls_min'], digits)} to {fmt(m['controls_max'], digits)}; {m['controls_below']} of {m['controls']} below)"  # noqa: E731
    sets, skipped, resized = [], [], []
    for r in summary["sets"]:
        if "skipped" in r:
            skipped.append([r["prompt"], r["point"], r["position"], fmt(r["modulus"], 3), r["skipped"]])
            continue
        linear, verdict = r["linear"] or {}, r["verdict"] or {}
        share = r["edit_share"]
        label = [r["prompt"], f"{r['point']}, read by pass {r['k'] + 1}", r["position"], f"{fmt(r['modulus'], 3)} ({'real' if r['real'] else 'pair'})"]
        sets.append(
            [
                *label, r["dim"], fmt(100 * linear["edit_over_state"], 2) if linear else "–",
                f"{fmt(linear['gain_predicted'], 2)}, {fmt(linear['gain_found'], 2)}, {fmt(linear['relative_error'], 2)}" if linear else "–",
                f"{fmt(100 * share['candidate'], 2)} ({fmt(100 * share['controls_min'], 2)} to {fmt(100 * share['controls_max'], 2)})" if share else "–",
                one(r["effect_next"]), one(r["persistence_next"], 3), one(r["persistence_after"], 3), one(r["effect_last"]), one(r["donor_likeness_next"], 3),
                "–" if not verdict else "yes" if verdict["qualifies"] else "no",
            ]
        )  # fmt: skip
        if r.get("effect_next_matched"):
            resized.append([*label, one(r["effect_next_matched"]), one(r["persistence_next_matched"], 3), one(r.get("persistence_after_matched"), 3), one(r["effect_last_matched"])])
    text = (
        "\n## Jacobian directions where they were found\n\nEach row is the direction of one eigenvalue (two directions for a complex pair), carried "
        "into the reader's view at its own state and edited at its own position only. In brackets: the range over the matched random "
        "subspaces edited at the same position, and how many of them the direction exceeds. Output effects are KL from the unedited model, "
        "mean over the positions from the edited one on. The Jacobian's answer is for the edit actually made (one product along it); a "
        "relative error near 0 means an edit of this size is inside the region the eigenvalue describes.\n\n"
    )
    text += table(
        ["prompt", "operating point", "position", "eigenvalue modulus", "dimensions", "edit, % of the state's length", "gain: Jacobian's, found, relative error",
         "what was removed, % of the view there",
         "effect when the next pass reads it replaced", "persistence in the next state", "persistence in the state after", "effect when the output layers read it replaced",
         "swap: donor-likeness in the next state", "qualifies"],
        sets,
    )  # fmt: skip
    measures = [("effect_next", "effect when the next pass reads it replaced"), ("persistence_next", "persistence in the next state"),
                ("persistence_after", "persistence in the state after"), ("effect_last", "effect when the output layers read it replaced"),
                ("donor_likeness_next", "swap: donor-likeness in the next state")]  # fmt: skip
    if resized:
        text += (
            "\nThe same directions against the same control subspaces with each control's edit rescaled to the size of the direction's own "
            "(the view is moved as far, inside the control subspace):\n\n"
        )
        text += table(
            ["prompt", "operating point", "position", "eigenvalue modulus", "effect when the next pass reads it replaced", "persistence in the next state",
             "persistence in the state after", "effect when the output layers read it replaced"],
            resized,
        )  # fmt: skip
        measures += [(f"{name}_matched", f"{title}, controls of matched size") for name, title in measures[:4]]
    text += "\nBy group. Counts are of direction sets; medians are over sets, of the direction and of the median of its controls.\n\n"
    rows = []
    for label, g in summary["groups"].items():
        for name, title in measures:
            m = g[name]
            rows.append([label, g["sets"], g["prompts"], title, m["sets"], m["above_every_control"], m["above_the_median_control"], fmt(m["median_candidate"], 4), fmt(m["median_of_control_medians"], 4), g["qualify"]])
    text += table(
        ["group", "sets", "prompts", "measure", "sets measured", "above every control", "above the median control", "median, direction", "median, controls", "sets that qualify"],
        rows,
    )  # fmt: skip
    if skipped:
        text += "\nNot tested:\n\n" + table(["prompt", "operating point", "position", "eigenvalue modulus", "why"], skipped)
    return text


# --- run ------------------------------------------------------------------------------------------------------------


def choose_held_out(test_ids: list[str], by_id: dict, n: int | None, max_tokens: int | None, seed: int) -> list[str]:
    """The held-out prompts that are tested: those within the token limit, in rounds of one per category (a seeded
    order within each category), the first ``n`` of them. Without ``n`` and ``max_tokens``: all, in the order given."""
    import random

    if n is None and max_tokens is None:
        return list(test_ids)
    by_category: dict = {}
    for prompt_id in test_ids:
        if max_tokens is None or len(by_id[prompt_id]["input_ids"]) <= max_tokens:
            by_category.setdefault(by_id[prompt_id]["category"], []).append(prompt_id)
    rng = random.Random(seed)
    for members in by_category.values():
        rng.shuffle(members)
    rounds = max((len(members) for members in by_category.values()), default=0)
    ordered = [members[i] for i in range(rounds) for members in by_category.values() if i < len(members)]
    return ordered if n is None else ordered[:n]


def finish(out_dir: Path, frozen: dict) -> None:
    """Summaries and tables from whatever records the folder holds (also after a run that was cut short)."""
    reports = json.loads((out_dir / "fit.json").read_text(encoding="utf-8"))["subspaces"]
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((out_dir / "prompts").glob("*.json"))]
    summary = summarise(records, reports, frozen["scratch_much_less_ratio"])
    (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8", newline="\n")
    text = tables(summary, reports) if records else "# Subspace tests\n\nNo held-out prompt was tested.\n"
    local = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((out_dir / "local").glob("*.json"))] if (out_dir / "local").exists() else []
    if local:
        found = local_summary(local, frozen["scratch_much_less_ratio"], 1 - frozen["jacobian_near_unit_circle"])
        (out_dir / "local_summary.json").write_text(json.dumps(to_jsonable(found), indent=1), encoding="utf-8", newline="\n")
        text += local_tables(found)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")) if (out_dir / "manifest.json").exists() else {}
    if manifest.get("control_edits", "").startswith("rescaled"):
        text = text.replace(
            "\n",
            "\n\n**Controls of matched size.** In this run every control's edit is rescaled to the size of its candidate's edit: the view is moved as far, "
            "inside the control subspace. Matching the variance, as the controls are, does not match the size of what mean ablation removes. "
            "Every range of controls below, and conditions 3 and 4, are against these controls.\n",
            1,
        )
    (out_dir / "tables.md").write_text(text, encoding="utf-8", newline="\n")


def main(config_path: str, only_finish: bool = False) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir, source = Path(cfg["output_dir"]), Path(cfg["source_run"])
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    if only_finish:
        finish(out_dir, frozen)
        return
    commit = git_commit()
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_cfg = yaml.safe_load(Path(source_manifest["config"]).read_text(encoding="utf-8"))
    tests = cfg["tests"]
    n_controls = tests.get("controls", frozen["random_controls_per_subspace"])
    least = 1 - frozen["jacobian_near_unit_circle"]

    model, tokenizer, loaded_as = load_model(source_cfg)
    hidden, passes = model.config.hidden_size, source_cfg["capture"]["passes"]
    jacobian = cfg["candidates"].get("jacobian") or {}
    sets, homes = collect_sets(jacobian.get("runs", []), model, tokenizer, passes)
    if sets:
        log(f"{len(sets)} direction sets from {len(homes)} prompts of {len(jacobian['runs'])} Jacobian runs; {sum(s['modulus'] >= least for s in sets)} with modulus {least:g} or more")
    views = load_views(source, hidden)
    for prompt_id in homes:  # the prompts the directions come from are neither fitted nor tested on
        views.pop(prompt_id.partition("@")[0], None)
    counter_run = cfg["candidates"].get("counter_run")
    if counter_run:  # the tested prompts must also be ones the counter subspaces were not fitted on
        counter_fit = json.loads((Path(counter_run) / "fit.json").read_text(encoding="utf-8"))
        fit_ids, test_ids = [i for i in counter_fit["fit_prompts"] if i in views], [i for i in counter_fit["test_prompts"] if i in views]
    else:
        fit_ids, test_ids = split_by_prompt(list(views), cfg["split"]["test_share"], cfg["split"]["seed"])
    pop = population(views, fit_ids)
    references, notes = build_candidates({key: value for key, value in cfg["candidates"].items() if key != "jacobian"}, model, pop, hidden)
    spanned = spans(sets, least, jacobian.get("per_prompt"))
    candidates = {**references, **spanned}
    log(f"{len(fit_ids)} fit prompts, {len(test_ids)} held out; candidates: " + ", ".join(f"{name} ({len(b)})" for name, b in candidates.items()))
    fitted = fit(views, fit_ids, candidates, n_controls, tests["seed"], pop=pop)
    reports = {name: s["report"] for name, s in fitted["subspaces"].items()}
    by_id = {p["id"]: p for p in select_prompts({key: value for key, value in source_cfg.items() if key != "positions"}, tokenizer)}
    chosen = choose_held_out(test_ids, by_id, tests.get("prompts"), tests.get("max_tokens"), tests["seed"])
    (out_dir / "fit.json").write_text(
        json.dumps(
            to_jsonable(
                {
                    "fit_prompts": fit_ids,
                    "test_prompts": test_ids,
                    "tested": chosen,
                    "positions": fitted["positions"],
                    "notes": notes,
                    "subspaces": reports,
                    "direction_sets": [{**{key: s[key] for key in SET_FIELDS}, "dim": len(s["basis"])} for s in sets],
                    "overlaps": {name: {other: overlap(basis, b) for other, b in references.items()} for name, basis in spanned.items()},
                    "chance_overlap": {other: len(b) / (2 * hidden) for other, b in references.items()},
                }
            ),
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
    np.savez_compressed(
        out_dir / "subspaces.npz",
        **{name: s["candidate"].numpy() for name, s in fitted["subspaces"].items()},
        **{f"control/{name}/{i}": b.numpy() for name, s in fitted["subspaces"].items() for i, b in enumerate(s["controls"])},
        **{f"direction_set/{s['name']}": s["basis"].numpy() for s in sets},
    )
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": commit,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": {"folder": str(source), "run_id": source_manifest["run_id"], "git_commit": source_manifest["git_commit"]},
        "jacobian_runs": [
            {"folder": str(folder), **{key: json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))[key] for key in ("run_id", "git_commit")}}
            for folder in jacobian.get("runs", [])
        ],
        "model": source_cfg["model"],
        "loaded_as": loaded_as,
        "controls_per_subspace": n_controls,
        "control_edits": "rescaled to the size of the candidate's edit" if tests.get("match_edit_size") else "mean ablation, as for the candidate",
        "frozen": {key: frozen[key] for key in ("random_controls_per_subspace", "scratch_much_less_ratio", "jacobian_near_unit_circle")},
        "thresholds_yaml_sha256": file_sha256(Path("thresholds.yaml")),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "device": str(device_of(model)),
            "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")

    if sets and cfg.get("local", True):
        local_tests(model, sets, homes, pop, tests, n_controls, passes, out_dir, references)
        finish(out_dir, frozen)  # the local tables are there even if the rest is cut short
    del pop

    swapping = tests.get("swap", True) and len(chosen) > 1
    kept: tuple | None = None  # the unedited run of the prompt before, as the donor of the swap test
    for index, prompt_id in enumerate(chosen):
        target = out_dir / "prompts" / f"{prompt_id}.json"
        if target.exists():
            continue
        donor_id = chosen[index - 1]  # the first prompt takes the last one; fixed by the order, so a resumed run agrees
        if swapping and (kept is None or kept[0] != donor_id):
            _, states, logits = clean_run(model, by_id[donor_id], passes)
            kept = (donor_id, states, logits)
        record, kept = test_prompt(model, by_id[prompt_id], kept if swapping else None, fitted, tests, passes, check=index == 0)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(chosen)}] {prompt_id} ({record['n_tokens']} tokens): {record['seconds']:.0f}s")
    finish(out_dir, frozen)
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], only_finish=len(sys.argv) > 2 and sys.argv[2] == "finish")
