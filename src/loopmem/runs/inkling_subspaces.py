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

Outputs: ``fit.json``, ``subspaces.npz``, ``prompts/<id>.json`` (resumable), ``summary.json``, ``tables.md``,
``manifest.json``.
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
from loopmem.interventions.counter_swap import reader_space, reader_view
from loopmem.interventions.memory_tests import clear_test, latch_from, output_effect, scratch_verdict, swap_from
from loopmem.interventions.subspace import captured_variance, matched_random_subspaces, orthonormalise
from loopmem.probes.pass_counter import split_by_prompt
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import fit_donor, load_model, select_prompts, to_jsonable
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


def population(views: dict, ids: list[str]) -> dict:
    """From the fit prompts: the mean view of each pass (the donor of mean ablation), the covariance of the views
    of all passes pooled (what the matched controls are matched on), and the views themselves."""
    states = torch.cat([views[i]["states"] for i in ids], dim=1)  # [passes, positions, 2 * hidden]
    pooled = states.flatten(0, 1).double()
    centred = pooled - pooled.mean(0)
    return {
        "means": states.mean(1),
        "covariance": centred.T @ centred / (len(centred) - 1),
        "states": states,
        "input": torch.cat([views[i]["input"] for i in ids]),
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
        "input_variance": variance_inside(pop["input"], basis),
        "state_variance": [variance_inside(states, basis) for states in pop["states"]],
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
    return {name: orthonormalise(basis.float()) for name, basis in out.items()}, notes


def fit(views: dict, fit_ids: list[str], candidates: dict, n_controls: int, seed: int) -> dict:
    """Controls for every candidate and conditions 1 and 2 for all of them."""
    pop = population(views, fit_ids)
    subspaces = {}
    for index, (name, basis) in enumerate(candidates.items()):
        g = torch.Generator().manual_seed(1000 * (seed + 1) + index)
        controls = [b.float() for b in matched_random_subspaces(pop["covariance"], basis, n_controls, g)]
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
    loop = inkling_loop.bind(model, torch.tensor(prompt["input_ids"])[None])
    states = loop.run(passes)
    return loop, states, loop.readout(states[-1])


@torch.no_grad()
def test_prompt(model, prompt: dict, donor: tuple | None, fitted: dict, cfg: dict, passes: int) -> tuple[dict, tuple]:
    """Every test on one prompt, for every candidate and its controls. ``donor`` is ``(id, states, logits)`` of
    another prompt's unedited run for the swap test, or None. ``cfg`` is the config section ``tests``. Returns the
    record and this prompt's own ``(id, states, logits)``, which can serve as the donor of another."""
    t0 = time.time()
    loop, clean, clean_logits = clean_run(model, prompt, passes)
    t = clean.shape[2]
    positions = list(range(1, t))
    scored = torch.zeros(1, t, dtype=torch.bool)
    scored[:, 1:] = True
    space, means = reader_space(loop.hidden), fitted["means"]
    donor_states = donor_logits = None
    if donor is not None and cfg.get("swap", True):
        donor_states = fit_donor(donor[1], t)
        donor_logits = donor[2][:, torch.arange(t) % donor[2].shape[1]]

    def measure(basis: torch.Tensor) -> dict:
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

    subspaces = {name: {"candidate": measure(s["candidate"]), "controls": [measure(b) for b in s["controls"]]} for name, s in fitted["subspaces"].items()}
    record = {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": t,
        "passes": passes,
        "donor": donor[0] if donor_states is not None else None,
        "subspaces": subspaces,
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


# --- run ------------------------------------------------------------------------------------------------------------


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    commit = git_commit()
    out_dir, source = Path(cfg["output_dir"]), Path(cfg["source_run"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_cfg = yaml.safe_load(Path(source_manifest["config"]).read_text(encoding="utf-8"))
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    tests = cfg["tests"]
    n_controls = tests.get("controls", frozen["random_controls_per_subspace"])

    model, tokenizer, loaded_as = load_model(source_cfg)
    hidden, passes = model.config.hidden_size, source_cfg["capture"]["passes"]
    views = load_views(source, hidden)
    counter_run = cfg["candidates"].get("counter_run")
    if counter_run:  # the tested prompts must also be ones the counter subspaces were not fitted on
        counter_fit = json.loads((Path(counter_run) / "fit.json").read_text(encoding="utf-8"))
        fit_ids, test_ids = [i for i in counter_fit["fit_prompts"] if i in views], [i for i in counter_fit["test_prompts"] if i in views]
    else:
        fit_ids, test_ids = split_by_prompt(list(views), cfg["split"]["test_share"], cfg["split"]["seed"])
    pop = population(views, fit_ids)
    candidates, notes = build_candidates(cfg["candidates"], model, pop, hidden)
    del pop
    log(f"{len(fit_ids)} fit prompts, {len(test_ids)} held out; candidates: " + ", ".join(f"{name} ({len(b)})" for name, b in candidates.items()))
    fitted = fit(views, fit_ids, candidates, n_controls, tests["seed"])
    reports = {name: s["report"] for name, s in fitted["subspaces"].items()}
    (out_dir / "fit.json").write_text(
        json.dumps(to_jsonable({"fit_prompts": fit_ids, "test_prompts": test_ids, "positions": fitted["positions"], "notes": notes, "subspaces": reports}), indent=1),
        encoding="utf-8", newline="\n",
    )  # fmt: skip
    np.savez_compressed(
        out_dir / "subspaces.npz",
        **{name: s["candidate"].numpy() for name, s in fitted["subspaces"].items()},
        **{f"control/{name}/{i}": b.numpy() for name, s in fitted["subspaces"].items() for i, b in enumerate(s["controls"])},
    )
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": commit,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": {"folder": str(source), "run_id": source_manifest["run_id"], "git_commit": source_manifest["git_commit"]},
        "model": source_cfg["model"],
        "loaded_as": loaded_as,
        "controls_per_subspace": n_controls,
        "frozen": {key: frozen[key] for key in ("random_controls_per_subspace", "scratch_much_less_ratio")},
        "thresholds_yaml_sha256": file_sha256(Path("thresholds.yaml")),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "torch_threads": torch.get_num_threads()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")

    by_id = {p["id"]: p for p in select_prompts(source_cfg, tokenizer)}
    chosen = test_ids[: tests.get("prompts", len(test_ids))]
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
        record, kept = test_prompt(model, by_id[prompt_id], kept if swapping else None, fitted, tests, passes)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(chosen)}] {prompt_id}: {record['seconds']:.0f}s")
    records = [json.loads((out_dir / "prompts" / f"{i}.json").read_text(encoding="utf-8")) for i in chosen]
    summary = summarise(records, reports, frozen["scratch_much_less_ratio"])
    (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, reports), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
