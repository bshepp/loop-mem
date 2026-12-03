"""Does the pass marker drive the cycle? Hand a pass the counter content of an earlier state (NOTES/decisions.md D90).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_reset configs/<run>.yaml fit   # no model
    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_reset configs/<run>.yaml

Inkling 2 Mini, run past its three trained passes, goes round its three-pass programme again: pass 4 acts as a
first pass, pass 5 as a second, pass 6 as a last (results/phase4). The pilot of Phase 3 showed on seven prompts
that pass 3 handed the counter content of the first state acts as pass 2. If the state's counter content is what
tells a pass which pass it is, then the cycle can be steered: pass 4, handed the counter content of the *second*
state in place of the third's, should act as a last pass again, and keep the output sharp.

Two steps.

1. ``fit`` (no model; run it where the stored states are): from the states a full capture stored, on prompts that
   are then left alone, a probe for the pass index and the candidate counter subspaces, all in the reader's view:
   the class-mean differences of the three passes (2 directions), the single direction from the mean state of pass
   2 to that of pass 3 (the signature of the last pass), and one coordinate in both block sums. For every state
   that an edit touches, the frozen number of random control subspaces matched in dimension and in variance
   *within that pass*. Written to ``fit.json`` and ``fit.npz`` in the output folder.
2. The replay (model needed): every chosen held-out prompt is run to the largest pass count an edit needs; then,
   for each edit ``{k, source, passes}``, pass k+1 reads the state of pass k with only the candidate subspace taken
   from the state of pass ``source`` (``loopmem.interventions.counter_swap.partial_replay``), for every candidate,
   every control and the whole state (an identity: an exact repeat of pass ``source + 1``). Reported: which pass
   the probe takes the written state for, where it lies between the unedited pass and the repeated one, the
   experts shared with each, the marker coordinate, and the output: its distance from the unedited output and
   from the reference (what the model gives with ``passes - (k - source)`` passes) and its next-token loss.

An optional section ``holds`` repeats the edit: from the state of pass ``start`` on, every pass reads its state with
the candidate's content taken from the unedited state of pass ``source``, to ``passes`` passes (D97): is the output
then held where it was at ``start`` passes? Per held pass: the loss, the output's distance from the output at
``start`` passes, the step, and the pass the probe takes the written state for; next to a few of the controls.

Anything at a pass count other than the shipped one is EXTRAPOLATION for this checkpoint and is labelled so.
Outputs: ``fit.json``, ``fit.npz``, ``prompts/<id>.json`` (resumable), ``summary.json``, ``tables.md``,
``manifest.json``.
"""

import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.hooks.inkling_capture import run_recorded
from loopmem.interventions.counter_swap import held_run, partial_replay, reader_view
from loopmem.interventions.subspace import matched_random_subspaces, orthonormalise, principal_coordinates
from loopmem.probes.linear import LinearProbe, fit_probe
from loopmem.probes.pass_counter import class_mean_directions, split_by_prompt
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, load_model, select_prompts, to_jsonable
from loopmem.runs.inkling_subspaces import choose_held_out
from loopmem.runs.toy_summary import fmt, table


def hold_name(hold: dict) -> str:
    return f"from_pass{hold['start']}_on_every_pass_reads_the_counter_of_state{hold['source']}_to_{hold['passes']}_passes"


def edit_name(edit: dict) -> str:
    return f"pass{edit['k'] + 1}_reads_state{edit['k']}_with_counter_of_state{edit['source']}_at_{edit['passes']}_passes"


def stored(run_dir: Path, hidden: int, ids: list[str]) -> torch.Tensor:
    """Reader's views of the stored states of the given prompts, ``[passes, positions, 2 * hidden]``, first positions
    left out."""
    views = []
    for i in ids:
        with np.load(run_dir / "raw" / f"{i}.npz") as arrays:
            positions, states = arrays["sample/positions"], arrays["sample/states"]
        keep = positions != 0
        if keep.any():
            views.append(reader_view(torch.from_numpy(states[:, keep]).float(), hidden))
    return torch.cat(views, dim=1)


def fit(run_dir: Path, cfg: dict, n_controls: int) -> tuple[dict, dict]:
    """The probe, the candidate subspaces and their controls from stored states. ``cfg`` is the config (sections
    ``fit``, ``candidates`` and ``edits``). Returns the report and the arrays to store."""
    c = cfg["fit"]
    names = sorted(p.stem for p in (run_dir / "raw").glob("*.npz") if p.stem != "message_means")
    with np.load(run_dir / "raw" / f"{names[0]}.npz") as arrays:
        hidden = arrays["sample/states"].shape[-1] // 2
    fit_ids, test_ids = split_by_prompt(names, c["test_share"], c["seed"])
    used = sorted(random.Random(c["seed"]).sample(fit_ids, min(c.get("max_prompts", len(fit_ids)), len(fit_ids))))
    x = stored(run_dir, hidden, used)  # [passes, positions, dim]
    passes = x.shape[0]
    flat, labels = x.flatten(0, 1), torch.arange(passes).repeat_interleave(x.shape[1])
    probe = fit_probe(flat, labels, passes, l2=c["l2"])
    held = stored(run_dir, hidden, test_ids[: c.get("probe_test_prompts", len(test_ids))])
    accuracy = float(np.mean([float((probe.predict(held[k]) == k).float().mean()) for k in range(passes)]))
    means = x.double().mean(1)
    candidates = {"class_means": class_mean_directions(flat, labels, passes)}
    for a, b in cfg["candidates"].get("mean_differences", []):
        candidates[f"mean_of_pass{b}_minus_pass{a}"] = orthonormalise((means[b - 1] - means[a - 1]).float()[None])
    for coordinate in cfg["candidates"].get("coordinates", []):
        basis = torch.zeros(2, 2 * hidden)
        basis[0, coordinate] = basis[1, hidden + coordinate] = 1.0
        candidates[f"coordinate_{coordinate}"] = basis
    arrays = {f"candidate/{name}": basis.float().numpy() for name, basis in candidates.items()}
    arrays.update({"probe/weight": probe.weight.numpy(), "probe/bias": probe.bias.numpy(), "probe/mean": probe.mean.numpy(), "probe/scale": probe.scale.numpy()})
    variance = {}
    for k in sorted({edit["k"] for edit in cfg["edits"]}):
        if k > passes:
            raise ValueError(f"an edit touches the state of pass {k}, and the stored capture has {passes} passes")
        centred = x[k - 1].double() - x[k - 1].double().mean(0)
        covariance = centred.T @ centred / (len(centred) - 1)  # within the pass that is edited
        decomposition = principal_coordinates(covariance)
        for index, (name, basis) in enumerate(candidates.items()):
            g = torch.Generator().manual_seed(1000 * (c["seed"] + 1) + 10 * k + index)
            for i, control in enumerate(matched_random_subspaces(covariance, basis, n_controls, g, decomposition=decomposition)):
                arrays[f"control/state{k}/{name}/{i}"] = control.float().numpy()
            variance[f"state{k}/{name}"] = float(torch.einsum("kd,de,ke->", basis.double(), covariance, basis.double()) / torch.trace(covariance))
    report = {
        "hidden": hidden,
        "passes_in_the_stored_capture": passes,
        "fit_prompts": used,
        "held_out_prompts": test_ids,
        "fit_positions_per_pass": int(x.shape[1]),
        "probe_accuracy_on_held_out_prompts": accuracy,
        "candidates": {name: int(basis.shape[0]) for name, basis in candidates.items()},
        "share_of_the_edited_state_variance": variance,
        "controls_per_candidate": n_controls,
    }
    return report, arrays


def load_fit(out_dir: Path) -> dict:
    report = json.loads((out_dir / "fit.json").read_text(encoding="utf-8"))
    with np.load(out_dir / "fit.npz") as arrays:
        stored_arrays = {name: torch.from_numpy(arrays[name]) for name in arrays.files}
    candidates = {name.split("/", 1)[1]: basis for name, basis in stored_arrays.items() if name.startswith("candidate/")}
    controls: dict = {}
    for name, basis in stored_arrays.items():
        if name.startswith("control/"):
            _, state, candidate, index = name.split("/")
            controls.setdefault(state, {}).setdefault(candidate, {})[int(index)] = basis
    controls = {state: {c: [found[i] for i in sorted(found)] for c, found in by.items()} for state, by in controls.items()}
    probe = LinearProbe(stored_arrays["probe/weight"], stored_arrays["probe/bias"], stored_arrays["probe/mean"], stored_arrays["probe/scale"])
    return {"report": report, "candidates": candidates, "controls": controls, "probe": probe}


@torch.no_grad()
def replay_prompt(model, prompt: dict, fitted: dict, cfg: dict) -> dict:
    """Every edit on one prompt, for every candidate, its controls and the whole state."""
    t0 = time.time()
    device = device_of(model)
    ids = torch.tensor(prompt["input_ids"], device=device)
    loop = inkling_loop.bind(model, ids[None])
    holds = cfg.get("holds") or []
    longest = max([edit["passes"] for edit in cfg["edits"]] + [hold["passes"] for hold in holds])
    states, records = run_recorded(loop, longest)
    log_probs = [torch.log_softmax(loop.readout(state)[0].double(), dim=-1) for state in states]
    p = fitted["probe"]
    probe = LinearProbe(p.weight.to(device), p.bias.to(device), p.mean.to(device), p.scale.to(device))
    coordinates = cfg["candidates"].get("coordinates", [])
    loss = lambda log_p: float(-log_p[1:-1].gather(-1, ids[2:, None]).mean())  # noqa: E731
    out = {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": len(prompt["input_ids"]),
        "next_token_loss_by_pass_count": [loss(x) for x in log_probs],
        "median_relative_step_by_pass": [None, *((torch.linalg.vector_norm((states[1:] - states[:-1])[:, 0, 1:].double(), dim=-1) / torch.linalg.vector_norm(states[:-1, 0, 1:].double(), dim=-1)).median(dim=-1).values.tolist())],
        "edits": {},
        "holds": {},
    }
    for edit in cfg["edits"]:
        n, k, source = edit["passes"], edit["k"], edit["source"]

        def replay(basis: torch.Tensor) -> dict:
            return partial_replay(loop, states[:n], records[:n], log_probs[:n], basis.to(device), k=k, source=source, probe=probe, coordinates=coordinates, input_ids=ids)

        found = {name: {"candidate": replay(basis), "controls": [replay(c) for c in fitted["controls"][f"state{k}"][name]]} for name, basis in fitted["candidates"].items()}
        found["whole_state"] = {"candidate": replay(torch.eye(2 * loop.hidden)), "controls": []}
        out["edits"][edit_name(edit)] = {"k": k, "source": source, "passes": n, "replayed_pass": source + 1, "subspaces": found}
    for hold in holds:

        def held(basis: torch.Tensor) -> dict:
            return held_run(loop, states, log_probs, basis.to(device), source=hold["source"], start=hold["start"], passes=hold["passes"], probe=probe, coordinates=coordinates, input_ids=ids)

        wanted = hold.get("candidates") or list(fitted["candidates"])
        out["holds"][hold_name(hold)] = {
            **{key: hold[key] for key in ("source", "start", "passes")},
            "subspaces": {name: {"candidate": held(fitted["candidates"][name]), "controls": [held(c) for c in fitted["controls"][f"state{hold['start']}"][name][: hold.get("controls", 3)]]} for name in wanted},
        }
    out["seconds"] = round(time.time() - t0, 1)
    return out


HELD = ("next_token_loss", "kl_from_the_output_at_the_start", "kl_from_the_unedited_output", "relative_step", "read_as_the_held_pass", "coordinate_b3")


def summarise_holds(records: list[dict]) -> dict:
    """For every hold and candidate, per held pass: each measure as a mean over prompts, next to the range over the
    controls (each control first averaged over the same prompts); and the unedited run's loss and step by pass."""
    out: dict = {}
    if not records or not records[0].get("holds"):
        return out
    for name, first in records[0]["holds"].items():
        target = first["source"]  # the probe's class j is pass j + 1: a pass reading the counter of state ``source`` acts as pass ``source + 1``

        def value(result: dict, measure: str, i: int):
            if measure == "read_as_the_held_pass":
                return result["probe_share_by_pass"][i][target]
            if measure == "coordinate_b3":
                return result["coordinate"][i]["b3"][0] if result["coordinate"][i]["b3"] else None
            return result[measure][i]

        passes = first["subspaces"][next(iter(first["subspaces"]))]["candidate"]["pass"]
        entry: dict = {
            **{key: first[key] for key in ("source", "start", "passes")},
            "pass": passes,
            "unedited": {
                "next_token_loss_by_pass_count": [float(np.mean([r["next_token_loss_by_pass_count"][k - 1] for r in records])) for k in range(1, first["passes"] + 1)],
                "median_relative_step_by_pass": [None, *(float(np.mean([r["median_relative_step_by_pass"][k - 1] for r in records])) for k in range(2, first["passes"] + 1))],
            },
            "subspaces": {},
        }
        for candidate, found in first["subspaces"].items():
            n_controls = len(found["controls"])
            rows = {}
            for measure in HELD:

                def mean(pick, i: int):
                    values = [value(pick(r), measure, i) for r in records]
                    return None if any(v is None for v in values) else float(np.mean(values))

                mine = [mean(lambda r: r["holds"][name]["subspaces"][candidate]["candidate"], i) for i in range(len(passes))]
                others = [[mean(lambda r, c=c: r["holds"][name]["subspaces"][candidate]["controls"][c], i) for i in range(len(passes))] for c in range(n_controls)]
                rows[measure] = {
                    "candidate": mine,
                    "controls_min": [None if not others or others[0][i] is None else min(o[i] for o in others) for i in range(len(passes))],
                    "controls_max": [None if not others or others[0][i] is None else max(o[i] for o in others) for i in range(len(passes))],
                }
            entry["subspaces"][candidate] = {"dim": found["candidate"]["dimension"], "controls": n_controls, **rows}
        out[name] = entry
    return out


def hold_tables(holds: dict) -> str:
    text = ""
    for e in holds.values():
        u = e["unedited"]
        text += (
            f"\n## From pass {e['start']} on, every pass reads its state with the candidate's content taken from the state of pass {e['source']} "
            f"(to {e['passes']} passes)\n\nIf the candidate carries the count, every held pass acts as pass {e['source'] + 1}. In brackets: the range over the "
            "matched random subspaces. The last two columns are the unedited run.\n"
        )
        for candidate, s in e["subspaces"].items():
            cell = lambda m, i, digits=3: fmt(s[m]["candidate"][i], digits) + ("" if s[m]["controls_min"][i] is None else f" ({fmt(s[m]['controls_min'][i], digits)} to {fmt(s[m]['controls_max'][i], digits)})")  # noqa: E731
            text += f"\n{candidate} ({s['dim']} dimensions, {s['controls']} controls):\n\n"
            text += table(
                ["after pass", "next-token loss", f"KL from the output with {e['start']} passes", "median relative step", f"share of positions read as pass {e['source'] + 1}",
                 "marker coordinate", "unedited: next-token loss", "unedited: median relative step"],
                [
                    [k, cell("next_token_loss", i), cell("kl_from_the_output_at_the_start", i), cell("relative_step", i), cell("read_as_the_held_pass", i),
                     "" if s["coordinate_b3"]["candidate"][i] is None else fmt(s["coordinate_b3"]["candidate"][i], 1), fmt(u["next_token_loss_by_pass_count"][k - 1], 3), fmt(u["median_relative_step_by_pass"][k - 1], 3)]
                    for i, k in enumerate(e["pass"])
                ],
            )  # fmt: skip
    return text


MEASURES = ("kl_from_clean", "kl_from_replay_reference", "next_token_loss", "state_likeness", "experts_shared_with_clean_pass", "experts_shared_with_replayed_pass")


def summarise(records: list[dict]) -> dict:
    """For every edit and candidate: each measure as a mean over prompts, next to the range over its controls (each
    control first averaged over the same prompts); the share of positions the probe takes the written state for
    the repeated pass; and the unedited model's numbers for scale."""
    out: dict = {"prompts": len(records), "edits": {}}
    if not records:
        return out
    passes = len(records[0]["next_token_loss_by_pass_count"])
    out["next_token_loss_by_pass_count"] = [float(np.mean([r["next_token_loss_by_pass_count"][i] for r in records])) for i in range(passes)]
    for name, first in records[0]["edits"].items():
        target = first["replayed_pass"] - 1  # the probe's class j is pass j + 1
        value = lambda result, measure: result["probe_share_by_pass"][target] if measure == "read_as_the_repeated_pass" else result[measure]  # noqa: E731
        clean = [r["edits"][name]["subspaces"]["whole_state"]["candidate"]["clean"] for r in records]
        entry: dict = {
            "k": first["k"], "source": first["source"], "passes": first["passes"], "replayed_pass": first["replayed_pass"],
            "unedited": {
                "next_token_loss": float(np.mean([c["next_token_loss"]["clean"] for c in clean])),
                "next_token_loss_of_the_reference": float(np.mean([c["next_token_loss"]["replay_reference"] for c in clean])),
                "kl_from_the_reference": float(np.mean([c["kl_between_clean_and_replay_reference"] for c in clean])),
                "read_as_the_repeated_pass": float(np.mean([c["probe_share_by_pass"][target] for c in clean])),
                "experts_shared_between_the_two_passes": float(np.mean([c["experts_shared_between_the_two_passes"] for c in clean])),
            },
            "subspaces": {},
        }  # fmt: skip
        for candidate in first["subspaces"]:
            rows = {}
            n_controls = len(first["subspaces"][candidate]["controls"])
            for measure in MEASURES + ("read_as_the_repeated_pass",):
                mine = float(np.mean([value(r["edits"][name]["subspaces"][candidate]["candidate"], measure) for r in records]))
                others = [float(np.mean([value(r["edits"][name]["subspaces"][candidate]["controls"][i], measure) for r in records])) for i in range(n_controls)]
                rows[measure] = {
                    "candidate": mine,
                    "controls_min": min(others) if others else None,
                    "controls_median": float(np.median(others)) if others else None,
                    "controls_max": max(others) if others else None,
                }
            coordinate = [r["edits"][name]["subspaces"][candidate]["candidate"]["coordinate"]["b3"] for r in records]
            rows["coordinate_b3_after_the_edited_pass"] = float(np.mean([c[0] for c in coordinate])) if coordinate and coordinate[0] else None
            entry["subspaces"][candidate] = {"dim": first["subspaces"][candidate]["candidate"]["dimension"], **rows}
        out["edits"][name] = entry
    return out


def tables(summary: dict, shipped: int) -> str:
    cell = lambda row, digits=3: fmt(row["candidate"], digits) + ("" if row["controls_min"] is None else f" ({fmt(row['controls_min'], digits)} to {fmt(row['controls_max'], digits)})")  # noqa: E731
    text = (
        "# Handing a pass the counter content of an earlier state\n\nGenerated by `loopmem.runs.inkling_reset`. "
        f"{summary['prompts']} held-out prompts. The checkpoint was trained at {shipped} passes: **every quantity at another pass count is EXTRAPOLATION.** "
        "In brackets: the range over the matched random subspaces. Next-token loss of the unedited model by pass count on these prompts: "
        + ", ".join(f"{i + 1}: {fmt(v, 3)}" for i, v in enumerate(summary.get("next_token_loss_by_pass_count", [])))
        + ".\n"
    )
    for name, e in summary["edits"].items():
        u = e["unedited"]
        text += (
            f"\n## Pass {e['k'] + 1} reads the state of pass {e['k']} with the candidate's content taken from the state of pass {e['source']} "
            f"(run to {e['passes']} passes)\n\nIf the candidate carries the count, the edited pass acts as pass {e['replayed_pass']} and the output is the "
            f"model's with {e['passes'] - (e['k'] - e['source'])} passes (the reference). Unedited: loss {fmt(u['next_token_loss'], 3)}, the reference's loss "
            f"{fmt(u['next_token_loss_of_the_reference'], 3)}, KL from the reference to the unedited output {fmt(u['kl_from_the_reference'], 3)}; the probe takes "
            f"{fmt(100 * u['read_as_the_repeated_pass'], 1)}% of the unedited pass's positions for pass {e['replayed_pass']}; the two passes share "
            f"{fmt(u['experts_shared_between_the_two_passes'], 3)} of their experts.\n\n"
        )
        rows = [
            [candidate, s["dim"], cell(s["read_as_the_repeated_pass"]), cell(s["state_likeness"]), cell(s["experts_shared_with_replayed_pass"]), cell(s["experts_shared_with_clean_pass"]),
             cell(s["next_token_loss"]), cell(s["kl_from_replay_reference"]), cell(s["kl_from_clean"]), fmt(s["coordinate_b3_after_the_edited_pass"], 1)]
            for candidate, s in e["subspaces"].items()
        ]  # fmt: skip
        text += table(
            ["candidate", "dimensions", f"share of positions read as pass {e['replayed_pass']}", "state: 0 the unedited pass, 1 the repeated one", "experts shared with the repeated pass",
             "with the unedited pass", "next-token loss", "KL from the reference", "KL from the unedited output", "marker coordinate after the pass"],
            rows,
        )  # fmt: skip
    return text


def main(config_path: str, mode: str = "replay") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir, source = Path(cfg["output_dir"]), Path(cfg["source_run"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    n_controls = cfg["fit"].get("controls", frozen["random_controls_per_subspace"])
    if mode == "fit" or not (out_dir / "fit.npz").exists():
        report, arrays = fit(source, cfg, n_controls)
        report["git_commit"] = git_commit()
        (out_dir / "fit.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        np.savez_compressed(out_dir / "fit.npz", **arrays)
        log(f"fit: {report['fit_positions_per_pass']} positions per pass from {len(report['fit_prompts'])} prompts; probe accuracy on held-out prompts {report['probe_accuracy_on_held_out_prompts']:.4f}")
        if mode == "fit":
            return
    fitted = load_fit(out_dir)
    commit = git_commit()
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_cfg = yaml.safe_load(Path(source_manifest["config"]).read_text(encoding="utf-8"))
    model, tokenizer, loaded_as = load_model(source_cfg)
    shipped = source_cfg["model"]["shipped_passes"]
    by_id = {p["id"]: p for p in select_prompts({key: value for key, value in source_cfg.items() if key != "positions"}, tokenizer)}
    r = cfg["replay"]
    chosen = choose_held_out(fitted["report"]["held_out_prompts"], by_id, r.get("prompts"), r.get("max_tokens"), r["seed"])
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": commit,
        "fit_git_commit": fitted["report"].get("git_commit"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": {"folder": str(source), "run_id": source_manifest["run_id"], "git_commit": source_manifest["git_commit"]},
        "model": source_cfg["model"],
        "loaded_as": loaded_as,
        "edits": cfg["edits"],
        "holds": cfg.get("holds") or [],
        "extrapolation": f"the checkpoint was trained at {shipped} passes; every quantity at another pass count is out of distribution",
        "controls_per_candidate": n_controls,
        "frozen_controls_per_subspace": frozen["random_controls_per_subspace"],
        "tested": chosen,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device_of(model)), "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    for index, prompt_id in enumerate(chosen):
        target = out_dir / "prompts" / f"{prompt_id}.json"
        if not target.exists():
            record = replay_prompt(model, by_id[prompt_id], fitted, cfg)
            target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
            log(f"[{index + 1}/{len(chosen)}] {prompt_id} ({record['n_tokens']} tokens): {record['seconds']:.0f}s")
    records = [json.loads((out_dir / "prompts" / f"{i}.json").read_text(encoding="utf-8")) for i in chosen]
    summary = summarise(records)
    summary["holds"] = summarise_holds(records)
    (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, shipped) + hold_tables(summary["holds"]), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
