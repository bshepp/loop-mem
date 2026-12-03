"""What the toy models of Phase 5 do with a register, a carry and a randomised pass count (NOTES/decisions.md D101).

    uv run python -m loopmem.runs.toy_phase5 configs/phase5_toy_train.yaml [worker processes]

For every model the training config lists whose checkpoint exists, and for the two Phase 1 baselines of the same
task and architecture (trained at a fixed count, and with a sampled count), on fresh prompts of the pointer task:

- **accuracy at every pass count** up to 64, from the training manifests;
- **at depth**: a run to 64 passes with a twin started the frozen 1e-4 away. The frozen classifier's class of
  every scored position by the passes it sees, the median relative step, and how many twins come together;
- **a clock past the work**: every answer of the task needs at most 4 lookups, so from pass 5 on nothing is left
  to compute. A linear probe is asked to tell the states of passes 5, 6, 7 and 8 apart on held-out prompts
  (chance 0.25; and how often it gets odd or even right, chance 0.5: a cycle of period 2 allows that much and no
  more). A state that settles carries no clock;
- **the register** (models that have one; for the others the same last coordinates, unprotected, as a
  comparison): its share of the state's variance within a pass; the scratch-subspace test of section 5 of the
  brief at the model's fixed count, next to random subspaces matched in dimension and in variance within a pass
  (and, separately, the same controls with every edit rescaled to the size of the register's); the eigenvalues
  of the one-position Jacobian of the pass map inside the register (the block ``B J B^T``) and inside the same
  controls, and how much of the Jacobian's leading eigenvectors lies in it;
- **the carry gate** (models that have one): how much of the previous state it keeps, by pass.

One json per model in ``<output_dir>/analysis`` (a model whose json exists is skipped), then ``summary.json`` and
``tables.md`` there. No threshold is fitted: the classifier's, the number of controls and the "much less" ratio
are the frozen ones.
"""

import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.interventions.memory_tests import scratch_verdict
from loopmem.interventions.subspace import captured_variance, matched_random_subspace
from loopmem.metrics.classify import Thresholds, load_thresholds
from loopmem.metrics.run_analysis import analyse_run
from loopmem.probes.linear import fit_probe
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.toy_battery import rounded
from loopmem.runs.toy_phase5_train import build_specs
from loopmem.runs.toy_scratch_controls import edit_sizes, measure
from loopmem.runs.toy_summary import fmt, table
from loopmem.toy.analysis import Loaded, generator, load, window_run
from loopmem.toy.loops import bind
from loopmem.toy.models import register_basis

SETTINGS = {
    "seed": 610000,
    "prompts": 512,  # the register test and the clock
    "depth": 64,
    "depth_prompts": 256,
    "windows": (8, 16, 32, 64),
    "report_passes": (2, 4, 6, 8, 16, 32, 64),
    "clock_passes": (5, 6, 7, 8),
    "pseudo_register": 8,  # for a model without a register: its last coordinates, as a comparison
    "jacobian_prompts": 8,
    "leading": 4,
    "gate_passes": 16,
}
LABELS = ("converged", "cyclic", "chaotic", "drifting", "unclassified")


def queries_of(loaded: Loaded) -> list[int]:
    return list(range(loaded.task.n_nodes, loaded.task.seq_len))


@torch.no_grad()
def depth_report(loaded: Loaded, thresholds: Thresholds, s: dict) -> dict:
    """The run to ``depth`` passes with a twin: classes, steps, and whether the twins come together."""
    queries = queries_of(loaded)
    batch = loaded.task.sample(s["depth_prompts"], generator(s["seed"] + 1))
    loop, states, twin = window_run(loaded, batch, s["seed"] + 1, s["depth"])
    flat = lambda x: x[:, :, queries].flatten(1, 2)  # noqa: E731  [states, trajectories, dim]
    windows = [w for w in s["windows"] if w <= s["depth"]]
    passes = [p for p in s["report_passes"] if p <= s["depth"]]
    run = analyse_run(flat(states), flat(twin), first_pass=loop.first_pass, report_passes=passes, windows=windows, thresholds=thresholds)
    distance = run["twin_distance"]  # [passes reported, trajectories]
    start = np.linalg.norm((flat(twin)[0] - flat(states)[0]).double().numpy(), axis=-1) / np.linalg.norm(flat(states)[0].double().numpy(), axis=-1)
    return {
        "trajectories": int(distance.shape[1]),
        "passes": passes,
        "median_relative_step": [None if np.isnan(row).all() else float(np.nanmedian(row)) for row in run["relative_step"]],
        "median_twin_distance": [float(np.nanmedian(row)) for row in distance],
        "share_of_twins_nearer_than_at_the_start": float((distance[-1] < start).mean()),
        "classes": {w: {name: float(np.mean(run["labels"][w] == name)) for name in LABELS} for w in windows},
    }


def clock_report(loaded: Loaded, s: dict) -> dict:
    """Can the states of the passes after the work be told apart? Held-out accuracy of a linear probe."""
    queries, passes = queries_of(loaded), list(s["clock_passes"])
    with torch.no_grad():
        batch = loaded.task.sample(s["prompts"], generator(s["seed"] + 2))
        loop = bind(loaded.model, batch.fields, seed=s["seed"] + 2)
        states = loop.run(max(passes))
        picked = torch.stack([loop.state_after(states, p)[:, queries] for p in passes])  # [classes, prompts, queries, dim]
    half = s["prompts"] // 2
    side = lambda rows: (picked[:, rows].flatten(1, 2).flatten(0, 1).double(), torch.arange(len(passes)).repeat_interleave(picked[:, rows].flatten(1, 2).shape[1]))  # noqa: E731
    (x_fit, y_fit), (x_test, y_test) = side(slice(0, half)), side(slice(half, s["prompts"]))
    probe = fit_probe(x_fit, y_fit, len(passes))
    predicted, truth = torch.tensor(passes)[probe.predict(x_test)], torch.tensor(passes)[y_test]
    return {
        "passes": passes,
        "chance": 1 / len(passes),
        "held_out_accuracy": float((predicted == truth).double().mean()),
        # a cycle of period 2 makes passes two apart alike: then only odd from even can be told (chance 0.5)
        "held_out_accuracy_odd_from_even": float((predicted % 2 == truth % 2).double().mean()),
    }


def register_jacobian(loaded: Loaded, basis: torch.Tensor, controls: list[torch.Tensor], passes: int, s: dict) -> dict:
    """Eigenvalues of the one-position Jacobian of the pass map inside the register and inside its controls, at the
    state each pass from the second on reads, in float64. Medians over prompts and query positions."""
    model, queries = loaded.model64, queries_of(loaded)
    batch = loaded.task.sample(s["jacobian_prompts"], generator(s["seed"] + 3))
    with torch.no_grad():
        loop = bind(model, batch.fields, seed=s["seed"] + 3)
        states = loop.run(passes)
    b = basis.double()
    cs = [c.double() for c in controls]
    radius = lambda sub, j: float(torch.linalg.eigvals(sub @ j @ sub.T).abs().max())  # noqa: E731
    out = {}
    for k in range(max(loop.first_pass, 1), passes):  # pass k + 1 reads the state of pass k
        state = loop.state_after(states, k)
        own, others, whole, shares, near = [], [], [], [], []
        for row in range(s["jacobian_prompts"]):
            for position in queries:
                j = torch.func.jacfwd(loop.position_map(state, position, row))(state[row, position]).detach()
                values, vectors = torch.linalg.eig(j)
                order = values.abs().argsort(descending=True)[: s["leading"]]
                inside = (vectors[:, order].T @ b.T.to(vectors.dtype)).abs().pow(2).sum(-1) / vectors[:, order].abs().pow(2).sum(0)
                block = torch.linalg.eigvals(b @ j @ b.T)
                own.append(float(block.abs().max()))
                near.append(float(((block - 1).abs() < 0.2).double().mean()))
                others.append([radius(c, j) for c in cs])
                whole.append(float(values.abs().max()))
                shares.append(float(inside.mean()))
        others = np.array(others)  # [operating points, controls]
        out[k] = {
            "operating_points": len(own),
            "register_block_leading_modulus": float(np.median(own)),
            "register_block_share_of_eigenvalues_within_0.2_of_1": float(np.mean(near)),
            "control_blocks_leading_modulus": {"min": float(np.median(others, axis=0).min()), "median": float(np.median(others)), "max": float(np.median(others, axis=0).max())},
            "whole_jacobian_leading_modulus": float(np.median(whole)),
            "share_of_the_leading_eigenvectors_inside_the_register": float(np.mean(shares)),
        }
    return out


def register_report(loaded: Loaded, much_less: float, n_controls: int, s: dict) -> dict:
    """The register against matched random subspaces: variance, the scratch-subspace test, the Jacobian inside it."""
    cfg, model, task = loaded.model.cfg, loaded.model, loaded.task
    protected = cfg.register > 0
    basis = register_basis(cfg if protected else dataclasses.replace(cfg, register=s["pseudo_register"])).double()
    narrow = basis.float()  # for edits of float32 states
    queries, passes = queries_of(loaded), loaded.spec.n_fixed
    with torch.no_grad():
        batch = task.sample(s["prompts"], generator(s["seed"]))
        loop = bind(model, batch.fields, seed=s["seed"])
        clean = loop.run(passes)
        context = model.encode(batch.fields)
        scored = torch.zeros(batch.targets.shape, dtype=torch.bool)
        scored[:, queries] = True
        setup = {
            "loop": loop, "clean": clean, "means": clean[:, :, queries].mean(dim=(1, 2), keepdim=True), "passes": passes,
            "input_state": torch.cat([context, context], dim=-1), "queries": queries, "scored": scored, "real_states": clean,
        }  # fmt: skip
        by_pass = [torch.cov(state[:, queries].flatten(0, 1).double().T) for state in clean]
        within = torch.stack(by_pass).mean(0)  # variance within a pass: what mean ablation removes
        candidate = measure(setup, basis)
        own_sizes = edit_sizes(setup, basis)
        controls = [matched_random_subspace(within, basis, generator(s["seed"] + 100 + i)) for i in range(n_controls)]
        kinds = {}
        for kind in ("within", "resized"):
            found = [measure(setup, c, match=basis if kind == "resized" else None) for c in controls]
            sizes = np.array([edit_sizes(setup, c) for c in controls])
            between = [x["effect_between_max"] for x in found]
            kinds[kind] = {
                "effect_between_max": {"min": min(between), "median": float(np.median(between)), "max": max(between)},
                "effect_last_max": max(x["effect_last"] for x in found),
                "edit_size_ratio": (np.array(own_sizes) / np.median(sizes, axis=0)).tolist(),
                "register_exceeds_every_control_between_passes": bool(candidate["effect_between_max"] > max(between)),
                "verdict": scratch_verdict(candidate, found, much_less),
            }
        right = lambda states: float((loop.readout(states[-1]).argmax(-1)[scored] == batch.targets[scored]).double().mean())  # noqa: E731
        accuracy = {"clean": right(clean)}
        for k in range(1, passes):  # the register of the state pass k + 1 reads, replaced by its mean at the query positions

            def edit(state: torch.Tensor, k: int = k) -> torch.Tensor:
                out = state.clone()
                out[:, queries] = state[:, queries] - (state[:, queries] - setup["means"][k - 1]) @ narrow.T @ narrow
                return out

            accuracy[f"register_cleared_in_the_state_of_pass_{k}"] = right(loop.run(passes, edits={k: edit}, clean=clean))
    return {
        "protected": protected,
        "coordinates_per_block": int(basis.shape[0] // 2),
        "equal_share": basis.shape[0] / basis.shape[1],
        "passes": passes,
        "variance_share_by_pass": [float(captured_variance(c, basis) / torch.trace(c)) for c in by_pass],
        "input_variance": candidate["input_variance"],
        "effect_between": candidate["effect_between"],
        "effect_between_max": candidate["effect_between_max"],
        "effect_last": candidate["effect_last"],
        "accuracy": accuracy,
        "controls": kinds,
        "jacobian": register_jacobian(loaded, basis, controls, passes, s),
    }


@torch.no_grad()
def carry_report(loaded: Loaded, s: dict) -> dict:
    """How much of the previous state the carry gate keeps at the scored positions, by pass."""
    queries = queries_of(loaded)
    batch = loaded.task.sample(s["prompts"], generator(s["seed"] + 4))
    loop = bind(loaded.model, batch.fields, seed=s["seed"] + 4)
    state, rows = loop.start, {}
    for k in range(2, s["gate_passes"] + 1):
        state, info = loaded.model.step(state, loop.context, return_info=True)
        g = info["carry"][:, queries]
        rows[k] = {"mean": float(g.mean()), "share_above_0.9": float((g > 0.9).double().mean()), "share_below_0.1": float((g < 0.1).double().mean())}
    return {"by_pass": rows}


def model_report(loaded: Loaded, thresholds: Thresholds, much_less: float, n_controls: int, s: dict = SETTINGS) -> dict:
    report = {
        "id": loaded.spec.id,
        "variant": loaded.spec.variant,
        "trained_passes": [loaded.spec.n_fixed] if loaded.spec.variant == "fixed" else [loaded.spec.n_min, loaded.spec.n_max],
        "init_from": loaded.spec.init_from,
        "trainable": loaded.spec.trainable,
        "register": loaded.model.cfg.register,
        "carry": loaded.model.cfg.carry,
        "depth": depth_report(loaded, thresholds, s),
        "clock": clock_report(loaded, s),
        "register_test": register_report(loaded, much_less, n_controls, s),
    }
    if loaded.model.cfg.carry:
        report["carry_gate"] = carry_report(loaded, s)
    return report


def arm_of(model_id: str) -> str:
    """``ptr-msg-ftS-loop-s1`` -> ``ftS-loop``."""
    return model_id.split("-", 2)[2].rsplit("-s", 1)[0]


def summarise(reports: dict, accuracy: dict) -> dict:
    """By arm, with the seeds side by side: ``reports`` and ``accuracy`` (by pass count) are keyed by model id."""
    arms: dict = {}
    for model_id, r in reports.items():
        t, d = r["register_test"], r["depth"]
        last = max(t["jacobian"], key=int)
        deep = d["classes"][max(d["classes"], key=int)]
        entry = {
            "id": model_id,
            "accuracy_by_passes": accuracy.get(model_id, {}),
            "classes_at_depth": deep,
            "median_step_at_depth": d["median_relative_step"][-1],
            "twins_nearer_than_at_the_start": d["share_of_twins_nearer_than_at_the_start"],
            "clock_accuracy": r["clock"]["held_out_accuracy"],
            "clock_accuracy_odd_from_even": r["clock"]["held_out_accuracy_odd_from_even"],
            "register": {
                "protected": t["protected"],
                "coordinates": t["coordinates_per_block"],
                "variance_share": float(np.mean(t["variance_share_by_pass"])),
                "equal_share": t["equal_share"],
                "effect_between_max": t["effect_between_max"],
                "controls_within": t["controls"]["within"]["effect_between_max"],
                "exceeds_every_control_within": t["controls"]["within"]["register_exceeds_every_control_between_passes"],
                "exceeds_every_control_resized": t["controls"]["resized"]["register_exceeds_every_control_between_passes"],
                "effect_last": t["effect_last"],
                "qualifies": t["controls"]["within"]["verdict"].get("qualifies"),
                "accuracy": t["accuracy"],
                "jacobian_block_leading_modulus": t["jacobian"][last]["register_block_leading_modulus"],
                "jacobian_control_blocks": t["jacobian"][last]["control_blocks_leading_modulus"],
                "whole_jacobian_leading_modulus": t["jacobian"][last]["whole_jacobian_leading_modulus"],
                "leading_eigenvectors_inside": t["jacobian"][last]["share_of_the_leading_eigenvectors_inside_the_register"],
            },
        }
        if "carry_gate" in r:
            gate = r["carry_gate"]["by_pass"]
            entry["carry_gate_mean"] = {k: gate[k]["mean"] for k in gate}
            entry["carry_gate_held"] = {k: gate[k]["share_above_0.9"] for k in gate}
        arms.setdefault(arm_of(model_id), []).append(entry)
    return {"models": len(reports), "arms": arms}


def tables(summary: dict) -> str:
    arms = summary["arms"]
    passes = sorted({int(p) for seeds in arms.values() for e in seeds for p in e["accuracy_by_passes"]})
    text = (
        "# Phase 5 on the toy models: register, carry, randomised pass count\n\nGenerated by `loopmem.runs.toy_phase5`. "
        f"{summary['models']} models of the pointer task with the Inkling-like loop; every answer needs at most 4 lookups, one per pass. "
        "`fixed` and `sampled` are the Phase 1 baselines (trained at 4 passes, and with 1 to 6). Induced results: they show what "
        "the architecture can support, not what a shipped model does.\n\n## Accuracy by number of passes\n\n"
    )
    text += table(["model", *(str(p) for p in passes)], [[e["id"], *(fmt(e["accuracy_by_passes"].get(str(p)), 2) for p in passes)] for seeds in arms.values() for e in seeds])
    text += "\n## At 64 passes\n\nClasses by the frozen thresholds at the scored positions, with a twin 1e-4 away. The clock: held-out accuracy of a probe telling the states of passes 5 to 8 apart (chance 0.25), and of telling odd passes from even ones (chance 0.5).\n\n"
    text += table(
        ["model", "converged, %", "cyclic, %", "chaotic, %", "unclassified, %", "median step into pass 64", "twins nearer than at the start, %", "clock accuracy", "odd from even"],
        [
            [e["id"], *(fmt(100 * e["classes_at_depth"][name], 1) for name in ("converged", "cyclic", "chaotic", "unclassified")), fmt(e["median_step_at_depth"], 4),
             fmt(100 * e["twins_nearer_than_at_the_start"], 1), fmt(e["clock_accuracy"], 3), fmt(e["clock_accuracy_odd_from_even"], 3)]
            for seeds in arms.values() for e in seeds
        ],
    )  # fmt: skip
    text += (
        "\n## The register\n\nFor a model without a protected register the same last 8 coordinates, unprotected, are tested as a comparison. "
        "Effects are the KL from the unedited output at the fixed count when the register's content is replaced by its mean in the state a pass reads; "
        "controls: the frozen number of random subspaces matched in dimension and in variance within a pass.\n\n"
    )
    text += table(
        ["model", "protected", "coordinates", "share of state variance (equal share)", "effect between passes", "controls (min to max)", "exceeds every control (plain / resized)",
         "effect after the last pass", "accuracy with it cleared before the last pass (clean)", "Jacobian block: leading modulus (controls)", "leading eigenvectors inside it"],
        [
            [e["id"], "yes" if g["protected"] else "no", g["coordinates"], f"{fmt(g['variance_share'], 3)} ({fmt(g['equal_share'], 3)})", fmt(g["effect_between_max"], 4),
             f"{fmt(g['controls_within']['min'], 4)} to {fmt(g['controls_within']['max'], 4)}", f"{'yes' if g['exceeds_every_control_within'] else 'no'} / {'yes' if g['exceeds_every_control_resized'] else 'no'}",
             f"{g['effect_last']:.1e}", f"{fmt(list(g['accuracy'].values())[-1], 3)} ({fmt(g['accuracy']['clean'], 3)})",
             f"{fmt(g['jacobian_block_leading_modulus'], 2)} ({fmt(g['jacobian_control_blocks']['min'], 2)} to {fmt(g['jacobian_control_blocks']['max'], 2)})", fmt(g["leading_eigenvectors_inside"], 3)]
            for seeds in arms.values() for e in seeds for g in [e["register"]]
        ],
    )  # fmt: skip
    gated = [e for seeds in arms.values() for e in seeds if "carry_gate_mean" in e]
    if gated:
        shown = [k for k in gated[0]["carry_gate_mean"] if int(k) in (2, 3, 4, 5, 6, 8, 12, 16)]
        text += "\n## The carry gate\n\nMean share of the previous state kept at the scored positions (in brackets: share of coordinates kept at more than 0.9), by pass.\n\n"
        text += table(["model", *(f"pass {k}" for k in shown)], [[e["id"], *(f"{fmt(e['carry_gate_mean'][k], 2)} ({fmt(e['carry_gate_held'][k], 2)})" for k in shown)] for e in gated])
    return text


def analyse_one(model_id: str, checkpoint: str, target: str, threads: int) -> tuple[str, float]:
    """Worker: the report of one model, written to ``target``. Reads the frozen values itself."""
    torch.set_num_threads(threads)
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    started = time.time()
    report = rounded(model_report(load(Path(checkpoint)), load_thresholds(Path("thresholds.yaml")), frozen["scratch_much_less_ratio"], frozen["random_controls_per_subspace"]), 8)
    report.update(checkpoint_sha256=file_sha256(Path(checkpoint)), git_commit=git_commit(), seconds=round(time.time() - started, 1))
    Path(target).write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    return model_id, report["seconds"]


def main(config_path: str, workers: str = "1") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"]) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    thresholds = load_thresholds(Path("thresholds.yaml"))
    specs = build_specs(cfg)
    task, arch = cfg["defaults"]["task"], cfg["defaults"]["arch"]
    checkpoints = {f"{task}-{arch}-{variant}-s{seed}": Path(cfg["base_dir"]) / "models" / f"{task}-{arch}-{variant}-s{seed}.pt" for variant in ("fixed", "sampled") for seed in cfg["seeds"]}
    checkpoints.update({spec.id: Path(cfg["output_dir"]) / "models" / f"{spec.id}.pt" for spec in specs})
    accuracy = {}
    for folder in (cfg["base_dir"], cfg["output_dir"]):
        manifest = Path(folder) / "train_manifest.json"
        if manifest.exists():
            accuracy.update({k: v["accuracy_by_passes"] for k, v in json.loads(manifest.read_text(encoding="utf-8"))["models"].items()})
    ready = {model_id: checkpoint for model_id, checkpoint in checkpoints.items() if checkpoint.exists()}
    log(f"{len(ready)} of {len(checkpoints)} models have a checkpoint; missing: {', '.join(sorted(set(checkpoints) - set(ready))) or 'none'}")
    todo = [model_id for model_id in ready if not (out_dir / f"{model_id}.json").exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(analyse_one, model_id, str(ready[model_id]), str(out_dir / f"{model_id}.json"), cfg.get("threads_per_worker", 2)) for model_id in todo]
            for job in as_completed(jobs):
                model_id, seconds = job.result()
                log(f"{model_id}: {seconds:.0f}s")
    reports = {model_id: json.loads((out_dir / f"{model_id}.json").read_text(encoding="utf-8")) for model_id in ready}
    summary = json.loads(json.dumps(rounded(summarise(reports, accuracy), 8)))
    summary.update(settings={k: list(v) if isinstance(v, tuple) else v for k, v in SETTINGS.items()}, thresholds=dataclasses.asdict(thresholds), frozen=frozen)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary), encoding="utf-8", newline="\n")
    log(f"{len(reports)} models: {out_dir / 'tables.md'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
