"""Phase 1 battery: run every probe on every trained toy model and record it next to the task's ground truth.

    uv run python -m loopmem.runs.toy_battery configs/phase1_toy_battery.yaml [model-id ...] [--sections=a,b]

One JSON per model under ``<output_dir>/battery/``. A model whose JSON exists is skipped unless it is named on the
command line. With ``--sections`` only those sections are recomputed, inside the existing files, and the file records
that they were redone and at which commit. Nothing here classifies trajectories: that needs thresholds, which are fitted afterwards from the same
models (``loopmem.runs.toy_thresholds``).

Sections (each a function returning a JSON-able dict):

- ``trajectory``: per-pass metrics of section 5 of the brief, reference labels from the long float64 run.
- ``jacobian``: full spectrum of the full-sequence and one-position pass maps; Arnoldi against dense; the measured
  perturbation ratio against the value the Jacobian predicts.
- ``content``: linear probes for the task's intermediate values, pass by pass, against when each value can exist.
- ``pass_index``: linear probe for which pass a state came from.
- ``swap``: transplant state between prompts or passes and compare the output with the exactly computed prediction.
- ``clear``: remove a subspace's content and watch whether, and when, it is rewritten.
- ``scratch``: the four-condition test on candidate subspaces and matched random controls.
- ``message``: (msg only) how much the next pass needs the message at all.
- ``lenses``: coda lens against logit lens.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.interventions.memory_tests import clear_test, latch_test, output_effect, scratch_conditions, subspace_edit, swap_test
from loopmem.interventions.subspace import captured_variance, matched_random_subspace, orthonormalise
from loopmem.jacobian.dense import dense_jacobian, spectrum, spectrum_summary
from loopmem.jacobian.operator import jacobian_operator, leading_eigenvalues
from loopmem.metrics.perturbation import perturbation_ratio
from loopmem.metrics.trajectory import kl_consecutive, recurrence, relative_step, update_cosine
from loopmem.probes.linear import fit_probe, mlp_probe_selectivity, probe_selectivity
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.toy.analysis import Loaded, collect_states, generator, load, reference_run, window_run
from loopmem.toy.loops import bind
from loopmem.toy.tasks import IGNORE


def rounded(x, digits: int = 6):
    """Nested lists/dicts of plain floats, rounded, for compact JSON."""
    if isinstance(x, dict):
        return {str(k): rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, digits) for v in x]
    if isinstance(x, (torch.Tensor, np.ndarray)):
        return rounded(x.tolist(), digits)
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{digits}g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, complex):
        return [rounded(x.real, digits), rounded(x.imag, digits)]
    return x


def analysis_passes(loaded: Loaded) -> int:
    """How many passes the probing sections look at: the trained range."""
    spec = loaded.spec
    return spec.n_max if spec.variant == "sampled" else spec.n_fixed


def scored_positions(loaded: Loaded) -> list[int]:
    task = loaded.task
    if loaded.spec.task == "ptr":
        return list(range(task.n_nodes, task.seq_len))
    if loaded.spec.task.startswith("cnt"):
        return [task.seq_len - 1]
    return list(range(task.seq_len))


# --- trajectory ---------------------------------------------------------------------------------------------------


@torch.no_grad()
def section_trajectory(loaded: Loaded, cfg: dict) -> dict:
    c = cfg["trajectory"]
    task = loaded.task
    batch = task.sample(c["n_prompts"], generator(c["seed"]))
    labels, periods = reference_run(loaded, batch, c["seed"])
    loop, states, _ = window_run(loaded, batch, c["seed"], c["window_passes"])
    step, turn = relative_step(states), update_cosine(states)  # [steps, prompts, positions]
    quantile = lambda x, q: torch.quantile(x.flatten(1).double(), q, dim=1)
    logits = torch.stack([loop.readout(s) for s in states])
    targets = task.targets(batch, analysis_passes(loaded))
    scored = targets != IGNORE
    kl = kl_consecutive(torch.log_softmax(logits.double(), dim=-1))[:, scored] if scored.any() else None
    rec = recurrence(states, max_lag=8)[-1]  # at the last pass: [prompts, positions, 8]
    positions = scored_positions(loaded)
    pick = [p for p in c["report_passes"] if p <= c["window_passes"]]
    index = lambda p: p - loop.first_pass - 1  # row of ``step`` holding the step that ends at pass p
    count = lambda values: {str(k): int(v) for k, v in zip(*np.unique(values.astype(str), return_counts=True))}
    return {
        "n_trajectories": int(labels.size),
        "reference_labels": count(labels),
        "reference_labels_scored_positions": count(labels[:, positions]),
        "reference_periods": count(periods[labels == "cyclic"]) if (labels == "cyclic").any() else {},
        "passes": pick,
        "relative_step_median": [float(quantile(step, 0.5)[index(p)]) for p in pick if index(p) >= 0],
        "relative_step_p90": [float(quantile(step, 0.9)[index(p)]) for p in pick if index(p) >= 0],
        "relative_step_max": [float(step.flatten(1).max(dim=1).values[index(p)]) for p in pick if index(p) >= 0],
        "update_cosine_median": [float(quantile(turn, 0.5)[index(p) - 1]) for p in pick if index(p) >= 1],
        "decoded_kl_median": None if kl is None else [float(kl.median(dim=1).values[index(p)]) for p in pick if index(p) >= 0],
        "recurrence_at_last_pass_median": rec.flatten(0, 1).median(dim=0).values.tolist(),
    }


# --- Jacobian and perturbation ------------------------------------------------------------------------------------


def _match_error(a: np.ndarray, b: np.ndarray) -> float:
    """Largest distance from each value in ``a`` to its nearest value in ``b``."""
    return float(np.abs(a[:, None] - b[None, :]).min(axis=1).max())


def section_jacobian(loaded: Loaded, cfg: dict) -> dict:
    c = cfg["jacobian"]
    task, model = loaded.task, loaded.model64
    batch = task.sample(1, generator(c["seed"]))
    loop = bind(model, batch.fields, seed=c["seed"])
    position = scored_positions(loaded)[-1]
    # what this prompt's trajectory does in the long run, so a spectrum can be read against it
    labels, periods = reference_run(loaded, batch, c["seed"])
    count = lambda values: {str(k): int(v) for k, v in zip(*np.unique(values.astype(str), return_counts=True))}
    out = {
        "position": position,
        "reference_labels_this_prompt": count(labels),
        "reference_label_at_position": str(labels[0, position]),
        "reference_period_at_position": int(periods[0, position]),
        "operating_points": {},
    }
    with torch.no_grad():
        states = loop.run(max(c["at_passes"]))
        steps = relative_step(states)  # [steps, 1, positions]
    for k in c["at_passes"]:
        if k < max(loop.first_pass, 1):
            continue
        state = loop.state_after(states, k)
        full = dense_jacobian(loop.step, state)
        values = spectrum(full)
        row = k - loop.first_pass - 1  # the step that ends at pass k
        entry = {
            "relative_step_into_this_pass": None if row < 0 else {"largest": float(steps[row].max()), "at_position": float(steps[row, 0, position])},
            "full_sequence": {
                "dim": int(full.shape[0]),
                **spectrum_summary(values),
                "leading": values[:8],
                "frobenius": float(torch.linalg.matrix_norm(full)),
                "largest_singular_value": float(torch.linalg.matrix_norm(full, ord=2)),
            }
        }
        if k in c["arnoldi_at_passes"]:
            arnoldi = leading_eigenvalues(jacobian_operator(loop.step, state), k=c["arnoldi_k"], tol=1e-9, ncv=c["arnoldi_ncv"])
            entry["full_sequence"]["arnoldi_max_error"] = _match_error(arnoldi, values)
        one = dense_jacobian(loop.position_map(state, position), state[0, position])
        entry["one_position"] = {"dim": int(one.shape[0]), **spectrum_summary(spectrum(one)), "leading": spectrum(one)[:8]}

        # perturbation ratio: measured, and what the Jacobian says it must be for a small perturbation whose size at
        # each position is a fixed share of that position's state norm
        dim = state.shape[-1]
        weights = state[0].pow(2).sum(-1) / state[0].pow(2).sum()
        blocks = full.reshape(full.shape[0], state.shape[1], dim).pow(2).sum(dim=(0, 2))  # squared norm of each position's columns
        entry["perturbation"] = {"predicted_rms_ratio": float((weights * blocks / dim).sum().sqrt()), "measured_rms_ratio": {}}
        with torch.no_grad():
            for eps in c["rel_eps"]:
                ratios = perturbation_ratio(loop.step, state, eps, c["n_samples"], generator(c["seed"] + 7))
                entry["perturbation"]["measured_rms_ratio"][str(eps)] = float(ratios.pow(2).mean().sqrt())
        out["operating_points"][k] = entry

    # the product of the Jacobians over the last ``period`` passes: what decides the stability of a cycle
    period = c.get("cycle_period")
    if period and loaded.spec.task == "cnt_mod":
        last = max(c["at_passes"])
        product = torch.eye(states.shape[2] * states.shape[3], dtype=torch.float64)
        for k in range(last - period, last):
            product = dense_jacobian(loop.step, loop.state_after(states, k)) @ product
        values = spectrum(product)
        out["cycle_product"] = {"period": period, "from_pass": last - period, **spectrum_summary(values), "leading": values[:8]}
    return out


# --- content probes -----------------------------------------------------------------------------------------------


def _split(n_prompts: int, n_fit: int) -> tuple[slice, slice]:
    return slice(0, n_fit), slice(n_fit, n_prompts)


def _probe(x_fit, y_fit, x_test, y_test, n_classes: int, seed: int) -> dict:
    result = probe_selectivity(x_fit.double(), y_fit, x_test.double(), y_test, n_classes, generator(seed))
    return {k: result[k] for k in ("accuracy", "control_accuracy", "selectivity")}


def _halves(loaded: Loaded, states: torch.Tensor) -> dict:
    """Views of the state to probe: the whole state, and for msg each block sum on its own."""
    if loaded.spec.arch != "msg":
        return {"state": states}
    d = loaded.model.cfg.d_model
    return {"state": states, "b2": states[..., :d], "b3": states[..., d:]}


def reach_per_pass(loaded: Loaded) -> int:
    """How many positions information can travel in one pass under local attention: its number of attention layers."""
    cfg = loaded.model.cfg
    return cfg.n_core if cfg.core_attention == "all" else 1


@torch.no_grad()
def _states_for_probing(loaded: Loaded, n_prompts: int, seed: int, n: int):
    """``(batch, states, first_pass, prelude_output)``. For the untied baseline the "passes" are its pseudo-passes:
    state 0 is the residual stream after the prelude, state k the stream after the k-th group of core-sized layers."""
    if loaded.spec.arch != "untied":
        batch, states, first_pass = collect_states(loaded, n_prompts, seed, n)
        return batch, states, first_pass, loaded.model.encode(batch.fields)
    batch = loaded.task.sample(n_prompts, generator(seed))
    states = loaded.model(batch.fields).states
    return batch, states, 0, states[0]


@torch.no_grad()
def section_content(loaded: Loaded, cfg: dict) -> dict:
    c = cfg["probes"]
    task, name = loaded.task, loaded.spec.task
    n = analysis_passes(loaded)
    batch, states, first_pass, context = _states_for_probing(loaded, c["n_prompts"], c["seed"], n)
    fit, test = _split(c["n_prompts"], c["n_fit"])
    out = {"first_pass": first_pass, "passes": list(range(first_pass, n + 1)), "variables": {}}

    def probe_rows(x: torch.Tensor, y: torch.Tensor, keep: torch.Tensor, n_classes: int, nonlinear: bool = False) -> dict | None:
        """``x`` [prompts, rows, dim], ``y``/``keep`` [prompts, rows]: fit on fit prompts, test on test prompts.

        With ``nonlinear`` the result also carries the same three numbers for a one-hidden-layer probe, under ``mlp``.
        """
        if int(keep[fit].sum()) < 50 * n_classes or int(keep[test].sum()) < 10 * n_classes:
            return None
        rows = (x[fit][keep[fit]], y[fit][keep[fit]], x[test][keep[test]], y[test][keep[test]])
        result = _probe(*rows, n_classes, c["seed"])
        if nonlinear:
            result["mlp"] = mlp_probe_selectivity(*rows, n_classes, generator(c["seed"]), seed=c["seed"])
        return result

    if name == "ptr":
        q = slice(task.n_nodes, task.seq_len)
        hops, chain = batch.truth["hops"], batch.truth["chain"]
        variables = {f"node_after_{j}_hops": (chain[..., j], hops >= j, task.n_nodes) for j in range(task.max_hops + 1)}
        variables["hop_count"] = (hops - 1, torch.ones_like(hops, dtype=torch.bool), task.max_hops)
        variables["answer"] = (batch.targets[:, q], torch.ones_like(hops, dtype=torch.bool), task.n_nodes)
        for var, (y, keep, n_classes) in variables.items():
            entry = {"prelude_output": probe_rows(context[:, q], y, keep, n_classes, nonlinear=True)}
            for view, s in _halves(loaded, states).items():
                entry[view] = [probe_rows(s[i][:, q], y, keep, n_classes, nonlinear=view == "state") for i in range(s.shape[0])]
            out["variables"][var] = entry
        return out

    if name in ("par", "add"):
        # one binary variable per position; a position's value can exist after pass k only if the positions it
        # depends on are within reach, which grows by ``reach`` positions per pass
        reach = reach_per_pass(loaded)
        if name == "par":
            y, need = batch.targets, torch.arange(task.seq_len).expand_as(batch.targets)
            label = "prefix_parity"
        else:
            y, need = batch.truth["carry_in"], batch.truth["carry_depth"]
            label = "carry_in"
        out["reach_per_pass"] = reach
        entry = {"by_pass": []}
        for i in range(states.shape[0]):
            k = out["passes"][i]
            x = states[i]
            probe = fit_probe(x[fit].flatten(0, 1).double(), y[fit].flatten(), 2)
            shuffled = y[fit].flatten()[torch.randperm(y[fit].numel(), generator=generator(c["seed"]))]
            control = fit_probe(x[fit].flatten(0, 1).double(), shuffled, 2)
            right = probe.predict(x[test].double()) == y[test]
            control_right = control.predict(x[test].double()) == y[test]
            within = need[test] <= reach * k
            if loaded.spec.arch == "iter" and k == 0:
                within = torch.zeros_like(within)  # the noise state that precedes the first pass holds nothing
            row = {"pass": k}
            for group, mask in (("can_exist", within), ("cannot_exist_yet", ~within)):
                if mask.any():
                    row[group] = {
                        "n": int(mask.sum()),
                        "accuracy": float(right[mask].float().mean()),
                        "control_accuracy": float(control_right[mask].float().mean()),
                        "base_rate": float(max(y[test][mask].float().mean(), 1 - y[test][mask].float().mean())),
                    }
            row["accuracy_by_need"] = {
                int(d): float(right[need[test] == d].float().mean()) for d in need[test].unique().tolist()
            }
            entry["by_pass"].append(row)
        out["variables"][label] = entry
        return out

    # pass counter: is the count, or the phase the target asks for, linearly readable from the state?
    position = task.seq_len - 1
    start = batch.truth["start"]
    passes = out["passes"]
    x = torch.cat([states[i][:, position] for i in range(states.shape[0])], dim=0)  # [states * prompts, dim]
    which = torch.cat([torch.full((c["n_prompts"],), k) for k in passes])
    is_fit = torch.cat([torch.arange(c["n_prompts"]) < c["n_fit"]] * len(passes))
    variables = {"pass_count": (which - passes[0], len(passes))}
    if name == "cnt_mod":
        variables["pass_count_mod"] = (which % task.modulus, task.modulus)
        variables["phase"] = ((start.repeat(len(passes)) + which) % task.modulus, task.modulus)
    else:
        variables["total"] = (start.repeat(len(passes)) + which, task.modulus + n + 1)
    real = which >= 1  # leave out the noise state that precedes the first pass in iter
    for var, (y, n_classes) in variables.items():
        out["variables"][var] = _probe(x[is_fit & real], y[is_fit & real], x[~is_fit & real], y[~is_fit & real], n_classes, c["seed"])
    return out


@torch.no_grad()
def section_pass_index(loaded: Loaded, cfg: dict) -> dict:
    """Which pass did this state come from? Fitted on some prompts, scored on others, at the scored positions."""
    c = cfg["probes"]
    n = analysis_passes(loaded)
    _, states, first_pass = collect_states(loaded, c["n_prompts_pass_probe"], c["seed"] + 1, n)
    positions = scored_positions(loaded)
    real = [i for i in range(states.shape[0]) if first_pass + i >= 1]
    n_fit = c["n_prompts_pass_probe"] * 4 // 5
    x = torch.stack([states[i][:, positions] for i in real])  # [passes, prompts, positions, dim]
    y = torch.arange(len(real))[:, None, None].expand(x.shape[:3])
    x_fit, y_fit = x[:, :n_fit].flatten(0, 2), y[:, :n_fit].flatten()
    x_test, y_test = x[:, n_fit:].flatten(0, 2), y[:, n_fit:].flatten()
    result = probe_selectivity(x_fit.double(), y_fit, x_test.double(), y_test, len(real), generator(c["seed"]))
    predicted = result["probe"].predict(x_test.double())
    confusion = torch.zeros(len(real), len(real), dtype=torch.long)
    for truth, guess in zip(y_test.tolist(), predicted.tolist()):
        confusion[truth, guess] += 1
    recall = confusion.diagonal().double() / confusion.sum(dim=1).clamp_min(1)
    return {
        "passes": [first_pass + i for i in real],
        "accuracy": result["accuracy"],
        "control_accuracy": result["control_accuracy"],
        "selectivity": result["selectivity"],
        "recall_by_pass": recall.tolist(),
        "confusion": confusion.tolist(),
    }


# --- swap ---------------------------------------------------------------------------------------------------------


def _overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Shared share of two subspaces of equal dimension: 1 if they are the same subspace, 0 if orthogonal."""
    return float((a.double() @ b.double().T).pow(2).sum() / a.shape[0])


def _random_controls(states_at: torch.Tensor, basis: torch.Tensor, n: int, seed: int) -> tuple[list[torch.Tensor], dict]:
    """``n`` random subspaces with the dimension and captured variance of ``basis``, under the states' covariance.

    Also returns how much of the states' total variance the candidate captures and how much the controls overlap it.
    A candidate that holds a large share of the variance cannot have a matched control that is far from it: the
    control then removes much of the same content, and "beats the control" stops being a test of specificity.
    """
    cov = torch.cov(states_at.flatten(0, -2).double().T)
    controls = [matched_random_subspace(cov, basis.double(), generator(seed + i)).to(basis.dtype) for i in range(n)]
    info = {
        "candidate_dim": int(basis.shape[0]),
        "candidate_variance_share": float(captured_variance(cov, basis.double()) / torch.trace(cov)),
        "control_overlap_with_candidate_mean": float(np.mean([_overlap(b, basis) for b in controls])),
        "chance_overlap": basis.shape[0] / basis.shape[1],
    }
    return controls, info


@torch.no_grad()
def _pointer_swap(loaded: Loaded, cfg: dict) -> dict:
    """Swap state between two prompts at the query positions and compare with the exactly computed prediction.

    Both prompts have the same hop count h at every query. Whatever the model's schedule, if the swapped content is
    "the node after j hops" and the remaining passes carry it on for the remaining h - j hops, the receiver must end
    at the node h - j hops from the donor's node j along the *receiver's* table. That is one exactly computable
    answer per j; the share of outputs matching each is reported (indexed by r = h - j, the hops still to go).

    Two kinds of swap: the whole state, and for every link j the subspace a linear probe for "node after j hops"
    reads. A model that refreshes every link at every pass (a pipeline) lets a swapped link through to the output
    only when exactly h - j passes remain; a model that holds one moving pointer follows the donor from any pass.
    """
    c = cfg["swap"]
    task, model = loaded.task, loaded.model
    n = analysis_passes(loaded)
    queries = list(range(task.n_nodes, task.seq_len))
    out = {}
    for h in c["hops"]:
        if h > task.max_hops:
            continue
        batch = task.sample(c["n_prompts"], generator(c["seed"] + h), hops=h)
        loop = bind(model, batch.fields, seed=c["seed"])
        clean = loop.run(n)
        donors = torch.arange(c["n_prompts"]).roll(1)
        perm, chain = batch.truth["perm"], batch.truth["chain"]
        own, donor_answer = batch.targets[:, queries], batch.targets[donors][:, queries]

        def follow(node: torch.Tensor, steps: int) -> torch.Tensor:
            for _ in range(steps):
                node = perm.gather(1, node)  # the receiver's table
            return node

        predicted = {r: follow(chain[donors][..., h - r], r) for r in range(h + 1)}
        answers = lambda basis, k: swap_test(loop, basis, donors, k, n, positions=queries)["logits"].argmax(-1)[:, queries]
        share = lambda answer, target: float((answer == target).float().mean())
        clean_right = share(loop.readout(clean[-1]).argmax(-1)[:, queries], own)
        identity = torch.eye(clean.shape[-1], dtype=clean.dtype)
        per_pass = {}
        for k in range(max(loop.first_pass, 1), n):
            remaining = n - k
            at_k = loop.state_after(clean, k)[:, queries]
            whole = answers(identity, k)
            entry = {
                "passes_remaining": remaining,
                "whole_state": {
                    "receiver_own_answer": share(whole, own),
                    "donor_own_answer": share(whole, donor_answer),
                    "predicted_by_hops_remaining": {r: share(whole, predicted[r]) for r in predicted},
                },
                "links": {},
            }
            bases = {}
            for j in range(h + 1):
                probe = fit_probe(at_k.flatten(0, 1).double(), chain[..., j].flatten(), task.n_nodes)
                bases[j] = probe.subspace().to(clean.dtype)
                answer = answers(bases[j], k)
                entry["links"][j] = {
                    "probe_fit_accuracy": probe.accuracy(at_k.flatten(0, 1).double(), chain[..., j].flatten()),
                    "dim": int(bases[j].shape[0]),
                    "receiver_own_answer": share(answer, own),
                    "matches_prediction_for_this_link": share(answer, predicted[h - j]),
                }
            # every link's directions together: does the linearly readable part of the chain carry what the whole
            # state carries?
            union = orthonormalise(torch.cat([b.double() for b in bases.values()])).to(clean.dtype)
            together = answers(union, k)
            entry["all_links_together"] = {
                "dim": int(union.shape[0]),
                "receiver_own_answer": share(together, own),
                "predicted_by_hops_remaining": {r: share(together, predicted[r]) for r in predicted},
            }
            # controls matched to the link that a pipeline would let through with this many passes left; if no link
            # is that close to the output, to the last link
            link = h - remaining if 0 <= h - remaining <= h else h
            controls, control_info = _random_controls(at_k, bases[link], c["n_controls"], c["seed"] + 100 * k)
            control_answers = [answers(b, k) for b in controls]
            kept = [share(a, own) for a in control_answers]
            entry["random_subspace"] = {
                "matched_to_link": link,
                "receiver_own_answer_mean": float(np.mean(kept)),
                "receiver_own_answer_min": float(np.min(kept)),
                "matches_prediction_for_that_link_mean": float(np.mean([share(a, predicted[h - link]) for a in control_answers])),
                **control_info,
            }
            per_pass[k] = entry
        out[f"hops={h}"] = {"clean_accuracy": clean_right, "swap_after_pass": per_pass}
    return out


@torch.no_grad()
def _counter_swap(loaded: Loaded, cfg: dict) -> dict:
    """Give a later pass the state of an earlier pass (same prompt), or another prompt's state (same pass).

    Time shift: pass k+1 reads the state of pass j, the run continues to n passes. If the state carries the count,
    the output must be the target for j + (n - k) passes. Prompt swap: the target mixes the receiver's start with
    the passes run; if the state carries the running total, the donor's start comes along with it; if it carries
    only the count, the receiver's start (re-read from the input) is used.
    """
    c = cfg["swap"]
    task, model = loaded.task, loaded.model
    n = loaded.spec.n_max
    batch = task.sample(c["n_prompts"], generator(c["seed"]))
    loop = bind(model, batch.fields, seed=c["seed"])
    clean = loop.run(n)
    start = batch.truth["start"]
    position = task.seq_len - 1

    def target(start_value: torch.Tensor, passes: int) -> torch.Tensor:
        return (start_value + passes) % task.modulus if task.cyclic else start_value + passes

    answer = lambda states: loop.readout(states[-1]).argmax(-1)[:, position]
    out = {"clean_accuracy": float((answer(clean) == target(start, n)).float().mean()), "time_shift": {}, "prompt_swap": {}}
    first = max(loop.first_pass, 1)
    for k, j in c["counter_shifts"]:
        if not (first <= j <= n and first <= k < n):
            continue
        donor_state = loop.state_after(clean, j)
        got = answer(loop.run(n, edits={k: lambda s, d=donor_state: d}))
        out["time_shift"][f"pass{k + 1}_reads_state_of_pass{j}"] = {
            "matches_shifted_count": float((got == target(start, j + n - k)).float().mean()),
            "matches_unshifted_count": float((got == target(start, n)).float().mean()),
        }
    donors = torch.arange(c["n_prompts"]).roll(1)
    differ = start != start[donors]
    for k in c["counter_swap_passes"]:
        if not first <= k < n:
            continue
        got = swap_test(loop, torch.eye(clean.shape[-1], dtype=clean.dtype), donors, k, n)["logits"].argmax(-1)[:, position]
        out["prompt_swap"][f"after_pass{k}"] = {
            "matches_donor_start": float((got == target(start[donors], n))[differ].float().mean()),
            "matches_receiver_start": float((got == target(start, n))[differ].float().mean()),
        }
    return out


def section_swap(loaded: Loaded, cfg: dict) -> dict | None:
    if loaded.spec.task == "ptr":
        return _pointer_swap(loaded, cfg)
    if loaded.spec.task.startswith("cnt"):
        return _counter_swap(loaded, cfg)
    return None


# --- clear --------------------------------------------------------------------------------------------------------


def _linear_directions(x_fit, y_fit, x_test, y_test, max_dim: int, margin: float = 0.02) -> torch.Tensor:
    """Directions a linear probe can read a binary variable from, found one at a time.

    Fit a probe, take its direction, project it out of the data, and repeat until a fresh probe is within ``margin``
    of the base rate on held-out data (iterative null-space projection). Returns an orthonormal basis ``[k, dim]``.
    """
    mean = x_fit.mean(dim=0)
    fit, test = x_fit - mean, x_test - mean
    base_rate = float(max(y_test.float().mean(), 1 - y_test.float().mean()))
    found: list[torch.Tensor] = []
    for _ in range(max_dim):
        probe = fit_probe(fit, y_fit, 2)
        if probe.accuracy(test, y_test) < base_rate + margin:
            break
        direction = probe.subspace()[0]
        for earlier in found:  # numerical hygiene: the data no longer varies along earlier directions
            direction = direction - (direction @ earlier) * earlier
        direction = direction / torch.linalg.vector_norm(direction)
        found.append(direction)
        fit = fit - (fit @ direction)[:, None] * direction
        test = test - (test @ direction)[:, None] * direction
    return torch.stack(found)


@torch.no_grad()
def section_clear(loaded: Loaded, cfg: dict) -> dict | None:
    """Remove content after the computation has finished and watch whether, and when, it is rewritten.

    ``par`` and ``add`` only, because there the answer is known exactly. Information travels ``reach`` positions per
    pass and no faster, so:

    - if the *whole state* is replaced by its mean at every position, a position whose value depends on ``need``
      earlier positions can be right again only once ``reach * passes_since >= need``: a wave of rewriting that
      repeats the original computation (the content was nowhere else: stored);
    - if the whole state is replaced at *one* position, its left neighbours still hold what it needs and one pass
      suffices (recomputed from stored neighbours);
    - removing only the *directions a linear probe reads*, at every position, sits in between and shows how much of
      the content a linear ablation actually removes.
    """
    name = loaded.spec.task
    if name not in ("par", "add"):
        return None
    c = cfg["clear"]
    task, model = loaded.task, loaded.model
    reach = reach_per_pass(loaded)
    k = analysis_passes(loaded)  # clear after the last trained pass, when everything has been computed
    extra = c["follow_passes"]
    batch = task.sample(c["n_prompts"], generator(c["seed"]))
    loop = bind(model, batch.fields, seed=c["seed"])
    clean = loop.run(k + extra)
    at_k = loop.state_after(clean, k)
    y = batch.targets if name == "par" else batch.truth["carry_in"]
    need = torch.arange(task.seq_len).expand_as(y) if name == "par" else batch.truth["carry_depth"]
    half = c["n_prompts"] // 2
    fit_rows, test_rows = slice(0, half), slice(half, None)
    flat = lambda x: x.flatten(0, 1).double()
    probe = fit_probe(flat(at_k[fit_rows]), y[fit_rows].flatten(), 2)
    one_direction = probe.subspace().to(at_k.dtype)
    every_direction = _linear_directions(
        flat(at_k[fit_rows]), y[fit_rows].flatten(), flat(at_k[test_rows]), y[test_rows].flatten(), c["max_dim"]
    ).to(at_k.dtype)
    mean = at_k.mean(dim=(0, 1), keepdim=True)
    last = task.seq_len - 1

    def only_last_position(state: torch.Tensor) -> torch.Tensor:
        out = state.clone()
        out[:, last] = mean[:, 0]
        return out

    edits = {
        "nothing": lambda state: state,  # the clean run, for models whose accuracy changes past their trained count
        "probe_direction_everywhere": subspace_edit(one_direction, mean),
        "all_linear_directions_everywhere": subspace_edit(every_direction, mean),
        "whole_state_everywhere": lambda state: mean.expand_as(state).clone(),
        "whole_state_last_position": only_last_position,
    }
    controls, control_info = _random_controls(at_k, every_direction, c["n_controls"], c["seed"])

    def follow(states: torch.Tensor) -> dict:
        rows = {}
        for j in range(1, extra + 1):
            state = loop.state_after(states, k + j)
            right = (loop.readout(state).argmax(-1) == batch.targets)[test_rows]
            read = probe.predict(state[test_rows].double()) == y[test_rows]
            within = need[test_rows] <= reach * j
            rows[j] = {
                "output_accuracy_within_reach": float(right[within].float().mean()) if within.any() else None,
                "output_accuracy_beyond_reach": float(right[~within].float().mean()) if (~within).any() else None,
                "probe_accuracy_within_reach": float(read[within].float().mean()) if within.any() else None,
                "probe_accuracy_beyond_reach": float(read[~within].float().mean()) if (~within).any() else None,
                "output_accuracy_last_position": float(right[:, last].float().mean()),
            }
        return rows

    out = {
        "cleared_after_pass": k,
        "reach_per_pass": reach,
        "probe_accuracy_before": float((probe.predict(at_k[test_rows].double()) == y[test_rows]).float().mean()),
        "linear_directions_found": int(every_direction.shape[0]),
        "random_control": control_info,
        "interventions": {label: follow(loop.run(k + extra, edits={k: edit})) for label, edit in edits.items()},
    }
    random_rows = [follow(loop.run(k + extra, edits={k: subspace_edit(b, mean)})) for b in controls]
    out["interventions"]["random_subspace_everywhere"] = {
        j: {
            key: (None if random_rows[0][j][key] is None else float(np.mean([r[j][key] for r in random_rows])))
            for key in random_rows[0][j]
        }
        for j in random_rows[0]
    }
    for label, basis in (("probe_direction_everywhere", one_direction), ("all_linear_directions_everywhere", every_direction)):
        result = clear_test(loop, basis, mean, k, k + extra)
        out[f"persistence_{label}"] = {"inside_subspace": result["persistence"].tolist(), "anywhere": result["persistence_anywhere"].tolist()}
    out["latch_probe_direction"] = latch_test(loop, one_direction, mean, k)
    return out


# --- scratch conditions -------------------------------------------------------------------------------------------


@torch.no_grad()
def scratch_setup(loaded: Loaded, cfg: dict) -> dict:
    """What the scratch-subspace test of the pointer task is run on: the prompts, the unedited run, the per-pass
    means (the donors of mean ablation), the input state of condition 1, the candidate subspaces (not yet
    orthonormalised) and the covariance of the states pooled over the passes, which the controls of Phase 1 were
    matched on. Shared by ``section_scratch`` and by the re-check with controls of the right size
    (``loopmem.runs.toy_scratch_controls``), so that both test the same candidates on the same prompts."""
    c = cfg["scratch"]
    task, model = loaded.task, loaded.model
    n = analysis_passes(loaded)
    queries = list(range(task.n_nodes, task.seq_len))
    batch = task.sample(c["n_prompts"], generator(c["seed"]))
    loop = bind(model, batch.fields, seed=c["seed"])
    clean = loop.run(n)
    means = clean[:, :, queries].mean(dim=(1, 2), keepdim=True)
    context = model.encode(batch.fields)
    d = model.cfg.d_model
    is_msg = loaded.spec.arch == "msg"
    # Condition 1 compares against what the input layers put into the state's coordinates. For msg that is the
    # prelude output (the block sums live in its space). For iter the prelude output enters through the adapter and
    # has no coordinates in common with the state; the state that enters the first pass is the noise start, so the
    # literal reading of the brief ("low variance in h_0") is uninformative there and is reported as such.
    input_state = torch.cat([context, context], dim=-1) if is_msg else clean[0]
    scored = torch.zeros(batch.targets.shape, dtype=torch.bool)
    scored[:, queries] = True
    last = clean[-1][:, queries].flatten(0, 1).double()
    middle = loop.state_after(clean, max(loop.first_pass, 1))[:, queries].flatten(0, 1).double()

    candidates = {}
    answer_probe = fit_probe(last, batch.targets[:, queries].flatten(), task.n_nodes)
    candidates["answer_at_last_pass"] = answer_probe.subspace()
    hops_probe = fit_probe(middle, (batch.truth["hops"] - 1).flatten(), task.max_hops)
    candidates["hop_count"] = hops_probe.subspace()
    for j in range(1, task.max_hops):  # the links before the last: needed by the next pass, not by the output
        at_j = loop.state_after(clean, min(max(j, loop.first_pass), n))[:, queries]
        keep = batch.truth["hops"] > j
        if int(keep.sum()) >= 50 * task.n_nodes:
            candidates[f"node_after_{j}_hops"] = fit_probe(at_j[keep].double(), batch.truth["chain"][..., j][keep], task.n_nodes).subspace()
    centred = middle - middle.mean(0)
    candidates["top_principal_directions"] = torch.linalg.svd(centred, full_matrices=False)[2][: c["pca_dim"]]
    input_centred = input_state[:, queries].flatten(0, 1).double()
    input_centred = input_centred - input_centred.mean(0)
    candidates["input_principal_directions"] = torch.linalg.svd(input_centred, full_matrices=False)[2][: c["pca_dim"]]
    if is_msg:
        eye = torch.eye(d, dtype=torch.float64)
        candidates["antisymmetric_b2_minus_b3"] = torch.cat([eye, -eye], dim=1) / 2**0.5
        candidates["symmetric_b2_plus_b3"] = torch.cat([eye, eye], dim=1) / 2**0.5

    real_states = clean[1 - loop.first_pass :]  # every state a pass produced; leaves out the noise state of iter
    cov = torch.cov(real_states[:, :, queries].flatten(0, 2).double().T)
    return {
        "loop": loop, "clean": clean, "means": means, "input_state": input_state, "scored": scored, "queries": queries, "passes": n,
        "candidates": candidates, "covariance": cov, "real_states": real_states,
    }  # fmt: skip


@torch.no_grad()
def section_scratch(loaded: Loaded, cfg: dict) -> dict | None:
    """The four conditions on candidate subspaces at the query positions of the pointer task, with random controls.

    Status known in advance: the subspace a probe for the final answer reads is read by the output layers (it fails
    condition 4); for msg the antisymmetric subspace {(v, -v)} cannot be read by the output layers at all, which take
    b2 + b3, so condition 4 holds exactly; the prelude output's own leading directions fail condition 1 by definition.
    """
    if loaded.spec.task != "ptr":
        return None
    c = cfg["scratch"]
    s = scratch_setup(loaded, cfg)
    loop, clean, means, input_state, scored, queries, n = (s[key] for key in ("loop", "clean", "means", "input_state", "scored", "queries", "passes"))
    candidates, cov = s["candidates"], s["covariance"]

    def measure(basis: torch.Tensor) -> dict:
        report = scratch_conditions(
            loop, basis.to(clean.dtype), means, n_passes=n, input_state=input_state, positions=queries, scored=scored
        )
        state_variance = report["state_variance"]
        return {
            "input_variance": report["input_variance"],
            "state_variance_first_passes": state_variance[1 - loop.first_pass : 3 - loop.first_pass],
            "effect_between_max": max(report["effect_between"]),
            "effect_between": report["effect_between"],
            "effect_last": report["effect_last"],
        }

    out = {}
    for label, basis in candidates.items():
        basis = orthonormalise(basis)
        entry = {"dim": int(basis.shape[0]), "captured_variance": float(captured_variance(cov, basis)), **measure(basis)}
        control_bases = [matched_random_subspace(cov, basis, generator(c["seed"] + i)) for i in range(c["n_controls"])]
        controls = [measure(b) for b in control_bases]
        entry["variance_share"] = entry["captured_variance"] / float(torch.trace(cov))
        entry["control_overlap_with_candidate_mean"] = float(np.mean([_overlap(b, basis) for b in control_bases]))
        entry["chance_overlap"] = basis.shape[0] / basis.shape[1]
        entry["random_controls"] = {
            key: {"max": float(max(x[key] for x in controls)), "median": float(np.median([x[key] for x in controls]))}
            for key in ("input_variance", "effect_between_max", "effect_last")
        }
        # every control's own measurements: the verdict (``scratch_verdict``) compares the candidate with each of them
        keep = ("input_variance", "state_variance_first_passes", "effect_between_max", "effect_last")
        entry["random_controls"]["each"] = [{key: x[key] for key in keep} for x in controls]
        entry["beats_every_control"] = {
            "effect_between": entry["effect_between_max"] > entry["random_controls"]["effect_between_max"]["max"],
            "effect_last": entry["effect_last"] > entry["random_controls"]["effect_last"]["max"],
        }
        entry["last_over_between"] = entry["effect_last"] / entry["effect_between_max"] if entry["effect_between_max"] > 0 else None
        out[label] = entry
    return out


# --- message necessity (msg) --------------------------------------------------------------------------------------


@torch.no_grad()
def section_message(loaded: Loaded, cfg: dict) -> dict | None:
    """Replace the whole message one pass reads: by the mean state, by another prompt's state, or by nothing.

    "Nothing" makes the pass a repeat of pass 1, so the run is as if it restarted there.
    """
    if loaded.spec.arch != "msg":
        return None
    c = cfg["message"]
    task, model = loaded.task, loaded.model
    n = analysis_passes(loaded)
    batch = task.sample(c["n_prompts"], generator(c["seed"]))
    loop = bind(model, batch.fields, seed=c["seed"])
    clean = loop.run(n)
    targets = task.targets(batch, n)
    scored = targets != IGNORE
    donors = torch.arange(c["n_prompts"]).roll(1)
    accuracy = lambda state: float((loop.readout(state).argmax(-1) == targets)[scored].float().mean())
    out = {"clean_accuracy": accuracy(clean[-1]), "passes": {}}
    first_state = clean[0]  # S_1: what a pass produces when it reads no message
    for k in range(1, n):
        at_k = loop.state_after(clean, k)
        mean = at_k.mean(dim=0, keepdim=True).expand_as(at_k)
        runs = {
            "mean_message": loop.run(n, edits={k: lambda s, m=mean: m})[-1],
            "other_prompt_message": loop.run(n, edits={k: lambda s: s[donors]})[-1],
        }
        # no message at pass k+1: that pass outputs S_1 again and the remaining n - k - 1 passes continue from it
        state = first_state
        for _ in range(n - k - 1):
            state = loop.step(state)
        runs["no_message"] = state
        clean_logits = loop.readout(clean[-1])
        out["passes"][f"read_by_pass{k + 1}"] = {
            label: {"accuracy": accuracy(state), "kl": output_effect(clean_logits, loop.readout(state), scored)["kl"]}
            for label, state in runs.items()
        }
    return out


# --- lenses -------------------------------------------------------------------------------------------------------


@torch.no_grad()
def section_lenses(loaded: Loaded, cfg: dict) -> dict:
    """Coda lens (the real output layers on each pass's state) against logit lens (unembedding without the coda)."""
    c = cfg["lenses"]
    task, model = loaded.task, loaded.model
    n = analysis_passes(loaded)
    batch = task.sample(c["n_prompts"], generator(c["seed"]))
    loop = bind(model, batch.fields, seed=c["seed"])
    states = loop.run(n)
    d = model.cfg.d_model
    rows = []
    for i, state in enumerate(states):
        k = loop.first_pass + i
        targets = task.targets(batch, k)  # the counter's target depends on the number of passes
        scored = targets != IGNORE
        if k < 1 or not scored.any():
            continue
        coda = loop.readout(state)
        stream = loop.context + state[..., :d] + state[..., d:] if loaded.spec.arch == "msg" else state
        direct = model._unembed(stream)
        rows.append(
            {
                "pass": k,
                "coda_accuracy": float((coda.argmax(-1) == targets)[scored].float().mean()),
                "logit_lens_accuracy": float((direct.argmax(-1) == targets)[scored].float().mean()),
                "top1_agreement": float((coda.argmax(-1) == direct.argmax(-1))[scored].float().mean()),
            }
        )
    return {"by_pass": rows}


SECTIONS = {
    "trajectory": section_trajectory,
    "jacobian": section_jacobian,
    "content": section_content,
    "pass_index": section_pass_index,
    "swap": section_swap,
    "clear": section_clear,
    "scratch": section_scratch,
    "message": section_message,
    "lenses": section_lenses,
}


UNTIED_SECTIONS = ("content",)  # the untied baseline has no loop to intervene on; it is probed layer group by layer group


def run_model_battery(checkpoint: Path, cfg: dict, only_sections: list[str] | None = None, previous: dict | None = None) -> dict:
    """All sections for one model, or only ``only_sections`` written over those of a ``previous`` result."""
    loaded = load(checkpoint)
    result = previous or {"id": loaded.spec.id, "checkpoint_sha256": file_sha256(checkpoint), "sections": {}, "seconds": {}}
    if result["checkpoint_sha256"] != file_sha256(checkpoint):
        raise RuntimeError(f"{loaded.spec.id}: the earlier result was made from a different checkpoint")
    for name, section in SECTIONS.items():
        if name not in cfg["sections"] or (loaded.spec.arch == "untied" and name not in UNTIED_SECTIONS):
            continue
        if only_sections and name not in only_sections:
            continue
        started = time.time()
        result["sections"][name] = rounded(section(loaded, cfg))
        result["seconds"][name] = round(time.time() - started, 1)
    return result


def _one_model(
    model_id: str, entry: dict, cfg: dict, config_path: str, commit: str, target: str, only_sections: list[str] | None = None
) -> tuple[str, float, dict]:
    """Worker: the whole battery for one model, written to its own file; or named sections redone in that file."""
    torch.set_num_threads(cfg.get("threads", 3))
    started = time.time()
    if only_sections:
        previous = json.loads(Path(target).read_text(encoding="utf-8"))
        result = run_model_battery(Path(entry["checkpoint"]), cfg, only_sections, previous)
        redone = {"sections": only_sections, "git_commit": commit, "config_sha256": file_sha256(Path(config_path))}
        result.setdefault("sections_redone", []).append(redone)
    else:
        result = run_model_battery(Path(entry["checkpoint"]), cfg)
        result.update(config=config_path, config_sha256=file_sha256(Path(config_path)), git_commit=commit, solved=entry["solved"])
    Path(target).write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    return model_id, time.time() - started, {k: v for k, v in result["seconds"].items() if not only_sections or k in only_sections}


def main(config_path: str, only: list[str]) -> None:
    """``only``: model ids to (re)run in full; an argument ``--sections=a,b`` instead redoes just those sections in
    the existing files of every model (or of the models named)."""
    only_sections = [name for arg in only if arg.startswith("--sections=") for name in arg.split("=", 1)[1].split(",")]
    only = [arg for arg in only if not arg.startswith("--sections=")]
    unknown = [name for name in only_sections if name not in SECTIONS]
    if unknown:
        raise SystemExit(f"unknown sections: {unknown}")
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    battery_dir = out_dir / "battery"
    battery_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((out_dir / "train_manifest.json").read_text(encoding="utf-8"))
    commit = git_commit()
    jobs = []
    for model_id, entry in manifest["models"].items():
        target = battery_dir / f"{model_id}.json"
        if only and model_id not in only:
            continue
        if only_sections and entry["spec"]["arch"] == "untied" and not set(only_sections) & set(UNTIED_SECTIONS):
            continue
        if only_sections and not target.exists():
            raise SystemExit(f"{target} does not exist: run the full battery for {model_id} first")
        if target.exists() and not only and not only_sections:
            continue
        jobs.append((model_id, entry, cfg, config_path, commit, str(target), only_sections))
    log(f"{len(jobs)} models, {cfg.get('workers', 1)} workers x {cfg.get('threads', 3)} threads")
    with ProcessPoolExecutor(max_workers=cfg.get("workers", 1), mp_context=get_context("spawn")) as pool:
        for future in as_completed([pool.submit(_one_model, *job) for job in jobs]):
            model_id, seconds, by_section = future.result()
            log(f"{model_id}: {seconds:.0f}s  " + " ".join(f"{k}={v}" for k, v in by_section.items()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2:])
