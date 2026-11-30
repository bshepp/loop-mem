"""Stored versus recomputed: the clear, swap and latch tests and the scratch-subspace conditions (LOOPMEM.md section 5).

All functions take a ``PassLoop`` and a subspace as an orthonormal basis ``[k, state_dim]``. An edit always acts on a
state *as the next reader sees it*: the next pass for a state between passes, the output layers for the last state.
Ablation is never to zero: the caller supplies the donor (the dataset-mean state for mean ablation, another sample's
state for resample ablation).

Quantities are aggregated over batch and positions as ratios of root-sum-squares, so a few large positions cannot hide
behind many small ones and no per-sample division can blow up.
"""

import torch
import torch.nn.functional as F

from loopmem.interventions.subspace import project, replace_component
from loopmem.loop import Edit, PassLoop


def subspace_edit(basis: torch.Tensor, donor: torch.Tensor, positions=None) -> Edit:
    """Edit that replaces the subspace component of a state by the donor's, at all positions or only at ``positions``."""

    def edit(state: torch.Tensor) -> torch.Tensor:
        replaced = replace_component(state, basis, donor.expand_as(state))
        if positions is None:
            return replaced
        out = state.clone()
        out[:, positions] = replaced[:, positions]
        return out

    return edit


def _at(x: torch.Tensor, positions) -> torch.Tensor:
    return x if positions is None else x[..., positions, :]


def _rss(x: torch.Tensor) -> torch.Tensor:
    """Root-sum-square over everything but a leading pass axis, if there is one beyond batch/positions/dim."""
    return x.pow(2).sum(dim=(-3, -2, -1)).sqrt()


def output_effect(clean_logits: torch.Tensor, edited_logits: torch.Tensor, scored: torch.Tensor | None = None) -> dict:
    """Mean ``KL(clean || edited)`` and the share of changed top-1 predictions, over scored positions (default: all)."""
    clean, edited = F.log_softmax(clean_logits, dim=-1), F.log_softmax(edited_logits, dim=-1)
    kl = (clean.exp() * (clean - edited)).sum(dim=-1)
    changed = (clean.argmax(-1) != edited.argmax(-1)).to(kl.dtype)
    if scored is not None:
        kl, changed = kl[scored], changed[scored]
    return {"kl": float(kl.mean()), "top1_changed": float(changed.mean())}


@torch.no_grad()
def clear_test(
    loop: PassLoop, basis: torch.Tensor, donor: torch.Tensor, k: int, n_passes: int, positions=None, scored=None
) -> dict:
    """Replace the subspace content of the state of pass k (as pass k+1 reads it) and watch whether it comes back.

    ``persistence[j]`` for the passes after k: the size of the difference between the edited and the clean run inside
    the subspace, relative to the size of what was removed. 0 means the content was rewritten (recomputed); 1 means the
    hole is still there (it had been stored); values in between mean partial refilling. ``persistence_anywhere`` is the
    same with the difference measured over the whole state, for content that moves to other directions.
    """
    clean = loop.run(n_passes)
    edit = subspace_edit(basis, donor, positions)
    edited = loop.run(n_passes, edits={k: edit})
    at_k = loop.state_after(clean, k)
    removed = _rss(_at(project(at_k - edit(at_k), basis), positions))
    after = slice(k - loop.first_pass + 1, None)
    difference = _at(edited[after] - clean[after], positions)
    return {
        "persistence": _rss(project(difference, basis)) / removed,
        "persistence_anywhere": _rss(difference) / removed,
        "output": output_effect(loop.readout(clean[-1]), loop.readout(edited[-1]), scored),
        "states": edited,
    }


@torch.no_grad()
def swap_test(loop: PassLoop, basis: torch.Tensor, donor_rows: torch.Tensor, k: int, n_passes: int, positions=None) -> dict:
    """Give pass k+1 of each prompt the subspace content of another prompt's state of pass k (row ``donor_rows[b]``).

    ``donor_likeness[j]`` for the passes after k: where the receiver's subspace content sits between its own clean
    value (0) and the donor's clean value (1) at that pass. Held content stays at 1; recomputed content snaps back
    to 0. ``logits`` are the edited run's outputs, for comparison with what the donor's content should produce.
    """
    clean = loop.run(n_passes)
    at_k = loop.state_after(clean, k)
    edited = loop.run(n_passes, edits={k: subspace_edit(basis, at_k[donor_rows], positions)})
    after = slice(k - loop.first_pass + 1, None)
    moved = _at(project(edited[after] - clean[after], basis), positions)
    gap = _at(project(clean[after][:, donor_rows] - clean[after], basis), positions)
    likeness = (moved * gap).sum(dim=(-3, -2, -1)) / gap.pow(2).sum(dim=(-3, -2, -1))
    return {"donor_likeness": likeness, "logits": loop.readout(edited[-1]), "states": edited}


@torch.no_grad()
def latch_test(loop: PassLoop, basis: torch.Tensor, donor: torch.Tensor, k: int, positions=None) -> dict:
    """Compare the next pass's update inside the subspace with the content intact and with it cleared.

    An attractor shows a larger update when cleared (``update_ratio`` above 1) that points back at what was removed
    (``restoring_cosine`` near 1).
    """
    at_k = loop.state_after(loop.run(k), k)
    cleared = subspace_edit(basis, donor, positions)(at_k)
    intact_update = _at(project(loop.step(at_k) - at_k, basis), positions)
    cleared_update = _at(project(loop.step(cleared) - cleared, basis), positions)
    removed = _at(project(at_k - cleared, basis), positions)
    intact, after_clearing = float(_rss(intact_update)), float(_rss(cleared_update))
    denominator = after_clearing * float(_rss(removed))
    return {
        "intact_update": intact,
        "cleared_update": after_clearing,
        "update_ratio": after_clearing / intact if intact > 0 else float("nan"),
        "restoring_cosine": float((cleared_update * removed).sum()) / denominator if denominator > 0 else float("nan"),
    }


def _variance_inside(x: torch.Tensor, basis: torch.Tensor) -> float:
    centred = x - x.mean(dim=(0, 1), keepdim=True)
    return float(project(centred, basis).pow(2).sum(dim=-1).mean())


@torch.no_grad()
def scratch_conditions(
    loop: PassLoop,
    basis: torch.Tensor,
    donors: torch.Tensor,
    n_passes: int,
    input_state: torch.Tensor,
    positions=None,
    scored=None,
) -> dict:
    """The four measurements behind the scratch-subspace test, for one subspace.

    ``donors`` is indexed like the output of ``run`` (one donor state per pass, e.g. the per-pass mean).
    ``input_state`` is what the input layers alone put into the state's coordinates (the prelude output, laid out like
    a state). Returns

    1. ``input_variance``: variance of ``input_state`` inside the subspace;
    2. ``state_variance``: the same for the state of every pass, indexed like ``run``;
    3. ``effect_between``: output effect (KL) of replacing the subspace content of pass k as read by pass k+1, for
       every k from the first pass with a real state to the one before last;
    4. ``effect_last``: output effect of replacing it in the last state as read by the output layers.
    """
    clean = loop.run(n_passes)
    clean_logits = loop.readout(clean[-1])
    first_real = max(loop.first_pass, 1)
    between = []
    for k in range(first_real, n_passes):
        edit = subspace_edit(basis, donors[k - loop.first_pass], positions)
        edited = loop.run(n_passes, edits={k: edit})
        between.append(output_effect(clean_logits, loop.readout(edited[-1]), scored)["kl"])
    last_edit = subspace_edit(basis, donors[n_passes - loop.first_pass], positions)
    return {
        "input_variance": _variance_inside(_at(input_state, positions), basis),
        "state_variance": [_variance_inside(_at(s, positions), basis) for s in clean],
        "effect_between": between,
        "effect_last": output_effect(clean_logits, loop.readout(last_edit(clean[-1])), scored)["kl"],
    }


def scratch_verdict(candidate: dict, controls: list[dict], much_less: float) -> dict:
    """The four conditions of the scratch-subspace test as yes/no, from measurements of a candidate and its controls.

    ``candidate`` and every entry of ``controls`` (matched random subspaces) have ``input_variance``,
    ``state_variance_first_passes`` (after passes 1 and 2), ``effect_between_max`` and ``effect_last``.

    1. low variance in the input: below the input variance of every control;
    2. variance appears in the loop: the variance after pass 1 or 2 exceeds the candidate's own input variance (the
       controls are matched to the candidate in loop variance, so they cannot serve as the comparison here);
    3. the next pass reads it: the effect of ablating between passes exceeds that of every control;
    4. the output layers read it much less: the effect of ablating after the last pass is below ``much_less`` times
       the effect between passes, and below the effect after the last pass of every control.
    """
    between, last = candidate["effect_between_max"], candidate["effect_last"]
    verdict = {
        "1_low_variance_in_input": all(candidate["input_variance"] < c["input_variance"] for c in controls),
        "2_variance_appears_in_loop": max(candidate["state_variance_first_passes"]) > candidate["input_variance"],
        "3_read_by_next_pass": between > 0 and all(between > c["effect_between_max"] for c in controls),
        "4_output_reads_much_less": between > 0 and last < much_less * between and all(last < c["effect_last"] for c in controls),
    }
    verdict["qualifies"] = all(verdict.values())
    return verdict
