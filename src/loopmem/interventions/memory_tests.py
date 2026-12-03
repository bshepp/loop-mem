"""Stored versus recomputed: the clear, swap and latch tests and the scratch-subspace conditions (LOOPMEM.md section 5).

All functions take a ``PassLoop`` and a subspace as an orthonormal basis ``[k, state_dim]``. An edit always acts on a
state *as the next reader sees it*: the next pass for a state between passes, the output layers for the last state.
Ablation is never to zero: the caller supplies the donor (the dataset-mean state for mean ablation, another sample's
state for resample ablation).

Where the reader does not see the raw state (Inkling's next pass reads each block sum normalised), the subspace is
defined in the reader's coordinates: a ``StateSpace`` gives the map into them and the edit made in them. Donors are
then given in those coordinates and every projection is taken there. The default is the raw state.

Quantities are aggregated over batch and positions as ratios of root-sum-squares, so a few large positions cannot hide
behind many small ones and no per-sample division can blow up.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from loopmem.interventions.subspace import project, replace_component
from loopmem.loop import Edit, PassLoop


def subspace_edit(basis: torch.Tensor, donor: torch.Tensor, positions=None, match: torch.Tensor | None = None) -> Edit:
    """Edit that replaces the subspace component of a state by the donor's, at all positions or only at ``positions``.

    With ``match`` (another subspace) the change is rescaled, prompt by prompt, to the size of the change the same
    replacement would make inside ``match`` (root-sum-square over the edited positions): the state is moved as far as
    it would be there, inside ``basis`` and in the direction of its own replacement. For a control this is the
    comparison with a candidate per unit of change; it is then no longer a replacement by the donor.
    """

    def edit(state: torch.Tensor) -> torch.Tensor:
        change = project(donor.expand_as(state) - state, basis)
        if match is not None:
            at = slice(None) if positions is None else positions
            size = lambda x: x[:, at].pow(2).sum(dim=(-2, -1)).sqrt()  # noqa: E731  one number per prompt
            wanted = size(project(donor.expand_as(state) - state, match))
            change = change * (wanted / size(change).clamp_min(1e-30))[:, None, None]
        replaced = state + change
        if positions is None:
            return replaced
        out = state.clone()
        out[:, positions] = replaced[:, positions]
        return out

    return edit


@dataclass(frozen=True)
class StateSpace:
    """The coordinates a subspace is defined in.

    ``view(state)`` is the state in those coordinates, with the same leading shape. ``edit(basis, donor, positions)``
    returns the edit that replaces, in those coordinates, the component of a state inside ``basis`` by the donor's
    (the donor is given in those coordinates) and hands back a state the reader can be given.
    """

    view: Callable[[torch.Tensor], torch.Tensor]
    edit: Callable[..., Edit]


RAW = StateSpace(view=lambda state: state, edit=subspace_edit)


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
    loop: PassLoop,
    basis: torch.Tensor,
    donor: torch.Tensor,
    k: int,
    n_passes: int,
    positions=None,
    scored=None,
    space: StateSpace = RAW,
    clean: torch.Tensor | None = None,
    clean_logits: torch.Tensor | None = None,
) -> dict:
    """Replace the subspace content of the state of pass k (as pass k+1 reads it) and watch whether it comes back.

    ``persistence[j]`` for the passes after k: the size of the difference between the edited and the clean run inside
    the subspace, relative to the size of what was removed. 0 means the content was rewritten (recomputed); 1 means the
    hole is still there (it had been stored); values in between mean partial refilling. ``persistence_anywhere`` is the
    same with the difference measured over the whole state, for content that moves to other directions.

    ``clean`` is the unedited run to ``n_passes`` and ``clean_logits`` its output, if the caller already has them.
    """
    clean = loop.run(n_passes) if clean is None else clean
    clean_logits = loop.readout(clean[-1]) if clean_logits is None else clean_logits
    edit = space.edit(basis, donor, positions)
    edited = loop.run(n_passes, edits={k: edit}, clean=clean)
    at_k = loop.state_after(clean, k)
    removed = _rss(_at(project(space.view(at_k) - space.view(edit(at_k)), basis), positions))
    after = slice(k - loop.first_pass + 1, None)
    difference = _at(space.view(edited[after]) - space.view(clean[after]), positions)
    return {
        "persistence": _rss(project(difference, basis)) / removed,
        "persistence_anywhere": _rss(difference) / removed,
        "output": output_effect(clean_logits, loop.readout(edited[-1]), scored),
        "states": edited,
    }


@torch.no_grad()
def swap_from(
    loop: PassLoop,
    basis: torch.Tensor,
    donor_clean: torch.Tensor,
    k: int,
    n_passes: int,
    positions=None,
    space: StateSpace = RAW,
    clean: torch.Tensor | None = None,
) -> dict:
    """Give pass k+1 the subspace content of a donor run's state of pass k. ``donor_clean`` is the donor's unedited
    run, shaped like the receiver's (the same passes and positions).

    ``donor_likeness[j]`` for the passes after k: where the receiver's subspace content sits between its own clean
    value (0) and the donor's clean value (1) at that pass. Held content stays at 1; recomputed content snaps back
    to 0. ``logits`` are the edited run's outputs, for comparison with what the donor's content should produce.
    """
    clean = loop.run(n_passes) if clean is None else clean
    at = k - loop.first_pass
    edited = loop.run(n_passes, edits={k: space.edit(basis, space.view(donor_clean[at]), positions)}, clean=clean)
    after = slice(at + 1, None)
    own = space.view(clean[after])
    moved = _at(project(space.view(edited[after]) - own, basis), positions)
    gap = _at(project(space.view(donor_clean[after]) - own, basis), positions)
    likeness = (moved * gap).sum(dim=(-3, -2, -1)) / gap.pow(2).sum(dim=(-3, -2, -1))
    return {"donor_likeness": likeness, "logits": loop.readout(edited[-1]), "states": edited}


@torch.no_grad()
def swap_test(
    loop: PassLoop, basis: torch.Tensor, donor_rows: torch.Tensor, k: int, n_passes: int, positions=None, space: StateSpace = RAW
) -> dict:
    """``swap_from`` inside one batch: each prompt gets the content of the prompt in row ``donor_rows[b]``."""
    clean = loop.run(n_passes)
    return swap_from(loop, basis, clean[:, donor_rows], k, n_passes, positions, space, clean)


def latch_from(
    at_k: torch.Tensor,
    cleared: torch.Tensor,
    intact_next: torch.Tensor,
    cleared_next: torch.Tensor,
    basis: torch.Tensor,
    positions=None,
    space: StateSpace = RAW,
) -> dict:
    """The latch comparison from states already computed: the state of pass k, the same with the subspace cleared,
    and what the next pass makes of each."""
    intact_update = _at(project(space.view(intact_next) - space.view(at_k), basis), positions)
    cleared_update = _at(project(space.view(cleared_next) - space.view(cleared), basis), positions)
    removed = _at(project(space.view(at_k) - space.view(cleared), basis), positions)
    intact, after_clearing = float(_rss(intact_update)), float(_rss(cleared_update))
    denominator = after_clearing * float(_rss(removed))
    return {
        "intact_update": intact,
        "cleared_update": after_clearing,
        "update_ratio": after_clearing / intact if intact > 0 else float("nan"),
        "restoring_cosine": float((cleared_update * removed).sum()) / denominator if denominator > 0 else float("nan"),
    }


@torch.no_grad()
def latch_test(loop: PassLoop, basis: torch.Tensor, donor: torch.Tensor, k: int, positions=None, space: StateSpace = RAW) -> dict:
    """Compare the next pass's update inside the subspace with the content intact and with it cleared.

    An attractor shows a larger update when cleared (``update_ratio`` above 1) that points back at what was removed
    (``restoring_cosine`` near 1).
    """
    at_k = loop.state_after(loop.run(k), k)
    cleared = space.edit(basis, donor, positions)(at_k)
    return latch_from(at_k, cleared, loop.step(at_k), loop.step(cleared), basis, positions, space)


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
    space: StateSpace = RAW,
    clean: torch.Tensor | None = None,
    match: torch.Tensor | None = None,
) -> dict:
    """The four measurements behind the scratch-subspace test, for one subspace.

    With ``match`` (raw state space only) every edit is rescaled to the size of the same edit inside ``match``; see
    ``subspace_edit``.

    ``donors`` is indexed like the output of ``run`` (one donor state per pass, e.g. the per-pass mean).
    ``input_state`` is what the input layers alone put into the state's coordinates (the prelude output, laid out like
    a state). Returns

    1. ``input_variance``: variance of ``input_state`` inside the subspace;
    2. ``state_variance``: the same for the state of every pass, indexed like ``run``;
    3. ``effect_between``: output effect (KL) of replacing the subspace content of pass k as read by pass k+1, for
       every k from the first pass with a real state to the one before last;
    4. ``effect_last``: output effect of replacing it in the last state as read by the output layers.
    """
    clean = loop.run(n_passes) if clean is None else clean
    clean_logits = loop.readout(clean[-1])
    first_real = max(loop.first_pass, 1)
    if match is None:
        make = lambda donor: space.edit(basis, donor, positions)  # noqa: E731
    else:
        if space is not RAW:
            raise ValueError("edits of matched size are defined in the raw state space")
        make = lambda donor: subspace_edit(basis, donor, positions, match)  # noqa: E731
    between = []
    for k in range(first_real, n_passes):
        edit = make(donors[k - loop.first_pass])
        edited = loop.run(n_passes, edits={k: edit}, clean=clean)
        between.append(output_effect(clean_logits, loop.readout(edited[-1]), scored)["kl"])
    last_edit = make(donors[n_passes - loop.first_pass])
    return {
        "input_variance": _variance_inside(_at(space.view(input_state), positions), basis),
        "state_variance": [_variance_inside(_at(space.view(s), positions), basis) for s in clean],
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
