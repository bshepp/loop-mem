"""Giving a pass of Inkling's loop part of an earlier pass's state (plan revision, Phase 3 step 4).

Pass k+1 normally reads the state of pass k. Giving it the *whole* state of an earlier pass ``source`` is an
identity, not an experiment: the pass becomes an exact repeat of pass ``source + 1``. The informative intervention
replaces only a subspace: the state of pass k with its component in a candidate subspace taken from pass ``source``.
If that subspace carries the pass count, the edited pass should behave like pass ``source + 1`` in what depends on
the count (what it writes about the count, its routing) while the output stays close to the unedited model's.

Subspaces live in the *reader's view* of a state: each block sum RMS-normalised, which is all the next pass reads
of it. Every measurement leaves out the first position, as elsewhere.

Two of the quantities compared are computed by the readers directly from the edited state (the reader weights
``beta3``, and through the message the gates). Their likeness to the earlier pass is close to a restatement of the
edit; what the pass then writes and how it routes are the downstream measurements.
"""

import torch

from loopmem.hooks.inkling import rms_normalise
from loopmem.hooks.inkling_capture import continue_from, step_recorded
from loopmem.interventions.memory_tests import StateSpace
from loopmem.interventions.subspace import replace_component
from loopmem.loop import Edit


def reader_view(state: torch.Tensor, hidden: int) -> torch.Tensor:
    """What the next pass reads of a state: both block sums RMS-normalised, in float32."""
    return torch.cat([rms_normalise(state[..., :hidden].float()), rms_normalise(state[..., hidden:].float())], dim=-1)


def edit_in_view(basis: torch.Tensor, donor_view: torch.Tensor, hidden: int, positions=None) -> Edit:
    """Edit that replaces, in the reader's view, the component of a state inside ``basis`` by that of ``donor_view``
    (already a reader's view: of another state, or a mean of views), at all positions or only at ``positions``.

    The edited view is returned at the scale of the state it came from, block by block, so that an empty subspace
    leaves the state exactly as it was. The next pass normalises again, so the scale is otherwise immaterial (up to
    the small constant inside the model's normalisation, which only matters for states of very small norm). The
    output layers read the last state at its own scale: there the edit changes the direction of each block sum and
    keeps its length.
    """

    def edit(state: torch.Tensor) -> torch.Tensor:
        view = reader_view(state, hidden)
        new = replace_component(view, basis, donor_view.to(view.dtype).expand_as(view))
        scales = [
            torch.linalg.vector_norm(block.float(), dim=-1, keepdim=True) / torch.linalg.vector_norm(seen, dim=-1, keepdim=True)
            for block, seen in ((state[..., :hidden], view[..., :hidden]), (state[..., hidden:], view[..., hidden:]))
        ]
        edited = torch.cat([new[..., :hidden] * scales[0], new[..., hidden:] * scales[1]], dim=-1).to(state.dtype)
        if positions is None:
            return edited
        out = state.clone()
        out[:, positions] = edited[:, positions]
        return out

    return edit


def view_edit(basis: torch.Tensor, donor_state: torch.Tensor, hidden: int) -> Edit:
    """``edit_in_view`` with the donor given as a state."""
    return edit_in_view(basis, reader_view(donor_state, hidden), hidden)


def reader_space(hidden: int) -> StateSpace:
    """The reader's view as the coordinates of the clear, swap, latch and scratch-subspace tests."""
    return StateSpace(
        view=lambda state: reader_view(state, hidden),
        edit=lambda basis, donor_view, positions=None: edit_in_view(basis, donor_view, hidden, positions),
    )


def likeness(edited: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> float:
    """Where ``edited`` lies between ``a`` (0) and ``b`` (1): its displacement from ``a`` projected on ``b - a``."""
    direction = (b - a).double()
    return float(((edited - a).double() * direction).sum() / direction.square().sum())


def _shared(a: torch.Tensor, b: torch.Tensor) -> float:
    """Share of the experts in ``a`` that ``b`` also chose at the same layer and position (first position left out)."""
    a, b = a[:, 0, 1:], b[:, 0, 1:]
    return float((a[..., :, None] == b[..., None, :]).any(-1).float().mean())


def _coordinates(view: torch.Tensor, hidden: int, coordinates: list[int]) -> dict:
    return {"b2": view[:, coordinates].mean(0).tolist(), "b3": view[:, [hidden + c for c in coordinates]].mean(0).tolist()}


def _probe_share(probe, view: torch.Tensor) -> list[float]:
    predicted = probe.predict(view.to(probe.weight.dtype))
    return (torch.bincount(predicted, minlength=probe.weight.shape[0]).double() / len(predicted)).tolist()


@torch.no_grad()
def partial_replay(
    loop,
    states: torch.Tensor,
    records: list[dict],
    log_probs: list[torch.Tensor],
    basis: torch.Tensor,
    k: int = 2,
    source: int = 1,
    probe=None,
    coordinates: list[int] | tuple = (),
    input_ids: torch.Tensor | None = None,
) -> dict:
    """Pass k+1 reads the state of pass k with its ``basis`` component (reader's view) taken from pass ``source``.

    ``states``, ``records`` and ``log_probs`` are those of the unedited run of one prompt (``run_recorded`` and the
    output at each pass count). ``probe``, if given, is a pass-index probe on reader views (class j is pass j + 1).
    Returns the output's KL from the unedited model and from the model that a replay of the whole state would give
    (``n - (k - source)`` passes), and how like pass ``source + 1`` the edited pass is, with the unedited values
    for comparison under ``clean``. With ``input_ids`` (the prompt's tokens, ``[positions]``) the next-token loss of
    the edited output is given too, next to that of the unedited output and of the replay reference, over the same
    positions (the first left out).
    """
    n, hidden, coordinates = states.shape[0], loop.hidden, list(coordinates)
    written, record = step_recorded(loop, view_edit(basis, states[source - 1], hidden)(states[k - 1]), k)
    last = continue_from(loop, written, k + 1, n) if k + 1 < n else written
    edited = torch.log_softmax(loop.readout(last)[0].double(), dim=-1)

    def kl_from(reference: torch.Tensor) -> float:
        return float((reference.exp() * (reference - edited)).sum(-1)[1:].mean())

    def view(state: torch.Tensor) -> torch.Tensor:
        return reader_view(state, hidden)[0, 1:]

    clean_record, replayed_record = records[k], records[source]  # passes k+1 and source+1 of the unedited run
    clean_view, replayed_view, edited_view = view(states[k]), view(states[source]), view(written)
    out = {
        "dimension": int(basis.shape[0]),
        "positions_scored": int(edited_view.shape[0]),
        "kl_from_clean": kl_from(log_probs[n - 1]),
        "kl_from_replay_reference": kl_from(log_probs[n - (k - source) - 1]),
        "top1_same_as_clean": float((edited.argmax(-1) == log_probs[n - 1].argmax(-1))[1:].double().mean()),
        "state_likeness": likeness(edited_view, clean_view, replayed_view),
        "experts_shared_with_clean_pass": _shared(record["experts"], clean_record["experts"]),
        "experts_shared_with_replayed_pass": _shared(record["experts"], replayed_record["experts"]),
        "likeness": {
            key: likeness(record[key][:, :, 0, 1:], clean_record[key][:, :, 0, 1:], replayed_record[key][:, :, 0, 1:])
            for key in ("beta3", "gain", "keep", "message_share")
        },
        "coordinate": _coordinates(edited_view, hidden, coordinates),
        "clean": {
            "experts_shared_between_the_two_passes": _shared(replayed_record["experts"], clean_record["experts"]),
            "kl_between_clean_and_replay_reference": float(
                (log_probs[n - (k - source) - 1].exp() * (log_probs[n - (k - source) - 1] - log_probs[n - 1])).sum(-1)[1:].mean()
            ),
            "coordinate": {"clean_pass": _coordinates(clean_view, hidden, coordinates), "replayed_pass": _coordinates(replayed_view, hidden, coordinates)},
        },
    }
    if input_ids is not None:
        loss = lambda log_p: float(-log_p[1:-1].gather(-1, input_ids[2:, None]).mean())  # noqa: E731
        out["next_token_loss"] = loss(edited)
        out["clean"]["next_token_loss"] = {"clean": loss(log_probs[n - 1]), "replay_reference": loss(log_probs[n - (k - source) - 1])}
    if probe is not None:
        out["probe_share_by_pass"] = _probe_share(probe, edited_view)
        out["clean"]["probe_share_by_pass"] = _probe_share(probe, clean_view)
    return out


@torch.no_grad()
def held_run(
    loop,
    states: torch.Tensor,
    log_probs: list[torch.Tensor],
    basis: torch.Tensor,
    source: int = 2,
    start: int = 3,
    passes: int = 12,
    probe=None,
    coordinates: list[int] | tuple = (),
    input_ids: torch.Tensor | None = None,
) -> dict:
    """From the state of pass ``start`` on, every pass reads its state with the ``basis`` component (reader's view)
    taken from the unedited state of pass ``source``, up to ``passes`` passes: the counter content is held.

    ``states`` and ``log_probs`` are those of the unedited run of one prompt, to at least ``start`` passes. One entry
    per held pass (``start + 1`` to ``passes``): the output's KL from the unedited output with ``start`` passes and,
    where the unedited run goes that far, from the unedited output with the same number of passes; the median
    relative step from the state before; with ``input_ids`` the next-token loss; with ``probe`` the share of
    positions it puts at each trained pass; the given coordinates of the written state. First positions left out.
    """
    hidden, coordinates = loop.hidden, list(coordinates)
    edit = view_edit(basis, states[source - 1], hidden)
    state, reference = states[start - 1], log_probs[start - 1]
    out: dict = {"dimension": int(basis.shape[0]), "pass": [], "kl_from_the_output_at_the_start": [], "kl_from_the_unedited_output": [], "relative_step": [], "coordinate": []}
    if input_ids is not None:
        out["next_token_loss"] = []
    if probe is not None:
        out["probe_share_by_pass"] = []
    for k in range(start + 1, passes + 1):
        new = loop.step(edit(state))
        log_p = torch.log_softmax(loop.readout(new)[0].double(), dim=-1)
        view = reader_view(new, hidden)[0, 1:]
        out["pass"].append(k)
        out["kl_from_the_output_at_the_start"].append(float((reference.exp() * (reference - log_p)).sum(-1)[1:].mean()))
        same = log_probs[k - 1] if k <= len(log_probs) else None
        out["kl_from_the_unedited_output"].append(None if same is None else float((same.exp() * (same - log_p)).sum(-1)[1:].mean()))
        step = torch.linalg.vector_norm((new - state)[0, 1:].double(), dim=-1) / torch.linalg.vector_norm(state[0, 1:].double(), dim=-1)
        out["relative_step"].append(float(step.median()))
        out["coordinate"].append(_coordinates(view, hidden, coordinates))
        if input_ids is not None:
            out["next_token_loss"].append(float(-log_p[1:-1].gather(-1, input_ids[2:, None]).mean()))
        if probe is not None:
            out["probe_share_by_pass"].append(_probe_share(probe, view))
        state = new
    return out
