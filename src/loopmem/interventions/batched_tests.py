"""The clear, latch, swap and output measurements of ``memory_tests`` for several subspaces at once.

One prompt and R subspaces of the same dimension (a candidate and its matched controls), all in the reader's view of
Inkling's state. The prompt is bound R times as one batch and row r is edited inside subspace r, so a pass is run
once for all of them. Row by row the numbers are those ``memory_tests`` gives for one subspace with a batch of one
(``tests/test_inkling_subspaces.py`` holds them against each other); what changes is the cost on a GPU.
"""

import torch

from loopmem.interventions.counter_swap import reader_view
from loopmem.loop import PassLoop


def project_rows(x: torch.Tensor, bases: torch.Tensor) -> torch.Tensor:
    """Row r of ``x`` (``[R, positions, dim]``) projected into subspace r of ``bases`` (``[R, k, dim]``)."""
    return torch.einsum("rtk,rkd->rtd", torch.einsum("rtd,rkd->rtk", x, bases), bases)


def edit_rows(
    state: torch.Tensor, bases: torch.Tensor, donor_view: torch.Tensor, hidden: int | None, positions: list[int], match_first: bool = False, raw: bool = False
) -> torch.Tensor:
    """``counter_swap.edit_in_view`` with a subspace per row: in the reader's view, row r's component inside subspace
    r is replaced by the donor's, at ``positions``; each block sum keeps its length.

    With ``match_first`` every row's change is rescaled to the size of the first row's (root-sum-square over the
    edited positions): the other rows then move the view as far as the first does, each inside its own subspace
    and in the direction of its own replacement. That is no longer a replacement by the donor for those rows; it
    is the comparison for a first row whose content is unusually far from the donor's.

    With ``raw`` the subspaces and the donor are in the raw state's own coordinates and the edit is made there, with
    no rescaling of the block sums (``memory_tests.subspace_edit``, one subspace per row): for loops whose tests are
    stated in raw coordinates, such as the toy models.
    """
    view = state if raw else reader_view(state, hidden)
    change = project_rows(donor_view.to(view.dtype).expand_as(view) - view, bases)
    if match_first:
        size = _rss(change[:, positions])
        change = change * (size[0] / size.clamp_min(1e-30))[:, None, None]
    new = view + change
    if raw:
        out = state.clone()
        out[:, positions] = new[:, positions]
        return out
    scales = [
        torch.linalg.vector_norm(block.float(), dim=-1, keepdim=True) / torch.linalg.vector_norm(seen, dim=-1, keepdim=True)
        for block, seen in ((state[..., :hidden], view[..., :hidden]), (state[..., hidden:], view[..., hidden:]))
    ]
    edited = torch.cat([new[..., :hidden] * scales[0], new[..., hidden:] * scales[1]], dim=-1).to(state.dtype)
    out = state.clone()
    out[:, positions] = edited[:, positions]
    return out


def _rss(x: torch.Tensor) -> torch.Tensor:
    """Root-sum-square over positions and coordinates, one number per row."""
    return x.pow(2).sum(dim=(-2, -1)).sqrt()


def output_rows(clean_logits: torch.Tensor, logits: torch.Tensor, scored: torch.Tensor) -> tuple[list[float], list[float]]:
    """``memory_tests.output_effect`` for every row of ``logits`` against the one unedited output: mean
    ``KL(clean || edited)`` and the share of changed top-1 predictions over the scored positions. One row at a time,
    so that no second copy of all the rows' distributions is held."""
    clean = torch.log_softmax(clean_logits[0, scored], dim=-1)
    top = clean.argmax(-1)
    kl, changed = [], []
    for row in logits:
        edited = torch.log_softmax(row[scored], dim=-1)
        kl.append(float((clean.exp() * (clean - edited)).sum(-1).mean()))
        changed.append(float((top != edited.argmax(-1)).float().mean()))
    return kl, changed


def swap_rows(clean_logits: torch.Tensor, logits: torch.Tensor, donor_logits: torch.Tensor, scored: torch.Tensor) -> list[dict]:
    """How far each row's swap moved the output from the receiver's own towards the donor's (as
    ``inkling_subspaces.swap_output``)."""
    donor, clean = (torch.log_softmax(x[0, scored].double(), dim=-1) for x in (donor_logits, clean_logits))
    to_clean = float((donor.exp() * (donor - clean)).sum(-1).mean())
    kl, _ = output_rows(clean_logits, logits, scored)
    out = []
    for row, kl_from_clean in zip(logits, kl):
        edited = torch.log_softmax(row[scored].double(), dim=-1)
        to_edited = float((donor.exp() * (donor - edited)).sum(-1).mean())
        out.append(
            {
                "kl_from_clean": kl_from_clean,
                "kl_donor_to_clean": to_clean,
                "kl_donor_to_edited": to_edited,
                "moved_towards_donor": 1 - to_edited / to_clean if to_clean > 0 else None,
            }
        )
    return out


@torch.no_grad()
def measure_rows(
    loop: PassLoop,
    bases: torch.Tensor,
    means: torch.Tensor,
    clean: torch.Tensor,
    clean_logits: torch.Tensor,
    ks: list[int],
    passes: int,
    positions: list[int],
    scored: torch.Tensor,
    donor_states: torch.Tensor | None = None,
    donor_logits: torch.Tensor | None = None,
    match_first: bool = False,
    raw: bool = False,
    hidden: int | None = None,
) -> tuple[list[dict], dict]:
    """Every measurement of the subspace tests on one prompt, for R subspaces.

    ``loop`` is bound to R copies of the prompt; ``bases`` is ``[R, k, 2 * hidden]``; ``means`` the mean reader's
    view of each pass (the donor of mean ablation); ``clean`` and ``clean_logits`` the unedited run of the prompt
    with a batch of one; ``ks`` the passes whose state is edited as the next pass reads it; ``positions`` the
    positions edited and measured; ``scored`` a mask ``[positions]`` of the positions whose output is compared;
    ``donor_states`` and ``donor_logits`` another prompt's unedited run laid over the same positions, for the swap.
    With ``match_first`` the clearing edits of the other rows are rescaled to the size of the first row's (see
    ``edit_rows``); the swap is left as it is. With ``raw`` everything is in the raw state's coordinates instead of
    the reader's view (``means`` and the subspaces are then given there). ``hidden`` is the width of one block sum
    when the loop does not say (``loop.hidden``).

    Returns one dictionary per row, laid out as ``inkling_subspaces.test_prompt`` lays out a subspace, and for the
    first row the edit and what the next state then differed by, both in raw state coordinates:
    ``{k: {"edit": [edited positions, 2 * hidden], "next_difference": [edited positions, 2 * hidden]}}``.
    """
    rows = bases.shape[0]
    hidden = None if raw else (loop.hidden if hidden is None else hidden)
    bases = bases.to(clean)
    means = means.to(clean)
    view = (lambda state: state) if raw else (lambda state: reader_view(state, hidden))  # noqa: E731
    wide = clean.expand(-1, rows, -1, -1)  # the unedited run in every row
    out = [
        {"effect_between": {}, "top1_changed_between": {}, "removed_share": {}, "persistence": {}, "persistence_anywhere": {}, "latch": {}, "swap": {}}
        for _ in range(rows)
    ]
    kept: dict = {}

    def run_on(state: torch.Tensor, k: int) -> list[torch.Tensor]:
        """The states of passes k+1..passes when pass k+1 reads ``state``."""
        states = [loop.step(state)]
        for _ in range(k + 1, passes):
            states.append(loop.step(states[-1]))
        return states

    for k in ks:
        at_k = wide[k - loop.first_pass]
        cleared = edit_rows(at_k, bases, means[k - loop.first_pass], hidden, positions, match_first, raw)
        after = run_on(cleared, k)
        kl, changed = output_rows(clean_logits, loop.readout(after[-1]), scored)
        view_at, view_cleared = view(at_k), view(cleared)
        removed = project_rows(view_at - view_cleared, bases)[:, positions]
        size = _rss(removed)
        share = size / _rss(view_at[:, positions])
        later = list(range(k + 1, passes + 1))
        differences = [(view(state) - view(wide[j - loop.first_pass]))[:, positions] for j, state in zip(later, after)]
        inside = [_rss(project_rows(d, bases)) / size for d in differences]
        anywhere = [_rss(d) / size for d in differences]
        intact_update = project_rows(view(wide[k + 1 - loop.first_pass]) - view_at, bases)[:, positions]
        cleared_update = project_rows(view(after[0]) - view_cleared, bases)[:, positions]
        intact, updated = _rss(intact_update), _rss(cleared_update)
        restoring = (cleared_update * removed).sum(dim=(-2, -1)) / (updated * size)
        kept[k] = {"edit": (cleared - at_k)[0, positions].clone(), "next_difference": (after[0] - wide[k + 1 - loop.first_pass])[0, positions].clone()}
        swapped = None
        if donor_states is not None:
            donor_view = view(donor_states[k - loop.first_pass].to(clean))
            states = run_on(edit_rows(at_k, bases, donor_view, hidden, positions, raw=raw), k)
            own = [view(wide[j - loop.first_pass]) for j in later]
            moved = [project_rows(view(state) - o, bases)[:, positions] for state, o in zip(states, own)]
            gap = [project_rows(view(donor_states[j - loop.first_pass].to(clean)).expand_as(o) - o, bases)[:, positions] for j, o in zip(later, own)]
            likeness = [(m * g).sum(dim=(-2, -1)) / g.pow(2).sum(dim=(-2, -1)) for m, g in zip(moved, gap)]
            swapped = swap_rows(clean_logits, loop.readout(states[-1]), donor_logits, scored)
        for r in range(rows):
            entry = out[r]
            entry["effect_between"][k], entry["top1_changed_between"][k] = kl[r], changed[r]
            entry["removed_share"][k] = float(share[r])
            entry["persistence"][k] = {f"pass{j}": float(v[r]) for j, v in zip(later, inside)}
            entry["persistence_anywhere"][k] = {f"pass{j}": float(v[r]) for j, v in zip(later, anywhere)}
            entry["latch"][k] = {
                "intact_update": float(intact[r]),
                "cleared_update": float(updated[r]),
                "update_ratio": float(updated[r] / intact[r]) if float(intact[r]) > 0 else float("nan"),
                "restoring_cosine": float(restoring[r]) if float(updated[r] * size[r]) > 0 else float("nan"),
            }
            if swapped is not None:
                entry["swap"][k] = {"donor_likeness": {f"pass{j}": float(v[r]) for j, v in zip(later, likeness)}, **swapped[r]}
    last = edit_rows(wide[-1], bases, means[passes - loop.first_pass], hidden, positions, match_first, raw)
    kl, changed = output_rows(clean_logits, loop.readout(last), scored)
    for r in range(rows):
        out[r]["effect_last"], out[r]["top1_changed_last"] = kl[r], changed[r]
    return out, kept
