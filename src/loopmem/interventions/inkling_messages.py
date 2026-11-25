"""Edit what a pass of Inkling's loop reads from the previous pass.

In Inkling every pass restarts from the prelude output; the only thing that crosses from pass k-1 to pass k is the
pair of core block sums ``(b2[k-1], b3[k-1])``, read by the model's message reader once per core layer
(NOTES/architecture_inkling.md section 3). Replacing that pair is therefore the complete "between passes"
intervention: ablation, swap, replay and clear tests are all special cases of the edit function.
"""

from collections.abc import Callable
from contextlib import contextmanager

import torch

Edit = Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@contextmanager
def edit_message_source(model, edit: Edit):
    """While active, pass ``k >= 2`` reads ``edit(k, b2[k-1], b3[k-1])`` instead of ``(b2[k-1], b3[k-1])``.

    ``edit`` is called once per pass and forward with tensors shaped ``[batch, positions, width]`` and must return a
    pair of the same shapes. Nothing computed by pass ``k-1`` itself is altered, and the last pass's own block sums,
    which the coda reads directly, are untouched.
    """
    text_model = model.model
    reader = text_model.message_input
    state: dict = {"pass": 1, "edited": None}

    def start_of_forward(module, args, kwargs):
        state["pass"], state["edited"] = 1, None

    def replace_source(module, args):
        block_states, partial_block_states, loop_layer_idx = args
        if block_states.shape[-2] != 1:
            raise NotImplementedError("expected exactly two core blocks (one finished, one running)")
        if loop_layer_idx == 0:  # first core layer of a new pass
            state["pass"] += 1
            b2, b3 = edit(state["pass"], block_states[..., 0, :], partial_block_states)
            state["edited"] = (b2.unsqueeze(-2), b3)
        return (*state["edited"], loop_layer_idx)

    handles = [
        text_model.register_forward_pre_hook(start_of_forward, with_kwargs=True),
        reader.register_forward_pre_hook(replace_source),
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
