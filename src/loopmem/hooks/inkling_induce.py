"""Inkling's loop with a protected register or an explicit carry between passes (Phase 5, items 1, 3 and 4;
NOTES/decisions.md D112).

Both are changes to how the loop is *run*, not new layers inside it, so they are made on the step-by-step driver
(``loopmem.hooks.inkling_loop``), which calls the library's own layers in the library's order.

**Register.** The last ``r`` coordinates of the hidden space. They are set to zero in what the core layers read
from the input layers (the embedding ``b0`` and the prelude's block sum ``b1``) and in what the output layers
read of the last state (``b2[n]`` and ``b3[n]``). Between the two, the core layers write them into the block sums
and read them back through the messages of the next pass. Only the loop writes them and only the loop reads them.

**Carry.** After every pass from the second on, the new state is merged with the one before:
``S_k = g * S_(k-1) + (1 - g) * new``, with a learned gate per coordinate (``loopmem.toy.models.CarryGate``, the one
the toy models use), nearly closed at the start. It lives on the model as ``carry_gate`` so that it is trained and
saved with an adapter.

With no register and no carry, ``bind``, ``run`` and ``readout`` are the plain driver.
"""

import torch

from loopmem.hooks import inkling_loop
from loopmem.toy.models import CarryGate


def visible(hidden: int, register: int, like: torch.Tensor) -> torch.Tensor:
    """1 on the coordinates the input and the output layers may use, 0 on the register."""
    if not 0 <= register < hidden:
        raise ValueError("the register must leave some of the hidden space to the input and the output")
    mask = torch.ones(hidden, dtype=like.dtype, device=like.device)
    mask[hidden - register :] = 0.0
    return mask


def register_basis(hidden: int, register: int) -> torch.Tensor:
    """The register as orthonormal rows in the state space ``[b2; b3]``: ``[2r, 2 * hidden]``."""
    basis = torch.zeros(2 * register, 2 * hidden)
    for block in range(2):
        for i in range(register):
            basis[block * register + i, block * hidden + hidden - register + i] = 1.0
    return basis


def attach_carry(model, rank: int | None = None) -> CarryGate:
    """Give the model a carry gate on the state ``[b2; b3]`` (trainable, float32). ``rank`` defaults to the rank of
    the model's own message gates."""
    config = model.model.config
    gate = CarryGate(2 * config.hidden_size, rank or config.loop_gate_rank, blocks=2)
    model.carry_gate = gate.to(next(model.parameters()).device, torch.float32)
    return model.carry_gate


def bind(model, input_ids: torch.Tensor, register: int = 0) -> inkling_loop.InklingLoop:
    """The driver bound to a batch of prompts, with the register emptied in what the core reads from the input
    layers. The input layers are run without gradients (nothing in them is trained); the first pass is run again
    here so that it is on the graph and sees the emptied register."""
    with torch.no_grad():
        loop = inkling_loop.bind(model, input_ids)
        if register:
            mask = visible(loop.hidden, register, loop.prelude_output)
            loop.prelude_output = loop.prelude_output * mask
            loop.blocks_before_core = loop.blocks_before_core * mask
    loop.start = loop.first_pass_state()
    return loop


def run(loop, passes: int, carry: CarryGate | None = None) -> list[torch.Tensor]:
    """The states of passes 1 to ``passes``."""
    state = loop.start
    states = [state]
    for _ in range(passes - 1):
        new = loop.step(state)
        if carry is not None:
            new = carry(state.float(), new.float())[0].to(new.dtype)
        state = new
        states.append(state)
    return states


def readout(loop, state: torch.Tensor, register: int = 0) -> torch.Tensor:
    """Logits from a state; the output layers do not read the register."""
    if register:
        mask = visible(loop.hidden, register, state)
        state = state * torch.cat([mask, mask])
    return loop.readout(state)
