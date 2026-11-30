"""One interface over both toy loops, so every probe is written once.

A ``Loop`` is a model bound to one batch of inputs. It exposes the pass map ``step`` on the full-sequence state, the
output layers ``readout``, and the first state on the trajectory:

- ``iter``: the trajectory is ``x_0, x_1, ...``; ``first_pass`` is 0 (a state exists before pass 1).
- ``msg``: the trajectory is ``S_1, S_2, ...``; ``first_pass`` is 1 (the first state is the output of pass 1, which
  reads no message).

States are ``[batch, positions, state_dim]``.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

Edit = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class Loop:
    model: torch.nn.Module
    context: torch.Tensor  # prelude output: re-injected (iter) or restarted from (msg)
    start: torch.Tensor  # first state on the trajectory
    first_pass: int  # pass index of ``start``

    def step(self, state: torch.Tensor) -> torch.Tensor:
        return self.model.step(state, self.context)

    def readout(self, state: torch.Tensor) -> torch.Tensor:
        return self.model.readout(state, self.context)

    def run(self, n_passes: int, edits: dict[int, Edit] | None = None) -> torch.Tensor:
        """States after passes ``first_pass..n_passes``, shape ``[n_passes - first_pass + 1, batch, positions, dim]``.

        ``edits[k]`` changes the state of pass k *as the next pass reads it*; the state recorded for pass k is the
        unedited one. To edit what the output layers read, apply the edit to the last state and call ``readout``.
        """
        edits = edits or {}
        state, states = self.start, [self.start]
        for k in range(self.first_pass, n_passes):
            state = self.step(edits[k](state) if k in edits else state)
            states.append(state)
        return torch.stack(states)

    def state_after(self, states: torch.Tensor, pass_k: int) -> torch.Tensor:
        """The state after pass ``pass_k`` from a tensor returned by ``run``."""
        return states[pass_k - self.first_pass]

    def position_map(self, state: torch.Tensor, position: int, row: int = 0) -> Callable[[torch.Tensor], torch.Tensor]:
        """The pass map restricted to one position of one prompt, every other position held at ``state``."""
        frozen = state.detach()
        select = torch.zeros(frozen.shape[1], 1, dtype=frozen.dtype, device=frozen.device)
        select[position] = 1.0

        def f(v: torch.Tensor) -> torch.Tensor:
            one = frozen[row] * (1 - select) + v * select  # out of place, so it can be differentiated in either mode
            return self.model.step(one[None], self.context[row : row + 1])[0, position]

        return f


@torch.no_grad()
def bind(model, fields: torch.Tensor, seed: int = 0, start: torch.Tensor | None = None) -> Loop:
    """Bind a toy model to a batch of inputs. ``seed`` fixes the noise start of ``iter``; ``start`` overrides it."""
    context = model.encode(fields)
    if model.cfg.arch == "iter":
        return Loop(model, context, model.initial_state(context, seed) if start is None else start, 0)
    if model.cfg.arch == "msg":
        return Loop(model, context, model.first_pass(context) if start is None else start, 1)
    raise ValueError(f"no loop in architecture {model.cfg.arch!r}")
