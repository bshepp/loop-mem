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

from loopmem.loop import PassLoop


@dataclass
class Loop(PassLoop):
    model: torch.nn.Module
    context: torch.Tensor  # prelude output: re-injected (iter) or restarted from (msg)
    start: torch.Tensor  # first state on the trajectory
    first_pass: int  # pass index of ``start``

    def step(self, state: torch.Tensor) -> torch.Tensor:
        return self.model.step(state, self.context)

    def readout(self, state: torch.Tensor) -> torch.Tensor:
        return self.model.readout(state, self.context)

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
