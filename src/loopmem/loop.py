"""The loop interface every probe and intervention is written against.

A ``PassLoop`` is a looped model bound to one batch of inputs. Subclasses provide the pass map ``step`` on the
full-sequence state, the output layers ``readout``, the first state on the trajectory ``start`` and the pass index
of that state ``first_pass`` (0 if a state exists before the first pass, 1 if the first state is the output of pass 1).
States are ``[batch, positions, state_dim]``.
"""

from collections.abc import Callable

import torch

Edit = Callable[[torch.Tensor], torch.Tensor]


class PassLoop:
    start: torch.Tensor
    first_pass: int

    def step(self, state: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def readout(self, state: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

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
