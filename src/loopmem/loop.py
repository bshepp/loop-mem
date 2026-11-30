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

    def run(self, n_passes: int, edits: dict[int, Edit] | None = None, clean: torch.Tensor | None = None) -> torch.Tensor:
        """States after passes ``first_pass..n_passes``, shape ``[n_passes - first_pass + 1, batch, positions, dim]``.

        ``edits[k]`` changes the state of pass k *as the next pass reads it*; the state recorded for pass k is the
        unedited one. To edit what the output layers read, apply the edit to the last state and call ``readout``.

        ``clean`` is an unedited run of this loop, if the caller has one: the passes up to the first edited one are
        taken from it instead of being run again. The loop is deterministic, so the result is the same.
        """
        edits = edits or {}
        state, states, first = self.start, [self.start], self.first_pass
        if clean is not None:
            first = min(min(edits, default=n_passes), n_passes)  # the first pass whose state is read edited
            states = list(clean[: first - self.first_pass + 1])
            state = states[-1]
        for k in range(first, n_passes):
            state = self.step(edits[k](state) if k in edits else state)
            states.append(state)
        return torch.stack(states)

    def state_after(self, states: torch.Tensor, pass_k: int) -> torch.Tensor:
        """The state after pass ``pass_k`` from a tensor returned by ``run``."""
        return states[pass_k - self.first_pass]

    def position_map(self, state: torch.Tensor, position: int, row: int = 0) -> Callable[[torch.Tensor], torch.Tensor]:
        """The pass map restricted to one position of one prompt, every other position held at ``state``.

        Returns ``f(v)``: the next state at that position when the state there is ``v``. Differentiable in either mode.
        """
        frozen = state.detach()
        select = torch.zeros(frozen.shape[0], frozen.shape[1], 1, dtype=frozen.dtype, device=frozen.device)
        select[row, position] = 1.0

        def f(v: torch.Tensor) -> torch.Tensor:
            mixed = frozen * (1 - select) + v * select  # out of place, so it can be differentiated in either mode
            return self.step(mixed)[row, position]

        return f

