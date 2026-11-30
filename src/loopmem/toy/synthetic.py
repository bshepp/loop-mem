"""Synthetic maps whose trajectory class is known by construction, at the state size of the toy models.

They supply the classes that trained toy models may not: a neutral cycle of every period the classifier looks for,
steady drift at any window, and chaos. Parameters are held in float64 and cast to the dtype of the state, so the same
system serves the float64 reference run and the float32 run the classifier sees.

- ``contraction``: ``x -> t + rho (x - t) Q`` with ``Q`` orthogonal, ``rho`` between 0.3 and 0.97. Converges to ``t``,
  spiralling.
- ``cycle``: rotations by multiples of ``2 pi / p`` in a few random planes (at least one by exactly ``2 pi / p``) and a
  contraction of everything else. Period ``p`` between 2 and 8.
- ``drift``: ``x -> x + v``. Labelled drifting by construction.
- ``chaos``: ``x -> tanh(g W x)`` with a random matrix at gain ``g`` well above 1.
- ``quasi_periodic``: rotations by angles that are not rational fractions of a turn. Bounded, never settles, never
  recurs, twin stays close: no reference label. Used to see what the classifier says when none of the classes applies.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

KINDS = ("contraction", "cycle", "drift", "chaos", "quasi_periodic")
LABELS = {"contraction": "converged", "cycle": "cyclic", "drift": "drifting", "chaos": "chaotic", "quasi_periodic": "none"}


@dataclass
class SyntheticSystem:
    kind: str
    seed: int
    dim: int
    step: Callable[[torch.Tensor], torch.Tensor]
    period: int = 0

    @property
    def label(self) -> str:
        return LABELS[self.kind]

    @property
    def name(self) -> str:
        return f"synthetic-{self.kind}-s{self.seed}"

    def starts(self, n: int, seed: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.randn(n, self.dim, generator=torch.Generator().manual_seed(1_000 + seed), dtype=torch.float64).to(dtype)


def _orthogonal(dim: int, g: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def _plane_rotations(dim: int, angles: list[float], shrink: float, g: torch.Generator) -> torch.Tensor:
    """A matrix that rotates by ``angles`` in as many random orthogonal planes and scales the rest by ``shrink``."""
    basis = _orthogonal(dim, g)
    core = shrink * torch.eye(dim, dtype=torch.float64)
    for i, angle in enumerate(angles):
        c, s = math.cos(angle), math.sin(angle)
        core[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    return basis @ core @ basis.T


def make_system(kind: str, seed: int, dim: int = 64) -> SyntheticSystem:
    g = torch.Generator().manual_seed(seed * 7919 + KINDS.index(kind))
    uniform = lambda low, high: low + (high - low) * float(torch.rand(1, generator=g, dtype=torch.float64))
    period = 0
    if kind == "contraction":
        target = torch.randn(dim, generator=g, dtype=torch.float64)
        matrix = uniform(0.3, 0.97) * _orthogonal(dim, g)
        step = lambda x: target.to(x) + (x - target.to(x)) @ matrix.to(x).T
    elif kind == "cycle":
        period = 2 + seed % 7  # 2..8, every period the classifier looks for
        multiples = [1] + [int(torch.randint(1, period, (1,), generator=g)) for _ in range(2)]
        matrix = _plane_rotations(dim, [2 * math.pi * m / period for m in multiples], 0.5, g)
        step = lambda x: x @ matrix.to(x).T
    elif kind == "drift":
        direction = torch.randn(dim, generator=g, dtype=torch.float64)
        velocity = direction / torch.linalg.vector_norm(direction) * uniform(0.01, 0.1) * math.sqrt(dim)
        step = lambda x: x + velocity.to(x)
    elif kind == "chaos":
        matrix = uniform(2.5, 6.0) * torch.randn(dim, dim, generator=g, dtype=torch.float64) / math.sqrt(dim)
        step = lambda x: torch.tanh(x @ matrix.to(x).T)
    elif kind == "quasi_periodic":
        angles = [uniform(0.3, 2.8) for _ in range(3)]
        matrix = _plane_rotations(dim, angles, 0.5, g)
        step = lambda x: x @ matrix.to(x).T
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return SyntheticSystem(kind, seed, dim, step, period)


@torch.no_grad()
def run_system(system: SyntheticSystem, starts: torch.Tensor, n_passes: int) -> torch.Tensor:
    """Trajectories ``[n_passes + 1, n, dim]`` from ``starts`` ``[n, dim]``."""
    states = [starts]
    for _ in range(n_passes):
        states.append(system.step(states[-1]))
    return torch.stack(states)
