"""Perturbation growth through one application of a map (LOOPMEM.md section 5).

Add a small random perturbation to the state, apply the map once, and report the ratio of output difference to input
difference. Below 1 is contraction.
"""

from collections.abc import Callable

import torch

Map = Callable[[torch.Tensor], torch.Tensor]


def random_perturbation(x: torch.Tensor, rel_eps: float, generator: torch.Generator) -> torch.Tensor:
    """Gaussian direction scaled so that each vector along the last axis has norm ``rel_eps * |x|`` of its own row.

    For a half-precision state the direction is drawn and scaled in float32 and rounded at the end, so that a seed
    gives the float32 perturbation rounded, not a different draw."""
    wide = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    direction = torch.randn(x.shape, generator=generator, dtype=wide).to(x.device)
    direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    return (direction * rel_eps * torch.linalg.vector_norm(x.to(wide), dim=-1, keepdim=True)).to(x.dtype)


def perturbation_ratio(
    f: Map, x: torch.Tensor, rel_eps: float, n_samples: int, generator: torch.Generator
) -> torch.Tensor:
    """``|f(x + d) - f(x)| / |d|`` for ``n_samples`` independent perturbations ``d``. Shape ``[n_samples]``.

    Norms are taken over the whole state, so for a multi-position state this is the growth of the full perturbation.
    """
    base = f(x)
    ratios = []
    for _ in range(n_samples):
        d = random_perturbation(x, rel_eps, generator)
        ratios.append(torch.linalg.vector_norm(f(x + d) - base) / torch.linalg.vector_norm(d))
    return torch.stack(ratios)
