"""Subspace tools shared by every intervention: projection, replacement, and the matched random control.

A subspace is an orthonormal basis ``[k, dim]`` (rows are directions). States are ``[..., dim]``.

The brief requires every subspace intervention to be reported next to "a random subspace of matched dimension and
matched variance". ``matched_random_subspace`` builds one: random directions, each tilted just enough towards a
high- or low-variance direction that the variance it captures equals that of the corresponding candidate direction.
"""

import torch


def orthonormalise(vectors: torch.Tensor, tol: float = 1e-6) -> torch.Tensor:
    """Orthonormal basis ``[rank, dim]`` of the row space of ``vectors``; directions below ``tol`` (relative) are dropped."""
    _, s, vh = torch.linalg.svd(vectors, full_matrices=False)
    return vh[s > tol * s.max()]


def project(x: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Component of ``x`` inside the subspace. The basis is used in the dtype and on the device of ``x``."""
    basis = basis.to(x)
    return (x @ basis.T) @ basis


def replace_component(x: torch.Tensor, basis: torch.Tensor, donor: torch.Tensor) -> torch.Tensor:
    """``x`` with its subspace component replaced by the donor's.

    With the dataset mean as donor this is mean ablation; with another sample's state it is resample ablation, or the
    swap of the swap test.
    """
    return x + project(donor - x, basis)


def captured_variance(cov: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Total variance of the data inside the subspace: ``trace(B cov B^T)``."""
    return torch.einsum("kd,de,ke->", basis, cov, basis)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v)


def matched_random_subspace(cov: torch.Tensor, candidate: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """A random subspace with the candidate's dimension and the candidate's captured variance.

    Direction by direction: the i-th direction of the result captures the same variance as the i-th principal
    direction of the data inside the candidate. Each is a random direction orthogonal to the ones already chosen,
    mixed with the highest- or lowest-variance direction still available by exactly the amount that hits the target.
    If no direction with that much variance is left, the highest-variance one is used; the caller can detect a forced
    choice from the overlap with the candidate.
    """
    dim, dtype = cov.shape[0], cov.dtype
    targets = torch.linalg.eigvalsh(candidate @ cov @ candidate.T).flip(0)  # variances inside the candidate, largest first
    chosen: list[torch.Tensor] = []
    for target in targets:
        if chosen:  # orthonormal basis of the complement of what is already chosen
            complement = torch.linalg.svd(torch.stack(chosen), full_matrices=True)[2][len(chosen) :]
        else:
            complement = torch.eye(dim, dtype=dtype)
        inner = complement @ cov @ complement.T
        values, vectors = torch.linalg.eigh(inner)
        g = _unit(torch.randn(complement.shape[0], generator=generator, dtype=torch.float64).to(dtype))
        variance = lambda v: float(v @ inner @ v)
        anchor = vectors[:, -1] if variance(g) < target else vectors[:, 0]
        low, high = 0.0, 1.0  # share of the anchor in the mix; variance moves monotonically from g's to the anchor's
        towards_more = variance(anchor) > variance(g)
        for _ in range(60):
            mid = 0.5 * (low + high)
            v = variance(_unit((1 - mid) * g + mid * anchor))
            if (v < target) == towards_more:
                low = mid
            else:
                high = mid
        direction = _unit((1 - high) * g + high * anchor) if _reachable(target, values) else anchor
        chosen.append(_unit(direction @ complement))
    return torch.stack(chosen)


def _reachable(target: torch.Tensor, available: torch.Tensor) -> bool:
    return bool(available[0] <= target <= available[-1])
