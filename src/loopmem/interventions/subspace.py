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


def principal_coordinates(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The decomposition ``matched_random_subspaces`` works in: variances (smallest first, floored at zero) and the
    principal directions as columns, in float64. Worth computing once when many candidates share a covariance."""
    spectrum, principal = torch.linalg.eigh(cov.double())
    return spectrum.clamp(min=0.0), principal


def matched_random_subspaces(
    cov: torch.Tensor, candidate: torch.Tensor, n: int, generator: torch.Generator, margin: int = 8, decomposition: tuple | None = None
) -> list[torch.Tensor]:
    """``n`` random subspaces with the candidate's dimension and captured variance, direction by direction, as
    ``matched_random_subspace`` gives one, at a cost that allows states of a few thousand dimensions.

    The covariance is decomposed once and everything is done in its principal coordinates, where a variance is a
    weighted sum of squares. Each direction is a random direction orthogonal to the ones already chosen, mixed with
    an anchor by exactly the amount that hits the target variance. The anchor is the direction of most variance
    (least, when less is wanted) orthogonal to the chosen ones within the span of the leading (trailing) principal
    directions, ``margin`` more of them than directions chosen so far; ``matched_random_subspace`` searches the whole
    space, which needs a decomposition per direction. When even the anchor does not reach the target, the anchor is
    used and the caller can see the forced choice from the overlap with the candidate. ``decomposition`` is
    ``principal_coordinates(cov)`` if the caller already has it.
    """
    c, basis = cov.double(), candidate.double()
    dim = c.shape[0]
    targets = torch.linalg.eigvalsh(basis @ c @ basis.T).flip(0)  # variances inside the candidate, largest first
    spectrum, principal = decomposition or principal_coordinates(c)  # smallest variance first; columns are directions
    variance = lambda y: float((spectrum * y * y).sum())  # noqa: E731  (of a unit vector in principal coordinates)

    def anchor(chosen: torch.Tensor, more: bool) -> torch.Tensor:
        m = min(len(chosen) + margin, dim)
        ends = torch.zeros(m, dim, dtype=torch.float64)
        ends[torch.arange(m), (dim - 1 - torch.arange(m)) if more else torch.arange(m)] = 1.0
        span = orthonormalise(ends - (ends @ chosen.T) @ chosen)  # what those directions leave outside the chosen ones
        vectors = torch.linalg.eigh((span * spectrum) @ span.T)[1]
        return _unit((vectors[:, -1] if more else vectors[:, 0]) @ span)

    out = []
    for _ in range(n):
        chosen = torch.zeros(0, dim, dtype=torch.float64)
        for target in targets.tolist():
            g = torch.randn(dim, generator=generator, dtype=torch.float64)
            g = _unit(g - (g @ chosen.T) @ chosen)
            more = variance(g) < target
            a = anchor(chosen, more)
            if (variance(a) < target) if more else (variance(a) > target):
                direction = a
            else:
                low, high = 0.0, 1.0  # share of the anchor in the mix
                for _ in range(60):
                    mid = 0.5 * (low + high)
                    if (variance(_unit((1 - mid) * g + mid * a)) < target) == more:
                        low = mid
                    else:
                        high = mid
                direction = _unit((1 - high) * g + high * a)
            chosen = torch.cat([chosen, _unit(direction - (direction @ chosen.T) @ chosen)[None]])
        out.append((chosen @ principal.T).to(cov.dtype))
    return out
