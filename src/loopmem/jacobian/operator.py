"""The Jacobian of a map at an operating point as a matrix-free linear operator, and its leading spectrum.

The operator never materialises the Jacobian: ``J v`` is a forward-mode Jacobian-vector product and ``J^T u`` a
reverse-mode vector-Jacobian product. SciPy's ARPACK wrappers drive it in float64; vectors are converted to the
dtype and device of the operating point on the way in and back to float64 on the way out.
"""

from collections.abc import Callable

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, eigs, svds

Map = Callable[[torch.Tensor], torch.Tensor]


def jacobian_operator(f: Map, x: torch.Tensor) -> LinearOperator:
    """Linear operator for ``d f / d x`` evaluated at ``x``.

    ``f`` maps a tensor shaped like ``x`` to a tensor of any shape; both are flattened, so the operator has shape
    ``(f(x).numel(), x.numel())``.
    """
    x = x.detach()
    y = f(x).detach()

    def as_tensor(vec: np.ndarray, like: torch.Tensor) -> torch.Tensor:
        flat = np.asarray(vec, dtype=np.float64).reshape(like.shape)
        return torch.as_tensor(flat, dtype=like.dtype, device=like.device)

    def as_vector(t: torch.Tensor) -> np.ndarray:
        return t.detach().reshape(-1).to(torch.float64).cpu().numpy()

    def matvec(vec: np.ndarray) -> np.ndarray:
        _, tangent_out = torch.func.jvp(f, (x,), (as_tensor(vec, x),))
        return as_vector(tangent_out)

    def rmatvec(vec: np.ndarray) -> np.ndarray:
        _, pullback = torch.func.vjp(f, x)
        (cotangent_in,) = pullback(as_tensor(vec, y))
        return as_vector(cotangent_in)

    return LinearOperator((y.numel(), x.numel()), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)


def leading_eigenvalues(
    op: LinearOperator, k: int, *, seed: int = 0, ncv: int | None = None, tol: float = 0.0, maxiter: int | None = None
) -> np.ndarray:
    """The ``k`` eigenvalues of largest magnitude (implicitly restarted Arnoldi), sorted by decreasing magnitude."""
    v0 = np.random.default_rng(seed).standard_normal(op.shape[1])
    values = eigs(op, k=k, which="LM", v0=v0, ncv=ncv, tol=tol, maxiter=maxiter, return_eigenvectors=False)
    return values[np.argsort(-np.abs(values), kind="stable")]


def leading_singular_values(op: LinearOperator, k: int, *, seed: int = 0, tol: float = 0.0) -> np.ndarray:
    """The ``k`` largest singular values, largest first."""
    v0 = np.random.default_rng(seed).standard_normal(min(op.shape))
    values = svds(op, k=k, which="LM", v0=v0, tol=tol, return_singular_vectors=False)
    return np.sort(values)[::-1]
