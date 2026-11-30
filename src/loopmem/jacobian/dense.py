"""The full Jacobian of a map at an operating point, and its whole spectrum.

Feasible when the state has a few thousand dimensions: the toy models always, one position of Huginn (5,280) or of
Inkling's pair of block sums (4,608) on a GPU. It gives every eigenvalue exactly, where Arnoldi gives the leading few
and may not converge when they are clustered (NOTES/decisions.md, D19).
"""

from collections.abc import Callable

import numpy as np
import torch

Map = Callable[[torch.Tensor], torch.Tensor]


def dense_jacobian(f: Map, x: torch.Tensor, chunk_size: int | None = 256) -> torch.Tensor:
    """``d f / d x`` at ``x`` as a matrix ``[f(x).numel(), x.numel()]``; input and output are flattened."""
    shape = x.shape

    def flat(v: torch.Tensor) -> torch.Tensor:
        return f(v.reshape(shape)).reshape(-1)

    return torch.func.jacrev(flat, chunk_size=chunk_size)(x.detach().reshape(-1)).detach()


def spectrum(jacobian: torch.Tensor) -> np.ndarray:
    """All eigenvalues, sorted by decreasing modulus. Computed in float64."""
    values = np.linalg.eigvals(jacobian.detach().to(torch.float64).cpu().numpy())
    return values[np.argsort(-np.abs(values), kind="stable")]


def spectrum_summary(values: np.ndarray, near: float = 0.05, imaginary_tolerance: float = 1e-9) -> dict:
    """The counts the brief asks for: eigenvalues above 0.9 in modulus, complex ones near the unit circle, above 1.

    "Near" means modulus within ``near`` of 1 (``thresholds.yaml``, ``selection_rule.jacobian``). ``real_near_plus_1``
    counts real positive eigenvalues within ``near`` of +1: the signature of a held continuous value.
    """
    modulus = np.abs(values)
    is_complex = np.abs(values.imag) > imaginary_tolerance
    return {
        "spectral_radius": float(modulus.max()),
        "above_1": int((modulus > 1).sum()),
        "above_0.9": int((modulus > 0.9).sum()),
        "complex_near_unit_circle": int((is_complex & (np.abs(modulus - 1) <= near)).sum()),
        "real_near_plus_1": int((~is_complex & (values.real > 0) & (np.abs(values.real - 1) <= near)).sum()),
    }
