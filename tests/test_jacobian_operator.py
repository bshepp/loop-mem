"""Jacobian of a map as a matrix-free linear operator, and its leading spectrum.

Expected values are derived by hand from maps whose Jacobian is known in closed form.
"""

import math

import numpy as np
import pytest
import torch

from loopmem.jacobian.operator import jacobian_operator, leading_eigenvalues, leading_singular_values


def _orthogonal(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    return q


def test_matvec_is_jacobian_times_vector():
    a = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
    op = jacobian_operator(lambda x: a @ x, torch.tensor([0.3, -0.7], dtype=torch.float64))
    assert op.shape == (2, 2)
    assert op.matvec(np.array([1.0, 1.0])).tolist() == pytest.approx([3.0, 3.0])


def test_rmatvec_is_transpose_jacobian_times_vector():
    a = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
    op = jacobian_operator(lambda x: a @ x, torch.tensor([0.3, -0.7], dtype=torch.float64))
    # A^T (1, 0) = first row of A
    assert op.rmatvec(np.array([1.0, 0.0])).tolist() == pytest.approx([2.0, 1.0])


def test_jacobian_is_taken_at_the_operating_point_for_a_nonlinear_map():
    # d/dx tanh(x) = 1 - tanh(x)^2 : equals 1 at x = 0 and 0.75 at x = atanh(0.5)
    x = torch.tensor([0.0, math.atanh(0.5)], dtype=torch.float64)
    op = jacobian_operator(torch.tanh, x)
    assert op.matvec(np.array([1.0, 1.0])).tolist() == pytest.approx([1.0, 0.75])


def test_rectangular_map_gives_a_rectangular_operator():
    a = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    op = jacobian_operator(lambda x: a @ x, torch.zeros(3, dtype=torch.float64))
    assert op.shape == (1, 3)
    assert op.rmatvec(np.array([2.0])).tolist() == pytest.approx([2.0, 4.0, 6.0])


def test_float32_map_is_driven_with_float64_vectors_from_scipy():
    a = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float32)
    op = jacobian_operator(lambda x: a @ x, torch.zeros(2, dtype=torch.float32))
    out = op.matvec(np.array([1.0, 1.0], dtype=np.float64))
    assert out.dtype == np.float64
    assert out.tolist() == pytest.approx([3.0, 3.0])


def test_leading_eigenvalues_recovers_a_complex_pair_and_a_real_mode_in_order_of_magnitude():
    # Block spectrum: 0.9*exp(+-i*pi/4), then 0.8, then 27 small real modes <= 0.3, hidden behind a rotation of basis.
    n = 30
    block = torch.zeros(n, n, dtype=torch.float64)
    c = 0.9 * math.cos(math.pi / 4)
    s = 0.9 * math.sin(math.pi / 4)
    block[0, 0], block[0, 1], block[1, 0], block[1, 1] = c, -s, s, c
    block[2, 2] = 0.8
    for i in range(3, n):
        block[i, i] = 0.3 * (n - i) / (n - 3)
    q = _orthogonal(n, seed=0)
    a = q @ block @ q.T

    op = jacobian_operator(lambda x: a @ x, torch.zeros(n, dtype=torch.float64))
    eig = leading_eigenvalues(op, k=3, seed=0)

    assert np.abs(eig).tolist() == pytest.approx([0.9, 0.9, 0.8], abs=1e-8)
    assert sorted(eig[:2].imag.tolist()) == pytest.approx([-0.6363961031, 0.6363961031], abs=1e-8)
    assert eig[:2].real.tolist() == pytest.approx([0.6363961031, 0.6363961031], abs=1e-8)
    assert eig[2].real == pytest.approx(0.8, abs=1e-8)
    assert abs(eig[2].imag) < 1e-8


def test_leading_singular_values_are_returned_largest_first():
    n = 12
    sigma = torch.tensor([3.0, 2.0] + [0.5] * (n - 2), dtype=torch.float64)
    a = _orthogonal(n, seed=1) @ torch.diag(sigma) @ _orthogonal(n, seed=2).T
    op = jacobian_operator(lambda x: a @ x, torch.zeros(n, dtype=torch.float64))
    assert leading_singular_values(op, k=2, seed=0).tolist() == pytest.approx([3.0, 2.0], abs=1e-8)
