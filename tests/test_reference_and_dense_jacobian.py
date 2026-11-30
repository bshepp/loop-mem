"""Reference labels from long runs (the ground truth thresholds are fitted to) and the dense Jacobian."""

import math

import numpy as np
import torch

from loopmem.jacobian.dense import dense_jacobian, spectrum, spectrum_summary
from loopmem.jacobian.operator import jacobian_operator, leading_eigenvalues
from loopmem.metrics.reference import reference_labels


def iterate(step, x0: torch.Tensor, n: int) -> torch.Tensor:
    states = [x0]
    for _ in range(n):
        states.append(step(states[-1]))
    return torch.stack(states)


def rotation(degrees: float) -> torch.Tensor:
    a = math.radians(degrees)
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=torch.float64)


# --- reference labels --------------------------------------------------------------------------------------------


def test_reference_labels_on_systems_of_known_class():
    target = torch.tensor([1.0, -2.0], dtype=torch.float64)
    quarter, slow = rotation(90), rotation(37)
    systems = {
        "converged": (lambda x: target + 0.9 * (x - target), torch.zeros(2, dtype=torch.float64)),
        "cyclic": (lambda x: quarter @ x, torch.tensor([1.0, 0.3], dtype=torch.float64)),
        "chaotic": (lambda x: 4.0 * x * (1.0 - x), torch.tensor([0.123, 0.456], dtype=torch.float64)),
        # a rotation with no short period: bounded, never settles, twin stays close. No reference label.
        "none": (lambda x: slow @ x, torch.tensor([1.0, 0.3], dtype=torch.float64)),
    }
    runs = {name: iterate(f, x0, 600) for name, (f, x0) in systems.items()}
    twins = {name: iterate(f, x0 * (1 + 1e-8) + 1e-9, 600) for name, (f, x0) in systems.items()}
    states = torch.stack(list(runs.values()), dim=1)
    twin = torch.stack(list(twins.values()), dim=1)
    labels, periods = reference_labels(states, twin)
    assert labels.tolist() == list(systems)
    assert periods.tolist() == [1, 4, 0, 0]


def test_a_slowly_converging_system_is_not_called_converged_before_it_is():
    target = torch.tensor([1.0, -2.0], dtype=torch.float64)
    step = lambda x: target + 0.99 * (x - target)
    short = iterate(step, torch.zeros(2, dtype=torch.float64), 600)[:, None]  # still moving by 1e-5 per step
    labels, _ = reference_labels(short, short + 1e-9)
    assert labels.tolist() == ["none"]
    long = iterate(step, torch.zeros(2, dtype=torch.float64), 4000)[:, None]
    labels, _ = reference_labels(long, long + 1e-9)
    assert labels.tolist() == ["converged"]


# --- dense Jacobian ----------------------------------------------------------------------------------------------


def test_dense_jacobian_of_a_known_map():
    matrix = torch.randn(5, 5, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    f = lambda x: torch.tanh(matrix @ x)
    x = torch.randn(5, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    expected = (1 - torch.tanh(matrix @ x) ** 2)[:, None] * matrix
    assert torch.allclose(dense_jacobian(f, x), expected, atol=1e-12)


def test_dense_jacobian_flattens_structured_states():
    f = lambda x: x.flip(0) * 2.0  # [positions, dim] -> same shape
    x = torch.arange(6, dtype=torch.float64).reshape(3, 2)
    jac = dense_jacobian(f, x)
    assert jac.shape == (6, 6)
    v = torch.randn(3, 2, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    assert torch.allclose(jac @ v.reshape(-1), f(v).reshape(-1))


def test_dense_spectrum_agrees_with_arnoldi_on_the_leading_eigenvalues():
    g = torch.Generator().manual_seed(3)
    matrix = torch.randn(40, 40, generator=g, dtype=torch.float64) / math.sqrt(40)
    f = lambda x: torch.tanh(matrix @ x)
    x = 0.1 * torch.randn(40, generator=g, dtype=torch.float64)
    dense = spectrum(dense_jacobian(f, x))
    assert np.all(np.diff(np.abs(dense)) <= 1e-12)  # sorted by decreasing modulus
    arnoldi = leading_eigenvalues(jacobian_operator(f, x), k=6, tol=1e-10)
    assert np.allclose(np.sort_complex(arnoldi), np.sort_complex(dense[:6]), atol=1e-7)


def test_spectrum_summary_counts_the_bands_the_brief_asks_for():
    values = np.array([1.2, 0.97 + 0.1j, 0.97 - 0.1j, 0.99, 0.93, 0.5, -0.2])
    summary = spectrum_summary(values)
    assert summary["above_1"] == 1
    assert summary["above_0.9"] == 5
    assert summary["complex_near_unit_circle"] == 2  # |0.97 +- 0.1i| = 0.975: within 0.05 of the circle, and complex
    assert summary["real_near_plus_1"] == 1  # 0.99
    assert math.isclose(summary["spectral_radius"], 1.2)
