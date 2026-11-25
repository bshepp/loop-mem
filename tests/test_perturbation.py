"""Perturbation growth through one application of a map (LOOPMEM.md section 5).

ratio = |f(x + d) - f(x)| / |d| for a small random d. Below 1 is contraction.
"""

import pytest
import torch

from loopmem.metrics.perturbation import perturbation_ratio, random_perturbation


def test_random_perturbation_has_norm_relative_to_the_state():
    x = torch.tensor([3.0, 4.0], dtype=torch.float64)  # |x| = 5
    d = random_perturbation(x, rel_eps=0.1, generator=torch.Generator().manual_seed(0))
    assert d.shape == x.shape
    assert torch.linalg.vector_norm(d).item() == pytest.approx(0.5)


def test_random_perturbation_is_scaled_per_position_along_the_last_axis():
    # Two positions with norms 5 and 10: each perturbation row is 10% of its own row's norm.
    x = torch.tensor([[3.0, 4.0], [6.0, 8.0]], dtype=torch.float64)
    d = random_perturbation(x, rel_eps=0.1, generator=torch.Generator().manual_seed(0))
    assert torch.linalg.vector_norm(d, dim=-1).tolist() == pytest.approx([0.5, 1.0])


def test_ratio_of_a_uniform_contraction_is_its_factor():
    x = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    ratios = perturbation_ratio(lambda v: 0.5 * v, x, rel_eps=1e-2, n_samples=3, generator=torch.Generator().manual_seed(0))
    assert ratios.shape == (3,)
    assert ratios.tolist() == pytest.approx([0.5, 0.5, 0.5])


def test_ratio_of_a_rotation_is_one():
    rot = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    x = torch.tensor([0.3, 0.4], dtype=torch.float64)
    ratios = perturbation_ratio(lambda v: rot @ v, x, rel_eps=1e-2, n_samples=2, generator=torch.Generator().manual_seed(1))
    assert ratios.tolist() == pytest.approx([1.0, 1.0])


def test_same_seed_gives_the_same_perturbations():
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    f = torch.tanh
    a = perturbation_ratio(f, x, rel_eps=1e-2, n_samples=4, generator=torch.Generator().manual_seed(7))
    b = perturbation_ratio(f, x, rel_eps=1e-2, n_samples=4, generator=torch.Generator().manual_seed(7))
    assert a.tolist() == b.tolist()
    # ...and the samples differ from each other, so the seed is actually being consumed
    assert len(set(a.tolist())) == 4
