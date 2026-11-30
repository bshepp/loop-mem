"""Linear probes with a shuffled-label control, and subspace tools with a variance-matched random control."""

import torch

from loopmem.interventions.subspace import (
    captured_variance,
    matched_random_subspace,
    orthonormalise,
    project,
    replace_component,
)
from loopmem.probes.linear import fit_probe, probe_selectivity


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def clustered(n: int, n_classes: int, dim: int, seed: int, noise: float = 0.3):
    """Points around class centres that live in a random (n_classes - 1)-dimensional affine subspace."""
    g = gen(seed)
    centres = torch.randn(n_classes, dim, generator=gen(100))  # same centres for every seed
    y = torch.randint(0, n_classes, (n,), generator=g)
    return centres[y] + noise * torch.randn(n, dim, generator=g), y


# --- probes ------------------------------------------------------------------------------------------------------


def test_probe_reads_a_linearly_coded_variable_and_selectivity_is_high():
    x_fit, y_fit = clustered(2000, 6, 24, seed=1)
    x_test, y_test = clustered(1000, 6, 24, seed=2)
    result = probe_selectivity(x_fit, y_fit, x_test, y_test, n_classes=6, generator=gen())
    assert result["accuracy"] > 0.97
    assert result["control_accuracy"] < 0.3  # chance is 1/6
    assert result["selectivity"] > 0.7


def test_probe_finds_nothing_when_labels_are_unrelated_to_the_state():
    x_fit, _ = clustered(2000, 6, 24, seed=1)
    x_test, _ = clustered(1000, 6, 24, seed=2)
    y_fit = torch.randint(0, 6, (2000,), generator=gen(3))
    y_test = torch.randint(0, 6, (1000,), generator=gen(4))
    result = probe_selectivity(x_fit, y_fit, x_test, y_test, n_classes=6, generator=gen())
    assert abs(result["accuracy"] - 1 / 6) < 0.06
    assert abs(result["selectivity"]) < 0.08


def test_probe_subspace_holds_the_decodable_information():
    x_fit, y_fit = clustered(2000, 6, 24, seed=1)
    x_test, y_test = clustered(1000, 6, 24, seed=2)
    probe = fit_probe(x_fit, y_fit, n_classes=6)
    basis = probe.subspace()
    assert basis.shape == (5, 24)  # six classes differ along at most five directions
    assert torch.allclose(basis @ basis.T, torch.eye(5, dtype=basis.dtype), atol=1e-5)
    mean = x_fit.mean(0)
    inside = mean + project(x_test - mean, basis)
    outside = x_test - project(x_test - mean, basis)
    assert probe.accuracy(inside, y_test) > 0.97  # keeping only the subspace keeps the variable
    assert probe.accuracy(outside, y_test) < 0.4  # removing it leaves the probe near chance


# --- subspace tools ----------------------------------------------------------------------------------------------


def test_orthonormalise_and_project():
    vectors = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]])  # rank two
    basis = orthonormalise(vectors)
    assert basis.shape == (2, 3)
    assert torch.allclose(basis @ basis.T, torch.eye(2), atol=1e-6)
    x = torch.tensor([[3.0, -2.0, 5.0]])
    assert torch.allclose(project(x, basis), torch.tensor([[3.0, -2.0, 0.0]]), atol=1e-6)


def test_replace_component_swaps_only_the_subspace_part():
    basis = orthonormalise(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    x = torch.tensor([[1.0, 2.0, 3.0]])
    donor = torch.tensor([[7.0, 8.0, 9.0]])
    assert torch.allclose(replace_component(x, basis, donor), torch.tensor([[7.0, 8.0, 3.0]]))
    assert torch.allclose(replace_component(x, basis, x), x)


def test_matched_random_subspace_has_the_same_dimension_and_variance_but_is_a_different_subspace():
    g = gen(5)
    scales = torch.logspace(1, -2, 40)  # a steep spectrum, as in real activations
    rotation = torch.linalg.qr(torch.randn(40, 40, generator=g))[0]
    data = (torch.randn(5000, 40, generator=g) * scales) @ rotation
    cov = torch.cov(data.T)
    # a candidate of middling variance: three directions among principal components 4..12
    eigvec = torch.linalg.eigh(cov)[1].flip(-1)
    candidate = orthonormalise((eigvec[:, [4, 7, 11]] + 0.2 * eigvec[:, [5, 8, 12]]).T)
    target = captured_variance(cov, candidate)

    one = matched_random_subspace(cov, candidate, gen(6))
    two = matched_random_subspace(cov, candidate, gen(7))
    for basis in (one, two):
        assert basis.shape == candidate.shape
        assert torch.allclose(basis @ basis.T, torch.eye(3), atol=1e-5)
        assert torch.allclose(captured_variance(cov, basis), target, rtol=1e-3)
    overlap = lambda a, b: float((a @ b.T).pow(2).sum() / a.shape[0])  # 1 = same subspace, 0 = orthogonal
    assert overlap(one, candidate) < 0.5 and overlap(two, candidate) < 0.5
    assert overlap(one, two) < 0.5
    assert torch.equal(matched_random_subspace(cov, candidate, gen(6)), one)


def test_matched_random_subspace_reports_when_the_variance_cannot_be_matched():
    cov = torch.diag(torch.tensor([100.0, 1.0, 1.0, 1.0]))
    top = torch.tensor([[1.0, 0.0, 0.0, 0.0]])  # the only direction with that much variance
    basis = matched_random_subspace(cov, top, gen(8))
    # the only way to match is to return (nearly) the same direction; the caller can see that from the overlap
    assert torch.allclose(captured_variance(cov, basis), torch.tensor(100.0), rtol=1e-3)
    assert float((basis @ top.T).abs()) > 0.99


# --- non-linear probe ---------------------------------------------------------------------------------------------


def parity_coded(n: int, seed: int):
    """A binary variable that is the product of two coordinates' signs: present, but not linearly readable."""
    x = torch.randn(n, 12, generator=gen(seed))
    return x, ((x[:, 0] > 0) ^ (x[:, 1] > 0)).long()


def test_mlp_probe_reads_what_a_linear_probe_cannot_and_the_control_stays_at_chance():
    from loopmem.probes.linear import mlp_probe_selectivity

    x_fit, y_fit = parity_coded(4000, seed=1)
    x_test, y_test = parity_coded(1000, seed=2)
    linear = probe_selectivity(x_fit, y_fit, x_test, y_test, n_classes=2, generator=gen())
    assert abs(linear["accuracy"] - 0.5) < 0.08
    mlp = mlp_probe_selectivity(x_fit, y_fit, x_test, y_test, n_classes=2, generator=gen(), seed=0)
    assert mlp["accuracy"] > 0.9
    assert abs(mlp["control_accuracy"] - 0.5) < 0.08
    assert mlp["selectivity"] > 0.35


def test_mlp_probe_is_reproducible_from_its_seed():
    from loopmem.probes.linear import mlp_probe_selectivity

    x_fit, y_fit = parity_coded(1000, seed=1)
    x_test, y_test = parity_coded(500, seed=2)
    one = mlp_probe_selectivity(x_fit, y_fit, x_test, y_test, n_classes=2, generator=gen(), seed=3)
    two = mlp_probe_selectivity(x_fit, y_fit, x_test, y_test, n_classes=2, generator=gen(), seed=3)
    assert one == two
