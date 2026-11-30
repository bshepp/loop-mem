"""Synthetic maps of known class, at the state size of the toy models, for threshold fitting."""

import pytest
import torch

from loopmem.metrics.reference import reference_labels
from loopmem.toy.synthetic import make_system, run_system

EXPECTED = {"contraction": "converged", "cycle": "cyclic", "chaos": "chaotic"}


@pytest.mark.parametrize("kind", ["contraction", "cycle", "chaos"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference_run_confirms_the_class_each_system_was_built_to_have(kind, seed):
    system = make_system(kind, seed, dim=32)
    starts = system.starts(6, seed=seed, dtype=torch.float64)
    states = run_system(system, starts, 2048)
    twin = run_system(system, starts * (1 + 1e-8), 2048)
    labels, periods = reference_labels(states[-81:], twin[-81:])
    assert labels.tolist() == [EXPECTED[kind]] * 6
    if kind == "cycle":
        assert set(periods.tolist()) == {system.period}


@pytest.mark.parametrize("seed", [0, 1])
def test_drift_moves_at_constant_velocity(seed):
    system = make_system("drift", seed, dim=32)
    states = run_system(system, system.starts(4, seed=seed, dtype=torch.float64), 20)
    updates = states[1:] - states[:-1]
    assert torch.allclose(updates, updates[:1].expand_as(updates), atol=1e-12)
    assert system.label == "drifting"
    relative_speed = torch.linalg.vector_norm(updates[0], dim=-1) / torch.linalg.vector_norm(states[0], dim=-1)
    assert (relative_speed > 0.005).all() and (relative_speed < 0.2).all()


def test_systems_run_in_float32_and_differ_by_seed():
    a, b = make_system("contraction", 0, dim=32), make_system("contraction", 1, dim=32)
    starts = a.starts(3, seed=0, dtype=torch.float32)
    out = run_system(a, starts, 5)
    assert out.dtype == torch.float32 and out.shape == (6, 3, 32)
    assert not torch.allclose(out, run_system(b, starts, 5))
    assert torch.equal(out, run_system(make_system("contraction", 0, dim=32), starts, 5))


def test_cycles_cover_the_periods_the_classifier_looks_for():
    periods = {make_system("cycle", seed, dim=32).period for seed in range(40)}
    assert periods == set(range(2, 9))


def test_quasi_periodic_rotation_has_no_reference_label():
    system = make_system("quasi_periodic", 0, dim=32)
    starts = system.starts(3, seed=0, dtype=torch.float64)
    states, twin = run_system(system, starts, 2048), run_system(system, starts * (1 + 1e-8), 2048)
    labels, _ = reference_labels(states[-81:], twin[-81:])
    assert labels.tolist() == ["none"] * 3 and system.label == "none"
