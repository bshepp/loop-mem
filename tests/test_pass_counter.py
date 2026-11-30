"""Finding the directions that tell passes apart, on data where those directions are known."""

import torch

from loopmem.interventions.subspace import project
from loopmem.probes import pass_counter as pc
from loopmem.probes.linear import probe_selectivity

DIM, CLASSES = 40, 3


def _data(n_per_class: int, copies: int, seed: int):
    """Class k is written, with a large margin, in ``copies`` separate pairs of coordinates; the rest is noise."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(CLASSES).repeat_interleave(n_per_class)
    x = torch.randn(len(y), DIM, generator=g)
    codes = torch.tensor([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
    for c in range(copies):
        x[:, 2 * c : 2 * c + 2] = codes[y] + 0.3 * torch.randn(len(y), 2, generator=g)
    return x, y


def test_prompts_are_split_whole_and_the_split_is_reproducible():
    ids = [f"p{i}" for i in range(50)]
    fit, test = pc.split_by_prompt(ids, test_share=0.3, seed=0)
    assert set(fit) | set(test) == set(ids) and not set(fit) & set(test)
    assert len(test) == 15
    assert (fit, test) == pc.split_by_prompt(list(reversed(ids)), test_share=0.3, seed=0)  # the order given does not matter
    assert test != pc.split_by_prompt(ids, test_share=0.3, seed=1)[1]


def test_class_mean_directions_span_the_differences_of_the_class_means():
    x, y = _data(200, copies=1, seed=0)
    basis = pc.class_mean_directions(x, y, CLASSES)
    assert basis.shape == (2, DIM)
    torch.testing.assert_close(basis @ basis.T, torch.eye(2), rtol=0, atol=1e-5)
    inside = basis[:, :2].square().sum()  # the code lives in coordinates 0 and 1
    assert inside > 1.95


def test_one_round_removes_a_code_written_once():
    fit, test = _data(300, copies=1, seed=0), _data(100, copies=1, seed=1)
    out = pc.iterated_probe_subspace(*fit, *test, CLASSES, rounds=3, generator=torch.Generator().manual_seed(0))
    accuracy = [r["accuracy"] for r in out["rounds"]]
    assert accuracy[0] > 0.99 and max(accuracy[1:]) < 0.5  # chance is one third
    assert [r["dimension_removed_before"] for r in out["rounds"]] == [0, 2, 4]
    first = out["bases"][0]
    assert first.shape == (2, DIM) and first[:, :2].square().sum() > 1.9  # the first round finds the code's coordinates
    assert out["rounds"][0]["selectivity"] > 0.5 and abs(out["rounds"][1]["selectivity"]) < 0.2
    assert pc.rounds_needed(out["rounds"], selectivity_below=0.2) == 1


def _data_with_shared_noise(n_per_class: int, seed: int):
    """The code sits in coordinates 0 and 1 under strong noise, and coordinates 2 and 3 hold a copy of that noise:
    the best probe reads the difference, which is not the direction along which the class means differ."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(CLASSES).repeat_interleave(n_per_class)
    x = torch.randn(len(y), DIM, generator=g)
    codes = torch.tensor([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    shared = 2.0 * torch.randn(len(y), 2, generator=g)
    x[:, 0:2] = codes[y] + shared + 0.3 * torch.randn(len(y), 2, generator=g)
    x[:, 2:4] = shared + 0.3 * torch.randn(len(y), 2, generator=g)
    return x, y


def test_probe_directions_can_leave_the_code_behind_and_class_mean_directions_do_not():
    fit, test = _data_with_shared_noise(300, seed=0), _data_with_shared_noise(100, seed=1)
    g = torch.Generator().manual_seed(0)
    out = pc.iterated_probe_subspace(*fit, *test, CLASSES, rounds=3, generator=g)
    accuracy = [r["accuracy"] for r in out["rounds"]]
    assert accuracy[0] > 0.98
    assert min(accuracy[1:]) > 0.42  # chance is one third: removing what the probes read has not removed the code
    assert pc.rounds_needed(out["rounds"], selectivity_below=0.5) == 1
    assert pc.rounds_needed(out["rounds"], selectivity_below=-1.0) is None
    assert out["bases"][1].shape == (4, DIM)
    torch.testing.assert_close(out["bases"][1] @ out["bases"][1].T, torch.eye(4), rtol=0, atol=1e-4)

    means = pc.class_mean_directions(*fit, CLASSES)
    assert means[:, :2].square().sum() > 1.9  # the class means differ along coordinates 0 and 1 only
    (x_fit, y_fit), (x_test, y_test) = fit, test
    after = probe_selectivity(x_fit - project(x_fit, means), y_fit, x_test - project(x_test, means), y_test, CLASSES, g)
    assert after["accuracy"] < 0.4  # with equal class means no linear probe is left anything to read
