"""Phase 1 analysis helpers on small untrained models: shapes, bookkeeping, and agreement with direct runs."""

import numpy as np
import pytest
import torch

from loopmem.toy.analysis import collect_states, generator, labelled_sets, load, reference_run, tail_of_run, window_run
from loopmem.toy.loops import bind
from loopmem.toy.models import build_model
from loopmem.toy.train import TrainSpec, save_checkpoint


def checkpoint(tmp_path, task: str, arch: str, **task_args):
    spec = TrainSpec(
        id=f"{task}-{arch}", task=task, arch=arch, variant="sampled", seed=0, task_args=task_args,
        model_args={"d_model": 16, "n_heads": 2}, n_max=6,
    )  # fmt: skip
    torch.manual_seed(0)
    model = build_model(spec.model_config())
    path = tmp_path / f"{spec.id}.pt"
    save_checkpoint(path, model, spec, [])
    return path


@pytest.mark.parametrize("arch", ["iter", "msg"])
def test_tail_of_run_is_the_end_of_the_full_run(tmp_path, arch):
    loaded = load(checkpoint(tmp_path, "ptr", arch, n_nodes=5, max_hops=2, n_queries=2))
    batch = loaded.task.sample(3, generator(0))
    loop = bind(loaded.model64, batch.fields, seed=0)
    assert torch.equal(tail_of_run(loop, 12, keep=4), loop.run(12)[-4:])


@pytest.mark.parametrize("arch", ["iter", "msg"])
def test_labelled_sets_have_one_trajectory_per_prompt_and_position(tmp_path, arch):
    loaded = load(checkpoint(tmp_path, "ptr", arch, n_nodes=5, max_hops=2, n_queries=2))
    (item,) = labelled_sets(loaded, "fit", n_prompts=4, seed=0, window_passes=16, solved=True)
    state_dim = 16 if arch == "iter" else 32
    first_pass = 0 if arch == "iter" else 1
    assert item.states.shape == (16 - first_pass + 1, 4 * 7, state_dim)
    assert item.twin.shape == item.states.shape and item.states.dtype == torch.float32
    assert item.first_pass == first_pass and item.split == "fit"
    assert item.labels.shape == (28,)
    assert set(item.labels.tolist()) <= {"converged", "cyclic", "chaotic", "none"}
    # the twin starts 1e-4 away, relative to each position's state
    gap = torch.linalg.vector_norm(item.twin[0] - item.states[0], dim=-1) / torch.linalg.vector_norm(item.states[0], dim=-1)
    assert torch.allclose(gap, torch.full_like(gap, 1e-4), rtol=1e-2)


def test_window_run_matches_a_plain_run_of_the_float32_model(tmp_path):
    loaded = load(checkpoint(tmp_path, "ptr", "iter", n_nodes=5, max_hops=2, n_queries=2))
    batch = loaded.task.sample(3, generator(1))
    loop, states, twin = window_run(loaded, batch, seed=1, n_passes=5)
    assert torch.equal(states, loaded.model(batch.fields, n_passes=5, seed=1).states)
    assert not torch.equal(twin, states)


def test_the_unbounded_counter_is_labelled_by_construction_inside_its_trained_range(tmp_path):
    loaded = load(checkpoint(tmp_path, "cnt_lin", "iter", modulus=5, max_passes=6))
    count, other = labelled_sets(loaded, "held_out", n_prompts=4, seed=0, window_passes=16, solved=True)
    assert count.labels.tolist() == ["drifting"] * 4 and count.max_window == 6
    assert count.states.shape[1] == 4 and other.states.shape[1] == 4  # the scored position, and the other position
    assert other.max_window is None
    unsolved, _ = labelled_sets(loaded, "held_out", n_prompts=4, seed=0, window_passes=16, solved=False)
    assert unsolved.labels.tolist() == ["none"] * 4  # a counter that does not count is not a drift by construction


def test_reference_run_labels_every_prompt_and_position(tmp_path):
    loaded = load(checkpoint(tmp_path, "par", "msg", n_bits=6))
    batch = loaded.task.sample(3, generator(2))
    labels, periods = reference_run(loaded, batch, seed=2, n_passes=200)
    assert labels.shape == (3, 6) and periods.shape == (3, 6)
    assert np.all((periods > 0) == np.isin(labels, ["converged", "cyclic"]))


def test_collect_states_concatenates_batches_and_keeps_truth_aligned(tmp_path):
    loaded = load(checkpoint(tmp_path, "ptr", "msg", n_nodes=5, max_hops=2, n_queries=2))
    batch, states, first_pass = collect_states(loaded, n_prompts=10, seed=3, n_passes=3, batch_size=4)
    assert first_pass == 1 and states.shape == (3, 10, 7, 32)
    assert batch.fields.shape[0] == 10 and batch.truth["chain"].shape[0] == 10
    direct = loaded.model(batch.fields, n_passes=3).states
    assert torch.allclose(states, direct, atol=1e-5)
