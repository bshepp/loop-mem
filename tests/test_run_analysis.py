"""Per-position analysis of one run: metrics at chosen passes and a class at chosen windows."""

import math

import numpy as np
import torch

from loopmem.metrics.classify import Thresholds, classify_batch
from loopmem.metrics.run_analysis import analyse_run
from loopmem.metrics.trajectory import relative_step, update_cosine

T = Thresholds(tail=4, max_lag=8, converged_step=1e-3, drift_update_cosine=0.9, drift_step_ratio=0.5, chaos_rate=0.1)


def iterate(step, x0: torch.Tensor, n: int) -> torch.Tensor:
    states = [x0]
    for _ in range(n):
        states.append(step(states[-1]))
    return torch.stack(states)


def systems(n: int):
    """Three positions with different dynamics: a contraction, a period-4 rotation, the logistic map."""
    a = math.radians(90)
    quarter = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=torch.float64)
    target = torch.tensor([0.5, 0.4], dtype=torch.float64)
    maps = [lambda x: target + 0.5 * (x - target), lambda x: quarter @ x, lambda x: 4.0 * x * (1.0 - x)]
    starts = [torch.tensor([0.9, 0.1]), torch.tensor([1.0, 0.3]), torch.tensor([0.123, 0.456])]
    run = torch.stack([iterate(f, s.double(), n) for f, s in zip(maps, starts)], dim=1)
    twin = torch.stack([iterate(f, s.double() * (1 + 1e-6), n) for f, s in zip(maps, starts)], dim=1)
    return run, twin  # [n + 1, 3, 2]


def test_metrics_are_reported_at_the_requested_passes():
    states, twin = systems(64)
    out = analyse_run(states, twin, first_pass=0, report_passes=[1, 2, 8, 64], windows=[16, 64], thresholds=T)
    assert out["report_passes"] == [1, 2, 8, 64]
    steps = relative_step(states)
    assert np.allclose(out["relative_step"], steps[[0, 1, 7, 63]].numpy())
    turns = update_cosine(states)
    assert np.isnan(out["update_cosine"][0]).all()  # no update before the first one to compare with
    assert np.allclose(out["update_cosine"][1:], turns[[0, 6, 62]].numpy())
    assert out["state_norm"].shape == (4, 3) and out["twin_distance"].shape == (4, 3)


def test_each_window_is_classified_from_its_first_passes_only():
    states, twin = systems(64)
    out = analyse_run(states, twin, first_pass=0, report_passes=[1], windows=[2, 16, 64], thresholds=T)
    assert out["labels"][2].tolist() == ["unclassified"] * 3  # shorter than the tail
    assert out["labels"][16].tolist() == ["converged", "cyclic", "chaotic"]
    assert out["labels"][64].tolist() == classify_batch(states, T, twin=twin).tolist()
    assert set(out["statistics"][16]) == {"step", "return_distance", "separation_rate", "update_cosine", "step_ratio"}
    assert out["statistics"][16]["step"].shape == (3,)


def test_first_pass_offsets_the_indexing_for_loops_without_a_state_before_pass_one():
    states, twin = systems(64)
    out = analyse_run(states, twin, first_pass=1, report_passes=[2, 8], windows=[16], thresholds=T)
    steps = relative_step(states)
    assert np.allclose(out["relative_step"], steps[[0, 6]].numpy())  # the step that ends at pass p is row p - 2
    # a window of 16 passes holds states of passes 1..16: sixteen states
    assert out["labels"][16].tolist() == classify_batch(states[:16], T, twin=twin[:16]).tolist()


def test_windows_longer_than_the_run_are_skipped_and_no_thresholds_means_no_labels():
    states, twin = systems(16)
    out = analyse_run(states, twin, first_pass=0, report_passes=[1], windows=[8, 32], thresholds=None)
    assert out["labels"] == {} and set(out["statistics"]) == {8}
