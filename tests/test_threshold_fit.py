"""Fitting classification thresholds to reference labels by the rule written in thresholds.yaml."""

import math

import numpy as np
import torch

from loopmem.metrics.classify import Thresholds
from loopmem.metrics.threshold_fit import LabelledSet, balanced_accuracy, evaluate, fit_thresholds

GRID = {
    "tail": [2, 4, 8],
    "converged_step": [1e-4, 1e-3, 1e-2],
    "drift_update_cosine": [0.5, 0.9],
    "drift_step_ratio": [0.5, 0.9],
    "chaos_rate": [0.03, 0.3],
}


def iterate(step, x0: torch.Tensor, n: int) -> torch.Tensor:
    states = [x0]
    for _ in range(n):
        states.append(step(states[-1]))
    return torch.stack(states)


def rotation(degrees: float) -> torch.Tensor:
    a = math.radians(degrees)
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=torch.float64)


def labelled(name: str, split: str, step, label: str, n: int = 6, seed: int = 0, length: int = 64) -> LabelledSet:
    g = torch.Generator().manual_seed(seed)
    starts = 0.2 + 0.6 * torch.rand(n, 2, generator=g, dtype=torch.float64)
    states = torch.stack([iterate(step, x, length) for x in starts], dim=1)
    twin = torch.stack([iterate(step, x * (1 + 1e-6), length) for x in starts], dim=1)
    return LabelledSet(name, split, states, twin, np.array([label] * n, dtype=object), first_pass=0)


def systems(split: str, seed: int) -> list[LabelledSet]:
    target = torch.tensor([0.5, 0.4], dtype=torch.float64)
    quarter = rotation(90)
    velocity = torch.tensor([0.01, 0.0], dtype=torch.float64)
    return [
        labelled("contraction", split, lambda x: target + 0.5 * (x - target), "converged", seed=seed),
        labelled("cycle", split, lambda x: quarter @ x, "cyclic", seed=seed + 1),
        labelled("drift", split, lambda x: x + velocity, "drifting", seed=seed + 2),
        labelled("logistic", split, lambda x: 4.0 * x * (1.0 - x), "chaotic", seed=seed + 3),
    ]


def test_balanced_accuracy_is_the_mean_of_per_class_recall_over_classes_present():
    truth = np.array(["a", "a", "a", "a", "b", "b"], dtype=object)
    predicted = np.array(["a", "a", "a", "x", "b", "x"], dtype=object)
    assert math.isclose(balanced_accuracy(predicted, truth), (0.75 + 0.5) / 2)


def test_fit_recovers_thresholds_that_separate_clean_systems_and_reports_held_out_agreement():
    sets = systems("fit", seed=0) + systems("held_out", seed=10)
    result = fit_thresholds(sets, GRID, windows=[8, 16, 32], score_windows=[16, 32], max_lag=8)
    assert isinstance(result["thresholds"], Thresholds)
    assert result["fit_score"] == 1.0
    assert result["held_out_score"] == 1.0
    assert result["thresholds"].max_lag == 8
    # every window is reported, for both splits, with a confusion table
    assert set(result["by_window"]) == {8, 16, 32}
    assert result["by_window"][32]["held_out"]["confusion"]["chaotic"]["chaotic"] == 6


def test_ties_go_to_the_setting_that_labels_least_then_the_smallest_converged_step():
    sets = systems("fit", seed=0) + systems("held_out", seed=10)
    result = fit_thresholds(sets, GRID, windows=[8, 16, 32], score_windows=[16, 32], max_lag=8)
    t = result["thresholds"]
    # Several grid points separate these systems perfectly. None leaves anything unclassified, so the rule falls
    # through to: smallest converged_step, largest drift cosine, largest drift step ratio, largest chaos rate, largest
    # tail. A tail of 8 is not among the perfect ones: at 16 passes the contraction's eighth-from-last step is still
    # above 1e-4.
    assert (t.converged_step, t.drift_update_cosine, t.drift_step_ratio, t.chaos_rate, t.tail) == (1e-4, 0.9, 0.9, 0.3, 4)


def test_trajectories_without_a_reference_label_are_left_out_of_the_score_but_counted():
    slow = rotation(37)
    extra = labelled("quasi-periodic", "fit", lambda x: slow @ x, "none", seed=5)
    sets = systems("fit", seed=0) + systems("held_out", seed=10) + [extra]
    result = fit_thresholds(sets, GRID, windows=[16, 32], score_windows=[16, 32], max_lag=8)
    assert result["fit_score"] == 1.0
    assert sum(result["by_window"][32]["fit"]["unlabelled"].values()) == 6


def test_a_label_can_be_limited_to_short_windows():
    # a counter that only counts inside its trained range: the label "drifting" applies up to pass 16 and not beyond
    velocity = torch.tensor([0.01, 0.0], dtype=torch.float64)
    drift = labelled("counter", "fit", lambda x: x + velocity, "drifting", seed=3)
    drift.max_window = 16
    stats = evaluate([drift], Thresholds(tail=4, max_lag=8, converged_step=1e-4, drift_update_cosine=0.9, drift_step_ratio=0.9, chaos_rate=0.3), windows=[16, 32])
    assert stats[16]["fit"]["n_labelled"] == 6
    assert stats[32]["fit"]["n_labelled"] == 0
