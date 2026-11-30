"""Trajectory classes (LOOPMEM.md section 5) on dynamical systems whose class is known by construction.

The thresholds used here are test fixtures chosen for these synthetic systems. The project's real thresholds are set
on the toy model in Phase 1 and live in ``thresholds.yaml``; none is implied by this file.
"""

import math

import pytest
import torch

from loopmem.metrics.classify import Thresholds, classify_trajectory, load_thresholds

T = Thresholds(tail=8, max_lag=8, converged_step=1e-3, drift_update_cosine=0.9, drift_step_ratio=0.5, chaos_rate=0.1)


def iterate(step, x0: torch.Tensor, n: int) -> torch.Tensor:
    states = [x0]
    for _ in range(n):
        states.append(step(states[-1]))
    return torch.stack(states)


def rotation(degrees: float) -> torch.Tensor:
    a = math.radians(degrees)
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=torch.float64)


def test_a_contraction_to_a_fixed_point_is_converged():
    target = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    states = iterate(lambda x: target + 0.5 * (x - target), torch.zeros(3, dtype=torch.float64), 40)
    assert classify_trajectory(states, T) == "converged"


def test_a_period_four_rotation_is_cyclic():
    quarter_turn = rotation(90)
    states = iterate(lambda x: quarter_turn @ x, torch.tensor([1.0, 0.3], dtype=torch.float64), 40)
    assert classify_trajectory(states, T) == "cyclic"


def test_a_rotation_with_no_short_period_is_not_called_cyclic():
    # 37 degrees per step returns to within 1e-3 only after hundreds of steps: no recurrence within max_lag.
    turn = rotation(37)
    states = iterate(lambda x: turn @ x, torch.tensor([1.0, 0.3], dtype=torch.float64), 40)
    assert classify_trajectory(states, T) == "unclassified"


def test_steady_movement_along_one_direction_is_drifting():
    velocity = torch.tensor([0.05, 0.0, 0.0], dtype=torch.float64)
    states = iterate(lambda x: x + velocity, torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64), 40)
    assert classify_trajectory(states, T) == "drifting"


def test_exponential_separation_of_a_perturbed_twin_is_chaotic():
    def logistic(x):
        return 4.0 * x * (1.0 - x)

    start = torch.tensor([0.123, 0.456, 0.789, 0.321], dtype=torch.float64)
    states = iterate(logistic, start, 30)
    twin = iterate(logistic, start + 1e-10, 30)
    assert classify_trajectory(states, T, twin=twin) == "chaotic"


def test_without_a_twin_a_chaotic_system_is_left_unclassified_rather_than_guessed():
    states = iterate(lambda x: 4.0 * x * (1.0 - x), torch.tensor([0.123, 0.456, 0.789, 0.321], dtype=torch.float64), 30)
    assert classify_trajectory(states, T) == "unclassified"


def test_a_converged_trajectory_is_not_chaotic_even_with_a_twin():
    target = torch.tensor([1.0, -2.0], dtype=torch.float64)

    def step(x):
        return target + 0.5 * (x - target)

    states = iterate(step, torch.zeros(2, dtype=torch.float64), 40)
    twin = iterate(step, torch.zeros(2, dtype=torch.float64) + 1e-10, 40)
    assert classify_trajectory(states, T, twin=twin) == "converged"


def test_a_trajectory_shorter_than_the_tail_window_is_unclassified():
    states = iterate(lambda x: 0.5 * x, torch.ones(3, dtype=torch.float64), 3)  # 4 states; tail window is 8 steps
    assert classify_trajectory(states, T) == "unclassified"


def test_thresholds_file_that_is_not_frozen_is_refused(tmp_path):
    path = tmp_path / "thresholds.yaml"
    path.write_text("status: unset\nthresholds: {}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not frozen"):
        load_thresholds(path)


def test_frozen_thresholds_file_is_loaded(tmp_path):
    path = tmp_path / "thresholds.yaml"
    path.write_text(
        "status: frozen\nfrozen_at_commit: abc1234\nthresholds:\n  tail: 8\n  max_lag: 6\n  converged_step: 0.01\n"
        "  drift_update_cosine: 0.8\n  drift_step_ratio: 0.6\n  chaos_rate: 0.05\n",
        encoding="utf-8",
    )
    assert load_thresholds(path) == Thresholds(
        tail=8, max_lag=6, converged_step=0.01, drift_update_cosine=0.8, drift_step_ratio=0.6, chaos_rate=0.05
    )


# --- vectorised statistics and batch classification --------------------------------------------------------------


def test_a_chaotic_system_is_still_chaotic_long_after_the_twin_distance_has_saturated():
    def logistic(x):
        return 4.0 * x * (1.0 - x)

    start = torch.tensor([0.123, 0.456, 0.789, 0.321], dtype=torch.float64)
    states = iterate(logistic, start, 200)  # the twin reaches order-one distance within about 30 steps
    twin = iterate(logistic, start + 1e-8, 200)
    assert classify_trajectory(states, T, twin=twin) == "chaotic"


def test_batch_classification_matches_one_at_a_time():
    from loopmem.metrics.classify import classify_batch

    quarter_turn = rotation(90)
    target = torch.tensor([1.0, -2.0], dtype=torch.float64)
    velocity = torch.tensor([0.05, 0.0], dtype=torch.float64)
    slow_turn = rotation(37)
    systems = [
        lambda x: target + 0.5 * (x - target),
        lambda x: quarter_turn @ x,
        lambda x: x + velocity,
        lambda x: slow_turn @ x,
        lambda x: 4.0 * x * (1.0 - x),
    ]
    starts = [torch.zeros(2), torch.tensor([1.0, 0.3]), torch.ones(2), torch.tensor([1.0, 0.3]), torch.tensor([0.123, 0.456])]
    runs = [iterate(f, x0.double(), 40) for f, x0 in zip(systems, starts)]
    twins = [iterate(f, x0.double() + 1e-9, 40) for f, x0 in zip(systems, starts)]
    states, twin = torch.stack(runs, dim=1), torch.stack(twins, dim=1)  # [41, 5, 2]
    one_by_one = [classify_trajectory(r, T, twin=t) for r, t in zip(runs, twins)]
    assert one_by_one == ["converged", "cyclic", "drifting", "unclassified", "chaotic"]
    assert classify_batch(states, T, twin=twin).tolist() == one_by_one
    without_twin = classify_batch(states, T).tolist()
    assert without_twin == ["converged", "cyclic", "drifting", "unclassified", "unclassified"]


def test_statistics_are_what_the_rules_compare_against_thresholds():
    from loopmem.metrics.classify import trajectory_statistics

    target = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    states = iterate(lambda x: target + 0.5 * (x - target), torch.zeros(3, dtype=torch.float64), 40)[:, None]
    stats = trajectory_statistics(states, tail=8, max_lag=8)
    steps = torch.linalg.vector_norm(states[1:] - states[:-1], dim=-1) / torch.linalg.vector_norm(states[:-1], dim=-1)
    assert torch.allclose(stats["step"], steps[-8:].max(dim=0).values)
    assert stats["update_cosine"].item() > 0.999  # a straight approach: consecutive updates are parallel
    assert torch.isnan(stats["separation_rate"]).all()  # no twin given
    short = trajectory_statistics(states[:5], tail=8, max_lag=8)
    assert not short["enough"]


def test_a_contraction_that_has_not_arrived_yet_is_not_called_drifting():
    # Its updates all point the same way, like a drift's, but they shrink geometrically instead of staying steady.
    target = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    states = iterate(lambda x: target + 0.9 * (x - target), torch.zeros(3, dtype=torch.float64), 40)
    assert classify_trajectory(states, T) == "unclassified"


def test_a_long_steady_drift_is_labelled_converged_but_still_meets_the_drift_rule():
    # A constant step is a shrinking share of a growing state, so the relative step falls below any threshold in the
    # end and the first rule wins. The rules met are reported separately so that this case can be counted.
    from loopmem.metrics.classify import classify_from_statistics, rules_met, trajectory_statistics

    velocity = torch.tensor([0.05, 0.0, 0.0], dtype=torch.float64)
    start = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    states = iterate(lambda x: x + velocity, start, 2000)[:, None]
    stats = trajectory_statistics(states, T.tail, T.max_lag)
    assert classify_from_statistics(stats, T).tolist() == ["converged"]
    met = rules_met(stats, T)
    assert met["converged"].tolist() == [True] and met["drifting"].tolist() == [True]
    assert met["cyclic"].tolist() == [True]  # coming back to within the same small distance is implied by a tiny step
    assert met["chaotic"].tolist() == [False]

    arrived = iterate(lambda x: start + 0.5 * (x - start), torch.zeros(3, dtype=torch.float64), 30)[:, None]
    met = rules_met(trajectory_statistics(arrived, T.tail, T.max_lag), T)
    assert met["converged"].tolist() == [True] and met["drifting"].tolist() == [False]
