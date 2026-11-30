"""Per-pass trajectory metrics (LOOPMEM.md section 5).

Convention under test: a trajectory is a tensor whose first axis is the pass index, `states[k]` being the state after
pass k (k = 0 is the state that enters the first pass). Any further leading axes are batch axes; the last axis is the
state dimension. Expected values below are worked by hand.
"""

import math

import pytest
import torch

from loopmem.metrics.trajectory import (
    consecutive_cosine,
    kl_consecutive,
    recurrence,
    relative_step,
    state_norm,
    update_cosine,
)


def test_relative_step_divides_by_the_previous_state_norm():
    # |h0| = 5, |h1| = 10. The step h1 - h0 has norm 5, so 5 / |h0| = 1.0 (dividing by |h1| would give 0.5).
    states = torch.tensor([[3.0, 4.0], [6.0, 8.0], [6.0, 8.0]])
    assert relative_step(states).tolist() == pytest.approx([1.0, 0.0])


def test_relative_step_keeps_batch_axes():
    states = torch.zeros(4, 3, 2, 5)
    states[:, :, :, 0] = 1.0
    assert relative_step(states).shape == (3, 3, 2)


def test_consecutive_cosine_compares_each_state_with_the_one_before():
    states = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    assert consecutive_cosine(states).tolist() == pytest.approx([0.0, 1.0])


def test_update_cosine_compares_successive_steps_not_states():
    # steps: (1,0), (1,0), (0,1)  ->  cos = 1 then 0
    states = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0]])
    assert update_cosine(states).tolist() == pytest.approx([1.0, 0.0])


def test_state_norm_is_the_euclidean_norm_per_pass():
    states = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    assert state_norm(states).tolist() == pytest.approx([5.0, 2.0])


def test_recurrence_finds_a_period_two_cycle_at_lag_two_only():
    a, b = [1.0, 0.0], [0.0, 1.0]
    states = torch.tensor([a, b, a, b, a])
    rec = recurrence(states, max_lag=3)
    assert rec.shape == (5, 3)
    # lag 1: orthogonal neighbours; lag 2: identical; lag 3: orthogonal again
    assert rec[4].tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert rec[2, 1].item() == pytest.approx(1.0)


def test_recurrence_is_nan_where_the_lag_reaches_before_the_first_state():
    states = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    rec = recurrence(states, max_lag=2)
    assert math.isnan(rec[0, 0].item())
    assert math.isnan(rec[1, 1].item())
    assert not math.isnan(rec[1, 0].item())


def test_kl_consecutive_is_kl_from_previous_to_current_distribution():
    # KL(p0 || p1) with p0 = (1/2, 1/2), p1 = (1/4, 3/4):
    #   0.5*ln(0.5/0.25) + 0.5*ln(0.5/0.75) = 0.143841...   (the reverse direction would be 0.130812)
    log_probs = torch.tensor([[0.5, 0.5], [0.25, 0.75]]).log()
    assert kl_consecutive(log_probs).tolist() == pytest.approx([0.1438410362], abs=1e-6)


def test_kl_consecutive_is_zero_for_identical_distributions():
    log_probs = torch.tensor([[0.2, 0.8], [0.2, 0.8]]).log()
    assert kl_consecutive(log_probs).tolist() == pytest.approx([0.0], abs=1e-7)


def test_cosines_of_very_small_vectors_are_not_damped():
    # A trajectory approaching its limit along a fixed direction: updates of size 1e-9, 1e-10, ... are still parallel.
    direction = torch.tensor([3.0, 4.0], dtype=torch.float64) / 5.0
    offsets = torch.tensor([1e-8, 1e-9, 1e-10, 1e-11], dtype=torch.float64)
    states = torch.tensor([1.0, 1.0], dtype=torch.float64) + offsets[:, None] * direction
    assert torch.allclose(update_cosine(states), torch.ones(2, dtype=torch.float64), atol=1e-6)
    tiny = torch.tensor([[1e-12, 0.0], [2e-12, 0.0]], dtype=torch.float64)
    assert torch.allclose(consecutive_cosine(tiny), torch.ones(1, dtype=torch.float64))
