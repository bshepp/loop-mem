"""Clear, swap and latch tests on a hand-built loop whose subspaces are stored, recomputed or attracting by construction.

State layout (8 numbers per position):

- 0-1 *held*: copied unchanged by every pass, so whatever is there stays. Stored.
- 2-3 *recomputed*: overwritten every pass from the context. Not stored.
- 4-5 *attractor*: pulled half-way towards a context-given target every pass. Restored when cleared.
- 6-7 *sink*: the held part leaks in, and it decays by half each pass.

The output layers read the held and the recomputed parts.
"""

import torch

from loopmem.interventions.memory_tests import (
    clear_test,
    latch_test,
    output_effect,
    scratch_conditions,
    subspace_edit,
    swap_test,
)
from loopmem.loop import PassLoop

HELD = torch.eye(8)[0:2]
RECOMPUTED = torch.eye(8)[2:4]
ATTRACTOR = torch.eye(8)[4:6]
SINK = torch.eye(8)[6:8]


class BuiltLoop(PassLoop):
    first_pass = 0

    def __init__(self, batch: int = 6, positions: int = 3, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.context = torch.randn(batch, positions, 4, generator=g, dtype=torch.float64)
        self.start = torch.randn(batch, positions, 8, generator=g, dtype=torch.float64)
        self.readout_matrix = torch.randn(8, 5, generator=torch.Generator().manual_seed(99), dtype=torch.float64)
        self.readout_matrix[4:] = 0.0  # the output layers do not read the attractor or the sink

    def step(self, state: torch.Tensor) -> torch.Tensor:
        held, attractor, sink = state[..., 0:2], state[..., 4:6], state[..., 6:8]
        recomputed = self.context[..., 0:2]
        attractor = attractor + 0.5 * (self.context[..., 2:4] - attractor)
        sink = 0.5 * sink + held
        return torch.cat([held, recomputed, attractor, sink], dim=-1)

    def readout(self, state: torch.Tensor) -> torch.Tensor:
        return state @ self.readout_matrix


def mean_states(loop: PassLoop, n: int) -> torch.Tensor:
    return loop.run(n).mean(dim=(1, 2), keepdim=True)  # one mean state per pass


def test_clear_test_separates_stored_from_recomputed():
    loop = BuiltLoop()
    means = mean_states(loop, 4)
    stored = clear_test(loop, HELD, means[1], k=1, n_passes=4)
    rebuilt = clear_test(loop, RECOMPUTED, means[1], k=1, n_passes=4)
    # persistence: how much of the removed content is still missing, pass by pass after the edit
    assert torch.allclose(stored["persistence"], torch.ones(3, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(rebuilt["persistence"], torch.zeros(3, dtype=torch.float64), atol=1e-9)
    assert stored["output"]["kl"] > 1e-3
    assert rebuilt["output"]["kl"] < 1e-12


def test_clear_test_sees_an_attractor_refill_gradually():
    loop = BuiltLoop()
    means = mean_states(loop, 4)
    result = clear_test(loop, ATTRACTOR, means[1], k=1, n_passes=4)
    assert torch.allclose(result["persistence"], torch.tensor([0.5, 0.25, 0.125], dtype=torch.float64), atol=1e-9)


def test_swap_test_separates_held_from_recomputed():
    loop = BuiltLoop()
    donor_rows = torch.tensor([1, 2, 3, 4, 5, 0])
    held = swap_test(loop, HELD, donor_rows, k=1, n_passes=4)
    rebuilt = swap_test(loop, RECOMPUTED, donor_rows, k=1, n_passes=4)
    # donor-likeness of the subspace content at each later pass: 1 = still the donor's, 0 = back to the receiver's own
    assert torch.allclose(held["donor_likeness"], torch.ones(3, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(rebuilt["donor_likeness"], torch.zeros(3, dtype=torch.float64), atol=1e-9)
    # the output moves all the way to what the donor's held content implies
    clean = loop.run(4)
    expected = clean[-1].clone()
    expected[..., 0:2] = clean[-1][donor_rows][..., 0:2]
    assert torch.allclose(held["logits"], loop.readout(expected), atol=1e-9)
    assert torch.allclose(rebuilt["logits"], loop.readout(clean[-1]), atol=1e-9)


def test_latch_test_finds_the_restoring_update_of_an_attractor_only():
    loop = BuiltLoop()
    means = mean_states(loop, 4)
    attract = latch_test(loop, ATTRACTOR, means[3], k=3)
    held = latch_test(loop, HELD, means[3], k=3)
    # by pass 3 the attractor has nearly arrived, so its own update is small; clearing it provokes a larger update
    # that points back at what was removed
    assert attract["update_ratio"] > 2.0
    assert attract["restoring_cosine"] > 0.95
    # a held value is not restored: no update either way
    assert held["cleared_update"] < 1e-12 and held["intact_update"] < 1e-12


def test_subspace_edit_can_be_limited_to_some_positions():
    loop = BuiltLoop()
    state = loop.start
    donor = torch.zeros_like(state)
    edit = subspace_edit(HELD, donor, positions=[2])
    out = edit(state)
    assert torch.equal(out[:, :2], state[:, :2])
    assert torch.allclose(out[:, 2, 0:2], torch.zeros(6, 2, dtype=torch.float64))
    assert torch.equal(out[:, 2, 2:], state[:, 2, 2:])


def test_output_effect_is_zero_for_identical_logits_and_positive_otherwise():
    logits = torch.randn(4, 3, 5, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    same = output_effect(logits, logits.clone())
    assert same["kl"] < 1e-15 and same["top1_changed"] == 0.0
    other = output_effect(logits, logits.flip(-1))
    assert other["kl"] > 0.01 and other["top1_changed"] > 0.5
    scored = torch.zeros(4, 3, dtype=torch.bool)
    scored[:, -1] = True
    only_last = logits.clone()
    only_last[:, :2] = logits[:, :2].flip(-1)  # changes only where nothing is scored
    assert output_effect(logits, only_last, scored)["kl"] < 1e-15


def test_scratch_conditions_tell_a_loop_written_unread_subspace_from_the_others():
    loop = BuiltLoop(batch=64)
    n = 4
    means = mean_states(loop, n)
    context_as_state = torch.zeros_like(loop.start)  # what the input layers alone would put in each state coordinate
    context_as_state[..., 2:4] = loop.context[..., 0:2]
    report = {
        name: scratch_conditions(loop, basis, means, n_passes=n, input_state=context_as_state)
        for name, basis in (("held", HELD), ("recomputed", RECOMPUTED), ("sink", SINK))
    }
    # 1. the input layers write the recomputed part and nothing else
    assert report["recomputed"]["input_variance"] > 0.1
    assert report["held"]["input_variance"] < 1e-12 and report["sink"]["input_variance"] < 1e-12
    # 2. the loop writes the sink (variance appears after the first pass)
    assert report["sink"]["state_variance"][1] > 0.1
    # 3. ablating between passes: held matters; sink does not feed the output in this construction
    assert max(report["held"]["effect_between"]) > 1e-3
    assert max(report["sink"]["effect_between"]) < 1e-12
    # 4. ablating in what the output layers read: held matters (it is read), sink does not
    assert report["held"]["effect_last"] > 1e-3
    assert report["sink"]["effect_last"] < 1e-12


# --- the verdict of the scratch-subspace test ----------------------------------------------------------------------


def measured(input_variance=0.01, first_passes=(2.0, 3.0), between=1.0, last=0.01):
    return {"input_variance": input_variance, "state_variance_first_passes": list(first_passes), "effect_between_max": between, "effect_last": last}


CONTROLS = [measured(input_variance=1.0 + 0.1 * i, between=0.2 + 0.01 * i, last=0.2 + 0.01 * i) for i in range(20)]


def test_scratch_verdict_qualifies_a_subspace_that_meets_all_four_conditions_and_beats_every_control():
    from loopmem.interventions.memory_tests import scratch_verdict

    verdict = scratch_verdict(measured(), CONTROLS, much_less=0.05)
    assert verdict == {
        "1_low_variance_in_input": True,
        "2_variance_appears_in_loop": True,
        "3_read_by_next_pass": True,
        "4_output_reads_much_less": True,
        "qualifies": True,
    }


def test_scratch_verdict_fails_exactly_the_condition_that_is_violated():
    from loopmem.interventions.memory_tests import scratch_verdict

    cases = {
        "1_low_variance_in_input": measured(input_variance=1.05),  # one control has less
        "2_variance_appears_in_loop": measured(input_variance=0.01, first_passes=(0.001, 0.002)),
        "3_read_by_next_pass": measured(between=0.3, last=0.001),  # one control has a larger effect between passes
        "4_output_reads_much_less": measured(last=0.06),  # ratio 0.06, above the cut-off
    }
    for failed, case in cases.items():
        verdict = scratch_verdict(case, CONTROLS, much_less=0.05)
        assert [name for name, ok in verdict.items() if not ok] == [failed, "qualifies"], failed


def test_scratch_verdict_condition_4_also_needs_the_output_effect_below_every_control():
    from loopmem.interventions.memory_tests import scratch_verdict

    weak_controls = [measured(input_variance=1.0, between=0.2, last=0.001) for _ in range(20)]
    verdict = scratch_verdict(measured(between=1.0, last=0.01), weak_controls, much_less=0.05)
    assert verdict["4_output_reads_much_less"] is False  # ratio 0.01, but random subspaces move the output even less


def test_scratch_verdict_with_no_effect_between_passes_cannot_qualify():
    from loopmem.interventions.memory_tests import scratch_verdict

    verdict = scratch_verdict(measured(between=0.0, last=0.0), CONTROLS, much_less=0.05)
    assert verdict["3_read_by_next_pass"] is False and verdict["4_output_reads_much_less"] is False and verdict["qualifies"] is False
