"""Giving a pass part of an earlier pass's state (the pass-counter intervention), on a tiny random model of Inkling."""

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_capture as capture  # noqa: E402
from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.hooks.inkling import rms_normalise  # noqa: E402
from loopmem.interventions import counter_swap as cs  # noqa: E402
from loopmem.interventions.subspace import orthonormalise  # noqa: E402
from loopmem.probes.linear import fit_probe  # noqa: E402

HIDDEN, CORE_LAYERS, TOP_K = 64, 4, 2


@pytest.fixture(scope="module")
def model():
    config = Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=HIDDEN, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=8, d_rel=4, rel_extent=16, max_position_embeddings=64,
        layer_types=["hybrid_sliding", "hybrid"] * 4, n_layers_per_attn_res_block=2,
        moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=TOP_K,
        loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3, loop_gate_rank=8,
        eos_token_id=1,
    )  # fmt: skip
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(config).eval().requires_grad_(False)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "message" in name:
                param.normal_(std=0.3)
    return model


@pytest.fixture(scope="module")
def clean(model):
    ids = torch.tensor([[5, 9, 2, 7, 1, 3, 11, 40, 22, 6]])
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
        states, records = capture.run_recorded(loop, 3, coordinates=[5])
        log_probs = [torch.log_softmax(loop.readout(s)[0].double(), dim=-1) for s in states]
    return loop, states, records, log_probs


def test_one_recorded_pass_is_the_same_pass_of_a_recorded_run(clean):
    loop, states, records, _ = clean
    state, record = capture.step_recorded(loop, states[1], 2, coordinates=[5])
    assert torch.equal(state, states[2]) and record["pass"] == 3
    for key in ("experts", "beta3", "keep", "gain", "message_share", "gain_at"):
        assert torch.equal(record[key], records[2][key]), key


def test_the_next_pass_reads_only_the_readers_view_of_a_state(clean):
    # The model's normalisation divides by sqrt(mean square + 1e-6). This random model's block sums have a mean
    # square near 1e-3, so that constant is felt at the 1e-3 level here (it is negligible at the real model's norms):
    # hence the tolerances below.
    loop, states, _, _ = clean
    view = cs.reader_view(states[1], HIDDEN)
    assert view.shape == states[1].shape
    torch.testing.assert_close(view[..., HIDDEN:], rms_normalise(states[1][..., HIDDEN:]), rtol=0, atol=0)
    torch.testing.assert_close(view[..., :HIDDEN].square().mean(-1), torch.ones(1, 10), rtol=5e-3, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(loop.step(view), states[2], rtol=0, atol=1e-4)
        torch.testing.assert_close(loop.step(3.0 * states[1]), states[2], rtol=0, atol=1e-4)  # the scale is not read
        assert (loop.step(states[1].flip(-1)) - states[2]).abs().max() > 1e-2  # the test has teeth: the direction is read


def test_an_empty_subspace_leaves_the_state_exactly_as_it_was(clean):
    loop, states, _, _ = clean
    edit = cs.view_edit(torch.zeros(0, 2 * HIDDEN), states[0], HIDDEN)
    torch.testing.assert_close(edit(states[1]), states[1], rtol=0, atol=1e-7)
    whole = cs.view_edit(torch.eye(2 * HIDDEN), states[0], HIDDEN)(states[1])
    torch.testing.assert_close(cs.reader_view(whole, HIDDEN), cs.reader_view(states[0], HIDDEN), rtol=0, atol=2e-3)


def test_likeness_is_zero_at_one_end_and_one_at_the_other():
    a, b = torch.tensor([[0.0, 0.0], [1.0, 1.0]]), torch.tensor([[2.0, 0.0], [1.0, 3.0]])
    assert cs.likeness(a, a, b) == 0.0 and cs.likeness(b, a, b) == 1.0
    assert cs.likeness(0.5 * (a + b), a, b) == pytest.approx(0.5)
    assert cs.likeness(a + torch.tensor([[0.0, 5.0], [7.0, 0.0]]), a, b) == pytest.approx(0.0)  # a move at right angles


def test_replaying_the_whole_state_makes_the_pass_an_exact_repeat(clean):
    loop, states, records, log_probs = clean
    everything = torch.eye(2 * HIDDEN)
    out = cs.partial_replay(loop, states, records, log_probs, everything, k=2, source=1, coordinates=[5])
    assert out["state_likeness"] == pytest.approx(1.0, abs=1e-3)  # pass 3 wrote what pass 2 writes
    assert out["kl_from_replay_reference"] == pytest.approx(0.0, abs=1e-7)  # the output is the two-pass model's
    assert out["kl_from_clean"] > 1e-6
    assert out["experts_shared_with_replayed_pass"] == 1.0
    assert out["experts_shared_with_clean_pass"] == pytest.approx(out["clean"]["experts_shared_between_the_two_passes"])
    for key in ("beta3", "gain", "keep", "message_share"):
        assert out["likeness"][key] == pytest.approx(1.0, abs=1e-3), key
    assert out["coordinate"]["b3"] == pytest.approx(out["clean"]["coordinate"]["replayed_pass"]["b3"], abs=1e-3)
    assert abs(out["coordinate"]["b3"][0] - out["clean"]["coordinate"]["clean_pass"]["b3"][0]) > 0.05  # and not what pass 3 writes


def test_replaying_an_empty_or_tiny_subspace_changes_little_and_a_larger_one_more(clean):
    loop, states, records, log_probs = clean
    g = torch.Generator().manual_seed(0)
    small = orthonormalise(torch.randn(2, 2 * HIDDEN, generator=g))
    large = orthonormalise(torch.randn(100, 2 * HIDDEN, generator=g))
    a = cs.partial_replay(loop, states, records, log_probs, small, k=2, source=1)
    b = cs.partial_replay(loop, states, records, log_probs, large, k=2, source=1)
    assert 0 < a["kl_from_clean"] < b["kl_from_clean"]
    assert abs(a["state_likeness"]) < 0.2 < b["state_likeness"] < 1.0
    assert a["experts_shared_with_clean_pass"] >= b["experts_shared_with_clean_pass"]
    assert a["positions_scored"] == 9  # the first position is left out


def test_a_probe_is_applied_to_what_the_edited_pass_writes(clean):
    loop, states, records, log_probs = clean
    views = cs.reader_view(states[:, 0], HIDDEN)  # [3, positions, dim]
    x = views.reshape(-1, views.shape[-1])
    y = torch.arange(3).repeat_interleave(views.shape[1])
    probe = fit_probe(x, y, 3)
    assert probe.accuracy(x, y) == 1.0  # more coordinates than samples: the probe fits what it was given
    full = cs.partial_replay(loop, states, records, log_probs, torch.eye(2 * HIDDEN), k=2, source=1, probe=probe)
    assert full["probe_share_by_pass"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)  # an exact repeat of pass 2 reads as pass 2
    assert full["clean"]["probe_share_by_pass"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    none = cs.partial_replay(loop, states, records, log_probs, torch.zeros(0, 2 * HIDDEN), k=2, source=1, probe=probe)
    assert none["probe_share_by_pass"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6) and none["kl_from_clean"] == pytest.approx(0.0, abs=1e-9)
