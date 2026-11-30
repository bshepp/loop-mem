"""Recording and editing the cross-pass channel of Inkling's loop: reader weights, gates, routing.

Run on a tiny randomly initialised model of the real architecture. Needs the transformers release that contains
``inkling2_loop``; skipped elsewhere.
"""

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_capture as capture  # noqa: E402
from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.hooks.inkling import VisitIndex, rms_normalise  # noqa: E402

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
    with torch.no_grad():  # message queries and gates are zero at initialisation; make the channel carry something
        for name, param in model.named_parameters():
            if "message" in name:
                param.normal_(std=0.3)
    return model


@pytest.fixture()
def loop(model):
    ids = torch.tensor([[5, 9, 2, 7, 1, 3, 11, 40], [8, 4, 6, 1, 2, 9, 30, 12]])
    with torch.no_grad():
        return inkling_loop.bind(model, ids)


def test_recording_does_not_change_the_states(loop):
    with torch.no_grad():
        plain = loop.run(4)
        states, records = capture.run_recorded(loop, 4)
    assert torch.equal(states, plain)
    assert [r["pass"] for r in records] == [1, 2, 3, 4]
    assert "beta3" not in records[0]  # pass 1 reads no message
    assert records[1]["beta3"].shape == (CORE_LAYERS, 4, 2, 8)
    assert records[1]["keep"].shape == records[1]["gain"].shape == (CORE_LAYERS, 4, 2, 8)
    assert records[0]["experts"].shape == (CORE_LAYERS, 2, 8, TOP_K)


def test_recorded_reader_weights_rebuild_the_messages(loop):
    with torch.no_grad():
        states, records = capture.run_recorded(loop, 3)
        b2, b3 = loop.split(loop.state_after(states, 2))  # what pass 3 reads
        for layer in range(CORE_LAYERS):
            messages = loop.text.message_input(b2.unsqueeze(-2), b3, layer)  # [batch, positions, 4, hidden]
            beta3 = records[2]["beta3"][layer]  # [4, batch, positions]
            for r in range(4):
                rebuilt = (1 - beta3[r])[..., None] * rms_normalise(b2.float()) + beta3[r][..., None] * rms_normalise(b3.float())
                torch.testing.assert_close(rebuilt, messages[..., r, :].float(), rtol=0, atol=1e-5)
    assert 0.0 <= float(records[2]["beta3"].min()) and float(records[2]["beta3"].max()) <= 1.0


def test_gate_values_reproduce_the_gate(loop):
    gate = loop.core[1].k_message_gate
    g = torch.Generator().manual_seed(3)
    x, m = torch.randn(2, 8, HIDDEN, generator=g), torch.randn(2, 8, HIDDEN, generator=g)
    with torch.no_grad():
        keep, gain = capture.gate_values(gate, x, m)
        torch.testing.assert_close(keep * x + gain * m, gate(x, m), rtol=0, atol=1e-6)
    assert float(keep.min()) >= 0.0 and float(keep.max()) <= 2.0 and float(gain.abs().max()) <= 1.0


def test_recorded_gate_statistics_are_those_of_the_gates_inputs(loop):
    seen = {}
    gate = loop.core[2].mlp_message_gate
    handle = gate.register_forward_hook(lambda module, args, output: seen.update(args=args))  # returns None: output kept
    try:
        with torch.no_grad():
            _, records = capture.run_recorded(loop, 2, coordinates=[5, 17])
    finally:
        handle.remove()
    x, m = seen["args"]
    with torch.no_grad():
        keep, gain = capture.gate_values(gate, x, m)
    record = records[1]
    r = capture.READERS.index("mlp")
    torch.testing.assert_close(record["keep"][2, r], keep.mean(-1), rtol=0, atol=1e-6)
    torch.testing.assert_close(record["gain"][2, r], gain.mean(-1), rtol=0, atol=1e-6)
    torch.testing.assert_close(record["gain_at"][2, r], gain[..., [5, 17]], rtol=0, atol=1e-6)
    kept, passed = torch.linalg.vector_norm(keep * x.float(), dim=-1), torch.linalg.vector_norm(gain * m.float(), dim=-1)
    torch.testing.assert_close(record["message_share"][2, r], passed / (kept + passed), rtol=0, atol=1e-6)


def test_recorded_experts_are_the_routers_choices(model, loop):
    ids = torch.tensor([[5, 9, 2, 7, 1, 3, 11, 40], [8, 4, 6, 1, 2, 9, 30, 12]])
    with torch.no_grad():
        _, records = capture.run_recorded(loop, 3)
        out = model(input_ids=ids, use_cache=False, output_router_logits=True)
    index = VisitIndex(model.config, passes=3)
    start = model.config.loop_layer_index_start
    for k in (1, 2, 3):
        for layer in range(CORE_LAYERS):
            router = loop.core[layer].mlp.gate
            scores = torch.sigmoid(out.router_logits[index(start + layer, k) - 1].float()) + router.e_score_correction_bias
            expected = scores.topk(TOP_K, dim=-1).indices.reshape(2, 8, TOP_K).sort(-1).values
            assert torch.equal(records[k - 1]["experts"][layer].sort(-1).values, expected), (k, layer)
            assert torch.equal(records[k - 1]["top1"][layer], scores.argmax(-1).reshape(2, 8)), (k, layer)


def test_editing_every_readers_message_equals_editing_the_state(loop):
    donors = torch.tensor([1, 0])
    with torch.no_grad():
        clean = loop.run(3)
        state_swap = loop.run(3, edits={2: lambda s: s[donors]})

        def from_donor(messages, layer):  # the messages pass 3 would read from the other prompt's state
            b2, b3 = loop.split(loop.state_after(clean, 2)[donors])
            return loop.text.message_input(b2.unsqueeze(-2), b3, layer)

        swapped, _ = capture.run_recorded(loop, 3, message_edits={2: from_donor})
        unchanged, _ = capture.run_recorded(loop, 3, message_edits={2: lambda messages, layer: messages})

        def key_only(messages, layer):
            edited = messages.clone()
            edited[..., capture.READERS.index("key"), :] = from_donor(messages, layer)[..., capture.READERS.index("key"), :]
            return edited

        partial, _ = capture.run_recorded(loop, 3, message_edits={2: key_only})
    torch.testing.assert_close(swapped, state_swap, rtol=0, atol=1e-6)
    assert torch.equal(unchanged, clean)
    assert not torch.allclose(partial[-1], clean[-1], atol=1e-4) and not torch.allclose(partial[-1], state_swap[-1], atol=1e-4)
    assert torch.equal(partial[:-1], clean[:-1])  # only the pass that reads the edited messages changes


def test_forcing_a_pass_to_use_given_experts(loop):
    with torch.no_grad():
        clean, records = capture.run_recorded(loop, 3)
        own, own_records = capture.run_recorded(loop, 3, forced_experts={3: records[2]["experts"]})
        reused, reused_records = capture.run_recorded(loop, 3, forced_experts={3: records[0]["experts"]})
    torch.testing.assert_close(own, clean, rtol=0, atol=1e-6)  # forcing a pass's own choices changes nothing
    assert torch.equal(reused_records[2]["experts"], records[0]["experts"])
    assert (reused_records[2]["top1"][..., None] == records[0]["experts"]).any(-1).all()  # the first choice is among those used
    assert not torch.equal(records[2]["experts"].sort(-1).values, records[0]["experts"].sort(-1).values)  # the test has teeth
    assert not torch.allclose(reused[-1], clean[-1], atol=1e-5)
    assert torch.equal(reused[:-1], clean[:-1])
