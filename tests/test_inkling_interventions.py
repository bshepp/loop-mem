"""Editing what a pass reads from the previous pass (the only cross-pass channel in Inkling's loop).

Run on a tiny randomly initialised model of the real architecture. The expectations are exact consequences of the
architecture (NOTES/architecture_inkling.md section 3), not tuned numbers:

* every pass restarts from the same prelude output, so a pass is a function of the previous pass's two block sums only;
* therefore handing pass 3 the block sums of pass 1 makes pass 3 an exact repeat of pass 2, and the model's output
  becomes the output of the two-pass model.

Needs the transformers release that contains ``inkling2_loop``; skipped elsewhere.
"""

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks.inkling import VisitIndex  # noqa: E402
from loopmem.interventions.inkling_messages import edit_message_source  # noqa: E402


@pytest.fixture(scope="module")
def model():
    config = Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=64, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=8, d_rel=4, rel_extent=16, max_position_embeddings=64,
        layer_types=["hybrid_sliding", "hybrid"] * 4, n_layers_per_attn_res_block=2,
        moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2,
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
def ids():
    return torch.tensor([[5, 9, 2, 7, 1, 3, 11, 40]])


def run(model, ids, passes=3, record=False):
    model.config.loop_num_passes = passes
    try:
        with torch.no_grad():
            return model(input_ids=ids, use_cache=False, output_hidden_states=record)
    finally:
        model.config.loop_num_passes = 3


def test_visit_index_locates_block_sums_in_the_recorded_states(model, ids):
    # 8 layers, core = layers 2..5, blocks of 2. Entry 0 is the embedding, then one entry per layer visit, pass-major:
    # prelude 0,1 | pass 1: 2,3,4,5 | pass 2: 2,3,4,5 | pass 3: 2,3,4,5 | coda 6,7
    index = VisitIndex(model.config, passes=3)
    assert [index(0), index(1)] == [1, 2]
    assert [index(2, 1), index(5, 1)] == [3, 6]
    assert [index(2, 2), index(5, 2)] == [7, 10]
    assert [index(3, 3), index(5, 3)] == [12, 14]
    assert [index(6), index(7)] == [15, 16]
    assert len(run(model, ids, record=True).hidden_states) == 17


def test_the_message_channel_matters_in_this_test_model(model, ids):
    # Guard for the tests below: if messages had no effect, "edits change nothing" would pass vacuously.
    assert not torch.allclose(run(model, ids, passes=2).logits, run(model, ids, passes=3).logits, atol=1e-4)


def test_an_identity_edit_leaves_the_output_bitwise_unchanged(model, ids):
    clean = run(model, ids).logits
    with edit_message_source(model, lambda pass_k, b2, b3: (b2, b3)):
        edited = run(model, ids).logits
    assert torch.equal(edited, clean)


def test_the_edit_function_is_given_the_previous_passes_block_sums_once_per_pass(model, ids):
    recorded = run(model, ids, record=True).hidden_states
    index = VisitIndex(model.config, passes=3)
    seen = []

    def spy(pass_k, b2, b3):
        seen.append((pass_k, b2.clone(), b3.clone()))
        return b2, b3

    with edit_message_source(model, spy):
        run(model, ids)

    assert [pass_k for pass_k, _, _ in seen] == [2, 3]
    for pass_k, b2, b3 in seen:
        assert torch.equal(b2, recorded[index(3, pass_k - 1)])  # block 2 ends at layer 3
        assert torch.equal(b3, recorded[index(5, pass_k - 1)])  # block 3 ends at layer 5


def test_feeding_pass_three_the_pass_one_state_reproduces_the_two_pass_model(model, ids):
    two_pass = run(model, ids, passes=2).logits
    index = VisitIndex(model.config, passes=3)
    clean = run(model, ids, record=True).hidden_states
    pass_one = (clean[index(3, 1)], clean[index(5, 1)])

    def replay(pass_k, b2, b3):
        return pass_one if pass_k == 3 else (b2, b3)

    with edit_message_source(model, replay):
        replayed = run(model, ids, record=True)

    # Equal as functions; not asserted bitwise because the same arithmetic run twice on CPU can differ in the last
    # bit (threaded BLAS), and here the two sides are separate computations. Unedited, the gap is > 1e-4 (see above).
    torch.testing.assert_close(replayed.logits, two_pass, rtol=0, atol=1e-6)
    # and pass 3 itself became a repeat of pass 2
    torch.testing.assert_close(replayed.hidden_states[index(5, 3)], clean[index(5, 2)], rtol=0, atol=1e-6)


def test_the_edit_is_removed_when_the_context_exits(model, ids):
    clean = run(model, ids).logits
    with edit_message_source(model, lambda pass_k, b2, b3: (torch.zeros_like(b2), torch.zeros_like(b3))):
        zeroed = run(model, ids).logits
    assert not torch.equal(zeroed, clean)
    assert torch.equal(run(model, ids).logits, clean)
