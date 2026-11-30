"""Step-by-step driver for Inkling's loop, checked against the library's own forward pass.

Run on a tiny randomly initialised model of the real architecture (two prelude layers, a four-layer core in two
blocks, two coda layers). Needs the transformers release that contains ``inkling2_loop``; skipped elsewhere.
"""

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.hooks.inkling import VisitIndex  # noqa: E402
from loopmem.interventions.inkling_messages import edit_message_source  # noqa: E402

HIDDEN = 64


@pytest.fixture(scope="module")
def model():
    config = Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=HIDDEN, num_hidden_layers=8,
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
    return torch.tensor([[5, 9, 2, 7, 1, 3, 11, 40], [8, 4, 6, 1, 2, 9, 30, 12]])


def library(model, ids, passes: int, record: bool = False):
    model.config.loop_num_passes = passes
    try:
        with torch.no_grad():
            return model(input_ids=ids, use_cache=False, output_hidden_states=record)
    finally:
        model.config.loop_num_passes = 3


def test_states_are_the_two_core_block_sums_of_each_pass(model, ids):
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
        states = loop.run(4)
    assert loop.first_pass == 1 and states.shape == (4, 2, 8, 2 * HIDDEN)
    recorded = library(model, ids, 4, record=True).hidden_states
    index = VisitIndex(model.config, passes=4)
    for k in (1, 2, 3, 4):
        state = loop.state_after(states, k)
        torch.testing.assert_close(state[..., :HIDDEN], recorded[index(3, k)], rtol=0, atol=1e-6)  # block 2: layers 2-3
        torch.testing.assert_close(state[..., HIDDEN:], recorded[index(5, k)], rtol=0, atol=1e-6)  # block 3: layers 4-5


@pytest.mark.parametrize("passes", [1, 2, 3, 5])
def test_output_layers_on_the_state_of_pass_k_give_the_k_pass_model(model, ids, passes):
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
        logits = loop.readout(loop.run(passes)[-1])
    torch.testing.assert_close(logits, library(model, ids, passes).logits, rtol=0, atol=1e-5)


def test_a_pass_is_a_function_of_the_previous_state_only(model, ids):
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
        states = loop.run(3)
        assert torch.equal(loop.step(states[0]), states[1])  # feeding pass 3 the state of pass 1 repeats pass 2
        assert not torch.allclose(loop.step(states[1]), states[1])


def test_edits_through_the_loop_match_the_hook_on_the_library_forward(model, ids):
    """The same intervention two ways: an edit in the driver, and the hook that rewrites what the library's own
    forward lets pass 3 read."""

    def halve(state: torch.Tensor) -> torch.Tensor:
        return state * 0.5

    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
        driven = loop.readout(loop.run(3, edits={2: halve})[-1])
        with edit_message_source(model, lambda k, b2, b3: (b2 * 0.5, b3 * 0.5) if k == 3 else (b2, b3)):
            hooked = library(model, ids, 3).logits
    torch.testing.assert_close(driven, hooked, rtol=0, atol=1e-5)
    assert not torch.allclose(driven, library(model, ids, 3).logits, atol=1e-4)


def test_editing_what_the_output_layers_read_changes_the_output_only(model, ids):
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
        states = loop.run(3)
        changed = states[-1].clone()
        changed[..., :HIDDEN] += 0.5
        assert not torch.allclose(loop.readout(changed), loop.readout(states[-1]), atol=1e-4)


def test_prelude_output_is_exposed_for_the_variance_comparison(model, ids):
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
    recorded = library(model, ids, 3, record=True).hidden_states
    index = VisitIndex(model.config, passes=3)
    torch.testing.assert_close(loop.prelude_output, recorded[index(1)], rtol=0, atol=1e-6)  # block 1: layers 0-1
