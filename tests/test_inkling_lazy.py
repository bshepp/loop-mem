"""Low-memory Inkling loader: experts stay packed on disk and are decoded per use.

The reference is stock transformers, which de-quantises every expert at load. Both loaders are pointed at the same
tiny synthetic checkpoint in the original packed format (NVFP4 layers followed by MXFP8 layers, as in the real
model) and must compute the same function. Needs the transformers release that contains ``inkling2_loop``; skipped
elsewhere.
"""

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling  # noqa: E402

HIDDEN, INTER, EXPERTS, LAYERS, NVFP4_LAYERS = 64, 32, 4, 8, 6


def _tiny_config() -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=HIDDEN, num_hidden_layers=LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=8, d_rel=4, rel_extent=16, max_position_embeddings=64,
        layer_types=["hybrid_sliding", "hybrid"] * 4, n_layers_per_attn_res_block=2,
        moe_intermediate_size=INTER, n_routed_experts=EXPERTS, num_experts_per_tok=2,
        loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3, loop_gate_rank=8,
        eos_token_id=1,
    )  # fmt: skip


def _fp8(low: int, high: int, shape, gen) -> torch.Tensor:
    """Random FP8 E4M3 values with bit patterns in [low, high) and random sign; avoids the NaN patterns."""
    magnitude = torch.randint(low, high, shape, generator=gen, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, generator=gen, dtype=torch.uint8) * 0x80
    return (magnitude | sign).view(torch.float8_e4m3fn)


def _packed_experts(layer: int, gen) -> dict[str, torch.Tensor]:
    base = f"model.llm.layers.{layer}.mlp.experts"
    out = {}
    for kind, rows, cols in (("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)):
        if layer < NVFP4_LAYERS:
            out[f"{base}.{kind}_weight"] = torch.randint(0, 256, (EXPERTS, rows, cols // 2), generator=gen, dtype=torch.uint8)
            scale = torch.randint(0x28, 0x38, (EXPERTS, rows, cols // 16), generator=gen, dtype=torch.uint8)
            out[f"{base}.{kind}_weight_scale"] = scale.view(torch.float8_e4m3fn)  # positive, 0.25 .. 1
            out[f"{base}.{kind}_weight_amax"] = torch.rand(EXPERTS, generator=gen) + 0.5
            out[f"{base}.{kind}_weight_outer_scale_denominator"] = torch.tensor([6.0])
        else:
            out[f"{base}.{kind}_weight"] = _fp8(0x20, 0x38, (EXPERTS, rows, cols), gen)  # +-0.125 .. 1
            out[f"{base}.{kind}_weight_scale"] = torch.randint(125, 128, (EXPERTS, rows, cols // 32), generator=gen, dtype=torch.uint8)
    return out


@pytest.fixture(scope="module")
def packed_dir(tmp_path_factory):
    """A tiny checkpoint in the original format with packed experts, as the official files store them."""
    dense = tmp_path_factory.mktemp("dense")
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(_tiny_config()).eval()
    with torch.no_grad():  # give the cross-pass machinery something to do: queries and gates start at zero
        for name, param in model.named_parameters():
            if "message" in name:
                param.normal_(std=0.5)
    model.save_pretrained(dense)

    tensors = {}
    with safe_open(str(dense / "model.safetensors"), framework="pt") as fh:
        for key in fh.keys():
            if ".mlp.experts." not in key:
                tensors[key] = fh.get_tensor(key)
    gen = torch.Generator().manual_seed(1)
    for layer in range(LAYERS):
        tensors.update(_packed_experts(layer, gen))
    tensors["model.visual.proj_out.weight"] = torch.zeros(4, 4)  # stands in for the vision tower

    packed = tmp_path_factory.mktemp("packed")
    save_file(tensors, str(packed / "model.safetensors"))
    (packed / "config.json").write_text((dense / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    return packed


@pytest.fixture(scope="module")
def lazy_model(packed_dir, tmp_path_factory):
    slim = tmp_path_factory.mktemp("slim")
    inkling.write_expertless_copy(packed_dir, slim)
    return inkling.load_lazy(slim, packed_dir / "model.safetensors")


@pytest.fixture()
def ids():
    return torch.tensor([[5, 9, 2, 7, 1, 3, 11, 40, 41, 42]])


def test_lazy_model_computes_the_same_logits_as_the_stock_dequantised_model(packed_dir, lazy_model, ids):
    stock = Inkling2LoopForCausalLM.from_pretrained(packed_dir, dtype=torch.float32).eval()
    with torch.no_grad():
        want = stock(input_ids=ids, use_cache=False).logits
        got = lazy_model(input_ids=ids, use_cache=False).logits
    assert want.abs().max().item() > 1e-3  # the comparison is not between two all-zero outputs
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("passes", [1, 2])
def test_lazy_model_agrees_with_stock_at_other_pass_counts(packed_dir, lazy_model, ids, passes):
    # One pass runs no message machinery at all; two passes run it once. Higher counts are deliberately not compared
    # at this tolerance: this randomly initialised model amplifies float round-off about five-fold per pass (the
    # stock model disagrees with *itself* by 1e-3 at five passes after a 1e-7 relative nudge of its input), and the
    # two loaders sum expert outputs in different orders, so they start about 1e-7 apart.
    stock = Inkling2LoopForCausalLM.from_pretrained(packed_dir, dtype=torch.float32).eval()
    stock.config.loop_num_passes = lazy_model.config.loop_num_passes = passes
    try:
        with torch.no_grad():
            want = stock(input_ids=ids, use_cache=False).logits
            got = lazy_model(input_ids=ids, use_cache=False).logits
    finally:
        lazy_model.config.loop_num_passes = 3
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_lazy_model_keeps_no_dense_expert_weights_in_memory(packed_dir, lazy_model):
    stock = Inkling2LoopForCausalLM.from_pretrained(packed_dir, dtype=torch.float32)
    expert_elements = LAYERS * EXPERTS * (2 * INTER * HIDDEN + HIDDEN * INTER)
    held = sum(p.numel() for p in lazy_model.parameters()) + sum(b.numel() for b in lazy_model.buffers())
    stock_held = sum(p.numel() for p in stock.parameters()) + sum(b.numel() for b in stock.buffers())
    assert held == stock_held - expert_elements


def test_expertless_copy_drops_expert_and_vision_tensors_and_keeps_the_rest(packed_dir, tmp_path):
    stats = inkling.write_expertless_copy(packed_dir, tmp_path)
    with safe_open(str(packed_dir / "model.safetensors"), framework="pt") as fh:
        source_keys = set(fh.keys())
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as fh:
        kept = set(fh.keys())
    dropped = source_keys - kept
    assert dropped and all(".mlp.experts." in k or k.startswith("model.visual.") for k in dropped)
    assert not any(".mlp.experts." in k or k.startswith("model.visual.") for k in kept)
    assert "model.llm.layers.0.mlp.gate.weight" in kept  # the router is not an expert weight
    assert stats["kept"] == len(kept) and stats["dropped"] == len(dropped)
    assert (tmp_path / "config.json").exists()


def test_jacobian_products_go_through_the_lazy_expert_loop_and_match_the_stock_model(packed_dir, lazy_model, ids):
    from loopmem.hooks import inkling_loop

    stock = Inkling2LoopForCausalLM.from_pretrained(packed_dir, dtype=torch.float32).eval().requires_grad_(False)
    short = ids[:, :6]
    with torch.no_grad():
        lazy_loop, stock_loop = inkling_loop.bind(lazy_model, short), inkling_loop.bind(stock, short)
        state = lazy_loop.run(2)[0]
    tangent = torch.randn(state.shape, generator=torch.Generator().manual_seed(0))
    with inkling_loop.reference_experts(lazy_model):  # nothing to switch on this loader; must not fail
        _, forward = torch.func.jvp(lazy_loop.step, (state,), (tangent,))
        (reverse,) = torch.func.vjp(lazy_loop.step, state)[1](tangent)
    with inkling_loop.reference_experts(stock):
        _, forward_stock = torch.func.jvp(stock_loop.step, (state,), (tangent,))
        (reverse_stock,) = torch.func.vjp(stock_loop.step, state)[1](tangent)
    assert forward_stock.abs().max() > 1e-3 and reverse_stock.abs().max() > 1e-3
    torch.testing.assert_close(forward, forward_stock, rtol=0, atol=1e-4 * float(forward_stock.abs().max()))
    torch.testing.assert_close(reverse, reverse_stock, rtol=0, atol=1e-4 * float(reverse_stock.abs().max()))


def test_a_lazy_model_with_an_expert_cache_computes_the_same_logits(packed_dir, lazy_model, ids, tmp_path):
    inkling.write_expertless_copy(packed_dir, tmp_path)
    cached = inkling.load_lazy(tmp_path, packed_dir / "model.safetensors", cache_gb=0.01)
    with torch.no_grad():
        want = lazy_model(input_ids=ids, use_cache=False).logits
        first = cached(input_ids=ids, use_cache=False).logits
        second = cached(input_ids=ids, use_cache=False).logits
    assert torch.equal(first, want) and torch.equal(second, want)
    statistics = cached.model.layers[0].mlp.experts.store.cache_statistics()
    assert statistics["hits"] >= statistics["misses"] > 0  # the second forward decoded nothing
    assert statistics["bytes"] <= statistics["budget"] == int(0.01 * 2**30)
