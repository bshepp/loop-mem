"""Tables for a Phase 3 run: the routing statistics on arrays with known overlaps, and the whole script on a tiny model."""

import json

import numpy as np
import pytest

from loopmem.runs import inkling_summary as summary


def _experts(offset: int, positions: int) -> tuple[np.ndarray, np.ndarray]:
    """Three passes, two layers, two experts per position. Pass 2 repeats pass 1; pass 3 uses other experts; every
    position, layer and prompt (through ``offset``) has experts of its own."""
    first = np.array([[[offset + 10 * layer + 2 * t, offset + 10 * layer + 2 * t + 1] for t in range(positions)] for layer in range(2)])
    experts = np.stack([first, first, first + 1000])
    return experts, experts[..., 0]


def test_routing_statistics_on_arrays_with_known_overlaps():
    experts, top1 = {}, {}
    experts["a"], top1["a"] = _experts(0, 6)
    experts["b"], top1["b"] = _experts(200, 5)
    rows = {r["passes"]: r for r in summary.routing_statistics(experts, top1)}
    assert set(rows) == {"1 -> 2", "2 -> 3", "1 -> 3"}
    same, other = rows["1 -> 2"], rows["2 -> 3"]
    assert same["positions"] == 5 + 4  # the first position of each prompt is left out
    assert same["top_k_overlap"] == 1.0 and same["top1_switch_rate"] == 0.0
    assert same["top_k_overlap_other_position"] == 0.0 and same["top1_switch_rate_other_position"] == 1.0
    assert same["top_k_overlap_other_prompt"] == 0.0 and same["top1_switch_rate_other_prompt"] == 1.0
    assert other["top_k_overlap"] == 0.0 and other["top1_switch_rate"] == 1.0
    assert same["top_k_overlap_by_layer"] == [1.0, 1.0]


def test_half_shared_experts_give_an_overlap_of_one_half():
    experts, top1 = _experts(0, 6)
    experts[1, :, :, 1] += 500  # pass 2 keeps the first expert of pass 1 and changes the second
    rows = {r["passes"]: r for r in summary.routing_statistics({"a": experts, "b": experts + 2000}, {"a": top1, "b": top1 + 2000})}
    assert rows["1 -> 2"]["top_k_overlap"] == 0.5 and rows["1 -> 2"]["top1_switch_rate"] == 0.0


def test_pooled_leaves_out_the_first_position_of_every_prompt():
    arrays = {"a": {"x": np.array([[9.0, 1.0, 2.0]])}, "b": {"x": np.array([[9.0, 3.0]])}, "c": {}}
    np.testing.assert_array_equal(summary.pooled(arrays, "x"), [[1.0, 2.0, 3.0]])
    assert summary.pooled(arrays, "y") is None


def test_tables_are_written_for_a_run_on_a_tiny_model(tmp_path):
    pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")
    import torch
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    from loopmem.runs import inkling_phase3 as phase3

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
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "message" in name:
                param.normal_(std=0.3)
    cfg = {"capture": {"passes": 3, "coordinates": [5, 17], "state_sample_rate": 0.5, "seed": 0}, "verify": True, "positions": {"controls": 2, "seed": 0},
           "depth_reference": True}  # fmt: skip
    prompts = [
        {"id": "a", "category": "arithmetic", "input_ids": [5, 9, 2, 7, 1, 3, 11, 40], "position_classes": {"first": [0], "punctuation": [3], "repeat": []}},
        {"id": "b", "category": "arithmetic", "input_ids": [8, 4, 6, 1, 2, 9, 30, 12, 44, 3], "position_classes": {"first": [0], "punctuation": [2, 6], "repeat": [4]}},
        {"id": "c", "category": "prose", "input_ids": [7, 7, 3, 2, 50, 61, 9]},
    ]
    (tmp_path / "raw").mkdir()
    (tmp_path / "prompts").mkdir()
    means = phase3.mean_messages_over(model, prompts, passes=3)
    donor = None
    for i, prompt in enumerate(prompts):
        tested = i < 2  # the last prompt has no necessity or routing test
        record, arrays, donor = phase3.analyse_prompt(model, prompt, cfg, means if tested else None, donor if tested else None, 11 if i < 2 else None)
        np.savez_compressed(tmp_path / "raw" / f"{prompt['id']}.npz", **arrays)
        (tmp_path / "prompts" / f"{prompt['id']}.json").write_text(json.dumps(phase3.to_jsonable(record)), encoding="utf-8")
    manifest = {
        "run_id": "tiny", "model": {"shipped_passes": 3}, "git_commit": "test",
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts],
    }  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    summary.main(str(tmp_path))
    text = (tmp_path / "tables.md").read_text(encoding="utf-8")
    for heading in ("## Run", "## Weight of the cross-pass readers on block 3", "## Tracked coordinates", "## Steps between passes",
                    "## Output by pass count", "## First answer token", "## Message necessity", "## Share of each layer input that comes from the message",
                    "## Routing between passes", "## Forced routing", "## Routing under a replaced message", "## Low-information positions",
                    "## Depth-wise channel as the reference"):  # fmt: skip
        assert heading in text, heading
    assert "EXTRAPOLATION" in text  # pass counts 1 and 2 are out of distribution for a model trained at 3
    assert "3 of 3 prompts" in text and "nan" not in text.lower()
    assert "| punctuation | 3 | 2 |" in text and "| first | 2 | 2 |" in text  # class, reading pass, prompts
    depth = text.split("## Depth-wise channel as the reference")[1].split("## ")[0]
    rows = [line.split(" | ") for line in depth.splitlines() if line.startswith(("| 1 |", "| 2 |", "| 3 |"))]
    assert [row[0] for row in rows] == ["| 1", "| 2", "| 3"] and all(row[1] == "16" for row in rows)  # two tested prompts: 7 + 9 positions
    assert rows[0][5] == "–" and rows[0][6].startswith("–")  # pass 1 reads no message: nothing to set against
    assert float(rows[2][6].rstrip(" |")) > 0  # at pass 3: message effect over prelude effect
