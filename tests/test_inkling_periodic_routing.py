"""Periodic routing on a tiny random model: the bookkeeping, and what holds by construction."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.metrics.classify import Thresholds  # noqa: E402
from loopmem.runs import inkling_periodic_routing as periodic  # noqa: E402

FROZEN = Thresholds(tail=3, max_lag=8, converged_step=0.01, drift_update_cosine=0.95, drift_step_ratio=0.9, chaos_rate=0.1)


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
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "message" in name:
                param.normal_(std=0.3)
    return model


def test_one_prompt_and_the_whole_run(model, tmp_path, monkeypatch):
    import yaml

    prompt = {"id": "p00", "category": "even", "input_ids": [5, 17, 99, 3, 42, 8, 61, 23, 77, 31, 12]}
    section = {"passes": 10, "decode_pass_counts": [3, 6, 9, 10, 12]}
    record, arrays = periodic.analyse_prompt(model, prompt, section, FROZEN)
    positions = len(prompt["input_ids"]) - 1
    assert arrays["free/return"].shape == arrays["periodic/return"].shape == (7, positions) and arrays["free/step"].shape == (9, positions)
    # the two runs are the same run up to pass 6: the returns of passes 4, 5 and 6 and the first five steps agree
    assert np.array_equal(arrays["free/return"][:3], arrays["periodic/return"][:3]) and np.array_equal(arrays["free/step"][:5], arrays["periodic/step"][:5])
    assert not np.array_equal(arrays["free/return"][3:], arrays["periodic/return"][3:])  # after that the routing is another
    assert arrays["free/experts_changed"].shape == (7, positions) and arrays["free/experts_changed"].dtype == bool
    assert set(record["loss"]["free"]) == {3, 6, 9, 10} and record["loss"]["free"][6] == pytest.approx(record["loss"]["periodic"][6]) and record["loss_positions"] == positions - 1
    assert sum(record["labels"]["free"].values()) == positions == sum(record["labels"]["periodic"].values())

    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    g = torch.Generator().manual_seed(1)
    rows = [{"id": f"p{i:02d}", "category": "c", "text": " ".join(str(int(t)) for t in torch.randint(2, 120, (8 + i,), generator=g))} for i in range(2)]
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps(p) for p in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3},
        "prompts": {"file": str(tmp_path / "prompts.jsonl"), "per_category": 100, "seed": 0, "max_tokens": 64}, "periodic": section,
    }), encoding="utf-8")  # fmt: skip
    monkeypatch.setattr(periodic, "load_model", lambda cfg: (model, Numbers(), "tiny"))
    periodic.main(str(tmp_path / "run.yaml"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["prompts"] == 2 and summary["positions"] == 7 + 8 and summary["passes"] == 10
    for name in ("free", "periodic"):
        s = summary[name]
        assert len(s["median_return_after_three_passes_by_pass"]) == 7 and sum(s["classes_at_the_last_pass"].values()) == pytest.approx(1.0) and set(s["next_token_loss_by_pass_count"]) == {"3", "6", "9", "10"}
    assert len(summary["free"]["share_of_positions_whose_experts_differ_from_three_passes_before_by_pass"]) == 7
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "**EXTRAPOLATION:**" in text and "periodic routing" in text and "nan" not in text.lower()
