"""The routing test of twin separation on a tiny random model: the bookkeeping, and what holds by construction."""

import json

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.runs import inkling_twin_routing as routing  # noqa: E402

SECTION = {"passes": 5, "seed": 0, "far": 0.01, "near": 0.001}
PROMPT = {"id": "p00", "category": "even", "input_ids": [5, 17, 99, 3, 42, 8, 61, 23, 77, 31, 12]}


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


def test_no_perturbation_no_flip_and_a_large_one_flips(model):
    record, arrays = routing.analyse_prompt(model, PROMPT, SECTION, 0.0)
    positions = len(PROMPT["input_ids"]) - 1
    assert arrays["free"].shape == arrays["forced"].shape == (5, positions) and arrays["flip"].shape == (4, positions)
    assert arrays["free"].max() == 0 and arrays["forced"].max() == 0 and not arrays["flip"].any() and record["cells_with_a_different_expert_choice"] == 0
    record, arrays = routing.analyse_prompt(model, PROMPT, SECTION, 0.5)
    assert arrays["free"][0] == pytest.approx(0.5, rel=2e-2) and arrays["forced"][0] == pytest.approx(0.5, rel=2e-2)  # both twins start the same distance away
    assert arrays["flip"].any() and record["cells_with_a_different_expert_choice"] == int(arrays["flip"].sum()) and arrays["flip_layers"].max() <= 4
    assert record["free_twin_positions_apart_at_the_end"] == int((arrays["free"][-1] > 0.01).sum())
    assert not (arrays["free"] == arrays["forced"]).all()  # with other experts the forced twin is another run
    a = torch.tensor([[[[0, 1], [2, 3]]]])
    assert not routing.differ(a, a.flip(-1)).any() and routing.differ(a, torch.tensor([[[[0, 1], [2, 0]]]])).tolist() == [[False, True]]


def test_the_whole_run_from_a_config(model, tmp_path, monkeypatch):
    import yaml

    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    g = torch.Generator().manual_seed(1)
    rows = [{"id": f"p{i:02d}", "category": "even" if i % 2 == 0 else "odd", "text": " ".join(str(int(t)) for t in torch.randint(2, 120, (8 + i,), generator=g))} for i in range(3)]
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps(p) for p in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3},
        "prompts": {"file": str(tmp_path / "prompts.jsonl"), "per_category": 100, "seed": 0, "max_tokens": 64}, "twin": SECTION,
    }), encoding="utf-8")  # fmt: skip
    monkeypatch.setattr(routing, "load_model", lambda cfg: (model, Numbers(), "tiny"))
    routing.main(str(tmp_path / "run.yaml"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["prompts"] == 3 and summary["positions"] == sum(7 + i for i in range(3))
    assert len(summary["free_twin"]["median_distance_by_pass"]) == 5 and summary["free_twin"]["median_distance_by_pass"][0] == pytest.approx(1e-4, rel=2e-2)
    assert 0 <= summary["forced_twin"]["share_of_positions_apart_at_the_end"] <= 1 and set(summary["separations"]) >= {"positions_that_separate"}
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "**EXTRAPOLATION:**" in text and "twin with the unperturbed run's experts" in text and "nan" not in text.lower()
    # summarise on arrays made by hand: one position separates in pass 3 with a flip at an earlier position, one never does
    import numpy as np

    (tmp_path / "hand" / "raw").mkdir(parents=True)
    free = np.array([[1e-4, 1e-4, 1e-4], [1e-4, 1e-4, 1e-4], [1e-4, 0.2, 1e-4], [1e-4, 0.2, 1e-4]])
    flip = np.zeros((3, 3), dtype=bool)
    flip[1, 0] = True  # pass 3, the position before the one that separates
    np.savez(tmp_path / "hand" / "raw" / "x.npz", free=free, forced=np.full_like(free, 1e-5), flip=flip)
    found = routing.summarise(tmp_path / "hand", ["x"], 0.01, 0.001)
    s = found["separations"]
    assert s["positions_that_separate"] == 1 and s["with_a_different_expert_choice_at_that_position_in_that_pass"] == 0.0 and s["with_one_at_that_position_or_an_earlier_one_in_that_pass"] == 1.0
    assert found["free_twin"]["prompts_with_a_position_apart"] == 1 and found["forced_twin"]["prompts_with_a_position_apart"] == 0
    assert found["positions_that_stay_together"]["cells"] == 6 and found["positions_that_stay_together"]["share_of_cells_with_a_different_expert_choice"] == pytest.approx(1 / 6)
