"""The marker edit in the state the output layers read, on a tiny random model."""

import json

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.runs import inkling_coda_marker as marker  # noqa: E402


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


def test_the_edit_and_the_whole_run(model, tmp_path, monkeypatch):
    import yaml

    prompt = {"id": "p00", "category": "c", "input_ids": [5, 17, 99, 3, 42, 8, 61, 23, 77]}
    record = marker.analyse_prompt(model, prompt, 5, [9, 20, 33])
    assert set(record["by_passes"]) == {1, 2}
    for n, found in record["by_passes"].items():
        assert found["kl_from_the_three_pass_output"] > 0 and len(found["removed_by_other_coordinates_given_their_pass_3_value"]) == 3 == len(found["removed_by_other_coordinates_moved_as_far_as_the_marker"])
    # the first kind of control at the marker's own coordinate is the marker's edit: check one edit by hand
    with torch.no_grad():
        ids = torch.tensor(prompt["input_ids"])
        loop = inkling_loop.bind(model, ids[None])
        states = loop.run(3)
        target = torch.log_softmax(loop.readout(states[2])[0].double(), dim=-1)
        kl = lambda s: float((target.exp() * (target - torch.log_softmax(loop.readout(s)[0].double(), dim=-1))).sum(-1)[1:].sum())  # noqa: E731
        changed = states[1].clone()
        changed[0, :, 64 + 5] = states[2][0, :, 64 + 5]
    assert record["by_passes"][2]["removed_by_the_marker"] == pytest.approx(kl(states[1]) - kl(changed), abs=1e-9)

    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    g = torch.Generator().manual_seed(1)
    rows = [{"id": f"p{i:02d}", "category": "c", "text": " ".join(str(int(t)) for t in torch.randint(2, 120, (8 + i,), generator=g))} for i in range(2)]
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps(p) for p in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3},
        "prompts": {"file": str(tmp_path / "prompts.jsonl"), "per_category": 100, "seed": 0, "max_tokens": 64}, "marker": {"coordinate": 5, "controls": 4, "seed": 0},
    }), encoding="utf-8")  # fmt: skip
    monkeypatch.setattr(marker, "load_model", lambda cfg: (model, Numbers(), "tiny"))
    marker.main(str(tmp_path / "run.yaml"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["prompts"] == 2 and set(summary["by_passes"]) == {"1", "2"}
    for found in summary["by_passes"].values():
        c = found["other_coordinates_given_their_pass_3_value"]
        assert c["min"] <= c["median"] <= c["max"] and isinstance(found["marker_exceeds_every_control_of_the_second_kind"], bool)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["control_coordinates"]) == 4 and 5 not in manifest["control_coordinates"]
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "**EXTRAPOLATION:**" in text and "share removed by the marker" in text and "nan" not in text.lower()
