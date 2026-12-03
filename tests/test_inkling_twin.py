"""Twin trajectories on a tiny random model: the perturbed start, the bookkeeping, and the run from a config."""

import copy
import json

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.metrics.classify import Thresholds  # noqa: E402
from loopmem.runs import inkling_twin as twin  # noqa: E402

HIDDEN = 64
FROZEN = Thresholds(tail=3, max_lag=8, converged_step=0.01, drift_update_cosine=0.95, drift_step_ratio=0.9, chaos_rate=0.1)
SECTION = {"passes": 7, "seed": 0, "windows": [4, 6, 7, 12], "decode_pass_counts": [3, 7, 9]}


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
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "message" in name:
                param.normal_(std=0.3)
    return model


PROMPT = {"id": "p00", "category": "even", "input_ids": [5, 17, 99, 3, 42, 8, 61, 23, 77]}


def test_one_prompt_run_twice(model):
    record, arrays = twin.analyse_prompt(model, PROMPT, SECTION, FROZEN, 1e-4)
    positions = len(PROMPT["input_ids"]) - 1
    assert record["positions"] == positions and record["passes"] == 7 and len(record["growth_of_the_whole_perturbation_by_pass"]) == 6
    assert set(record["decode"]) == {3, 7} and set(record["forms"]["state"]["labels"]) == {4, 6, 7}  # what does not fit the run is left out
    distance = arrays["state/twin_distance"]
    assert distance.shape == (7, positions)
    np.testing.assert_allclose(distance[0], 1e-4, rtol=2e-2)  # the twin starts the frozen distance away, at every position
    assert np.isnan(arrays["state/relative_step"][0]).all() and np.isfinite(arrays["state/relative_step"][1:]).all()
    # the unperturbed run is the loop's own, and the growth is that of the whole perturbation
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(PROMPT["input_ids"])[None])
        states = loop.run(7)[:, 0]
    step = (torch.linalg.vector_norm(states[1:] - states[:-1], dim=-1) / torch.linalg.vector_norm(states[:-1], dim=-1))[:, 1:]
    np.testing.assert_allclose(arrays["state/relative_step"][1:], step.numpy(), rtol=1e-4)
    for form in twin.FORMS:
        for w, counts in record["forms"][form]["labels"].items():
            assert sum(counts.values()) == positions and arrays[f"{form}/labels/{w}"].shape == (positions,)
            assert np.isfinite(arrays[f"{form}/separation_rate/{w}"]).all()
    for found in record["decode"].values():
        assert found["kl_from_the_unperturbed_output"] >= -1e-9 and 0 <= found["top_token_agrees"] <= 1
        assert found["next_token_loss_of_the_twin"] == pytest.approx(found["next_token_loss"], abs=0.05)
    # a different seed is a different twin; the same seed the same one
    again, _ = twin.analyse_prompt(model, PROMPT, SECTION, FROZEN, 1e-4)
    other, _ = twin.analyse_prompt(model, PROMPT, dict(SECTION, seed=1), FROZEN, 1e-4)
    assert again["growth_of_the_whole_perturbation_by_pass"] == record["growth_of_the_whole_perturbation_by_pass"]
    assert other["growth_of_the_whole_perturbation_by_pass"] != record["growth_of_the_whole_perturbation_by_pass"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"))])
def test_the_whole_run_from_a_config(model, tmp_path, monkeypatch, device):
    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    g = torch.Generator().manual_seed(1)
    prompts = [{"id": f"p{i:02d}", "category": "even" if i % 2 == 0 else "odd", "text": " ".join(str(int(t)) for t in torch.randint(2, 120, (8 + i,), generator=g))} for i in range(4)]
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump({
            "run_id": "tiny_twin", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3},
            "prompts": {"file": str(tmp_path / "prompts.jsonl"), "per_category": 100, "seed": 0, "max_tokens": 64}, "twin": SECTION,
        }),
        encoding="utf-8",
    )  # fmt: skip
    placed = model if device == "cpu" else copy.deepcopy(model).to(device)
    monkeypatch.setattr(twin, "load_model", lambda cfg: (placed, Numbers(), "tiny"))
    twin.main(str(config))
    first = (out / "prompts" / "p00.json").stat().st_mtime_ns
    twin.main(str(config))  # nothing is run again
    assert (out / "prompts" / "p00.json").stat().st_mtime_ns == first
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["twin_rel_eps"] == 1e-4 and manifest["host"]["device"].startswith(device) and "out of distribution" in manifest["extrapolation"]
    assert manifest["thresholds"]["chaos_rate"] == 0.1 and len(manifest["prompts"]) == 4
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["prompts"] == 4 and summary["positions"] == sum(7 + i for i in range(4)) and summary["passes"] == 7
    for form in twin.FORMS:
        f = summary["forms"][form]
        assert set(f["windows"]) == {"4", "6", "7"} and len(f["median_twin_distance_by_pass"]) == 7 and f["median_relative_step_by_pass"][0] is None
        for e in f["windows"].values():
            assert sum(e["share"].values()) == pytest.approx(1.0) and 0 <= e["share_with_rate_above_the_threshold"] <= 1
    assert summary["forms"]["state"]["median_twin_distance_by_pass"][0] == pytest.approx(1e-4, rel=2e-2)
    assert len(summary["growth_of_the_whole_perturbation_by_pass"]["median"]) == 6 and set(summary["decode"]) == {"3", "7"}
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "**EXTRAPOLATION:**" in text and "chaotic, %" in text and "## The outputs of the two runs" in text and "nan" not in text.lower()
