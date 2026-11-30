"""The pass-counter run end to end on a tiny random model: stored states -> probe and subspaces -> partial replay."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.runs import inkling_counter as counter  # noqa: E402
from loopmem.runs import inkling_phase3 as phase3  # noqa: E402

HIDDEN = 64
CAPTURE = {"capture": {"passes": 3, "coordinates": [5], "state_sample_rate": 1.0, "seed": 0}}
PROBE = {"test_share": 0.3, "seed": 0, "l2": 1e-3, "rounds": 2}
REPLAY = {"k": 2, "source": 1, "controls": 3, "coordinates": [5], "seed": 0}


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


@pytest.fixture(scope="module")
def run(model, tmp_path_factory):
    """A Phase 3 output folder for ten short prompts, as ``inkling_phase3`` writes it."""
    folder = tmp_path_factory.mktemp("phase3")
    (folder / "raw").mkdir()
    (folder / "prompts").mkdir()
    g = torch.Generator().manual_seed(1)
    prompts = []
    for i in range(10):
        ids = torch.randint(2, 120, (int(torch.randint(8, 14, (1,), generator=g)),), generator=g).tolist()
        prompt = {"id": f"p{i:02d}", "category": "even" if i % 2 == 0 else "odd", "input_ids": ids}
        record, arrays, _ = phase3.analyse_prompt(model, prompt, CAPTURE, None, None, None)
        np.savez_compressed(folder / "raw" / f"{prompt['id']}.npz", **arrays)
        (folder / "prompts" / f"{prompt['id']}.json").write_text(json.dumps(phase3.to_jsonable(record)), encoding="utf-8")
        prompts.append(prompt)
    return folder, prompts


def test_stored_states_are_loaded_without_the_first_position(run):
    folder, prompts = run
    samples = counter.load_samples(folder)
    assert set(samples) == {p["id"] for p in prompts}
    for p in prompts:
        s = samples[p["id"]]
        assert s["category"] == p["category"]
        assert s["states"].shape == (3, len(p["input_ids"]) - 1, 2 * HIDDEN) and s["states"].dtype == torch.float32
        assert 0 not in s["positions"]


def test_the_fit_holds_out_whole_prompts_and_returns_subspaces_with_their_report(run):
    folder, _ = run
    samples = counter.load_samples(folder)
    fit = counter.fit_counter(samples, PROBE, HIDDEN)
    report = fit["report"]
    assert len(report["test_prompts"]) == 3 and not set(report["test_prompts"]) & set(report["fit_prompts"])
    assert report["chance"] == pytest.approx(1 / 3)
    assert set(fit["subspaces"]) == {"class_means", "probe", "pass2_minus_pass1"}
    assert fit["subspaces"]["class_means"].shape == (2, 2 * HIDDEN) and fit["subspaces"]["pass2_minus_pass1"].shape == (1, 2 * HIDDEN)
    for name in ("whole_state", "block2_only", "block3_only", "passes_2_and_3_only", "after_removing_class_means", "after_removing_probe"):
        assert {"accuracy", "control_accuracy", "selectivity"} <= set(report["probes"][name]), name
    assert len(report["iterated"]) == 2 and report["iterated"][1]["dimension_removed_before"] == 2
    assert fit["covariance"].shape == (2 * HIDDEN, 2 * HIDDEN)
    # the class-mean subspace contains the difference between the mean views of pass 2 and pass 1 of the fit prompts
    x, y = counter.views(samples, report["fit_prompts"], HIDDEN)
    difference = x[y == 1].mean(0) - x[y == 0].mean(0)
    basis = fit["subspaces"]["class_means"]
    torch.testing.assert_close((difference @ basis.T) @ basis, difference, rtol=0, atol=1e-4)
    json.dumps(report)


def test_replay_reports_every_subspace_next_to_its_matched_controls(model, run):
    folder, prompts = run
    samples = counter.load_samples(folder)
    fit = counter.fit_counter(samples, PROBE, HIDDEN)
    controls = counter.controls_for(fit, REPLAY)
    assert {name: len(c) for name, c in controls.items()} == {"class_means": 3, "probe": 3, "pass2_minus_pass1": 3}
    for name, bases in controls.items():
        for basis in bases:
            assert basis.shape == fit["subspaces"][name].shape
            torch.testing.assert_close(basis @ basis.T, torch.eye(len(basis)), rtol=0, atol=1e-4)
    by_id = {p["id"]: p for p in prompts}
    records = [counter.replay_prompt(model, by_id[i], fit, controls, REPLAY, passes=3) for i in fit["report"]["test_prompts"][:2]]
    record = records[0]
    assert set(record["subspaces"]) == {"class_means", "probe", "pass2_minus_pass1", "whole_state"}
    assert record["subspaces"]["whole_state"]["candidate"]["state_likeness"] == pytest.approx(1.0, abs=1e-3)
    assert record["subspaces"]["whole_state"]["controls"] == []
    assert len(record["subspaces"]["class_means"]["controls"]) == 3
    assert "probe_share_by_pass" in record["subspaces"]["probe"]["candidate"]
    json.dumps(record)

    summary = counter.summarise(records)
    assert summary["prompts"] == 2
    row = summary["subspaces"]["class_means"]["kl_from_clean"]
    values = [np.mean([r["subspaces"]["class_means"]["controls"][c]["kl_from_clean"] for r in records]) for c in range(3)]
    assert row["controls_min"] == pytest.approx(min(values)) and row["controls_max"] == pytest.approx(max(values))
    assert row["candidate"] == pytest.approx(np.mean([r["subspaces"]["class_means"]["candidate"]["kl_from_clean"] for r in records]))
    assert row["candidate_above_every_control"] == (row["candidate"] > row["controls_max"])
    assert summary["subspaces"]["whole_state"]["state_likeness"]["controls_max"] is None
    assert "share_read_as_replayed_pass" in summary["subspaces"]["probe"]
    json.dumps(summary)
