"""Handing a pass the counter content of an earlier state, on a tiny random model: the fit from stored states, the
replays against direct computation, and the run from a config on both devices."""

import copy
import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.runs import inkling_phase3 as phase3  # noqa: E402
from loopmem.runs import inkling_reset as reset  # noqa: E402

HIDDEN = 64
CAPTURE = {"capture": {"passes": 3, "coordinates": [5], "state_sample_rate": 1.0, "seed": 0}}
EDITS = [{"k": 2, "source": 1, "passes": 3}, {"k": 3, "source": 2, "passes": 4}, {"k": 3, "source": 1, "passes": 5}]
CFG = {
    "fit": {"test_share": 0.3, "seed": 0, "l2": 1e-3, "controls": 3},
    "candidates": {"mean_differences": [[2, 3]], "coordinates": [5]},
    "edits": EDITS,
    "replay": {"prompts": 2, "max_tokens": 64, "seed": 0},
}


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
    """A capture folder for twelve short prompts, as ``inkling_phase3`` writes it."""
    folder = tmp_path_factory.mktemp("capture")
    (folder / "raw").mkdir()
    (folder / "prompts").mkdir()
    g = torch.Generator().manual_seed(1)
    prompts = []
    for i in range(12):
        ids = torch.randint(2, 120, (int(torch.randint(8, 14, (1,), generator=g)),), generator=g).tolist()
        prompt = {"id": f"p{i:02d}", "category": "even" if i % 2 == 0 else "odd", "input_ids": ids}
        record, arrays, _ = phase3.analyse_prompt(model, prompt, CAPTURE, None, None, None)
        np.savez_compressed(folder / "raw" / f"{prompt['id']}.npz", **arrays)
        (folder / "prompts" / f"{prompt['id']}.json").write_text(json.dumps(phase3.to_jsonable(record)), encoding="utf-8")
        prompts.append(prompt)
    return folder, prompts


@pytest.fixture(scope="module")
def fitted(run, tmp_path_factory):
    folder, _ = run
    out = tmp_path_factory.mktemp("fit")
    report, arrays = reset.fit(folder, CFG, n_controls=3)
    (out / "fit.json").write_text(json.dumps(report), encoding="utf-8")
    np.savez_compressed(out / "fit.npz", **arrays)
    return reset.load_fit(out)


def test_the_fit_is_made_from_stored_states_of_prompts_that_are_then_left_alone(run, fitted):
    folder, prompts = run
    report = fitted["report"]
    assert report["hidden"] == HIDDEN and report["passes_in_the_stored_capture"] == 3
    assert not set(report["fit_prompts"]) & set(report["held_out_prompts"]) and len(report["held_out_prompts"]) == 4
    assert report["fit_positions_per_pass"] == sum(len(p["input_ids"]) - 1 for p in prompts if p["id"] in report["fit_prompts"])
    assert report["candidates"] == {"class_means": 2, "mean_of_pass3_minus_pass2": 1, "coordinate_5": 2}
    assert set(fitted["controls"]) == {"state2", "state3"}  # the states the edits touch
    for by_candidate in fitted["controls"].values():
        for name, controls in by_candidate.items():
            basis = fitted["candidates"][name]
            assert len(controls) == 3 and all(c.shape == basis.shape for c in controls)
            assert torch.allclose(controls[0] @ controls[0].T, torch.eye(len(basis)), atol=1e-4)
    assert 0 < report["share_of_the_edited_state_variance"]["state3/class_means"] < 1 and 0.3 <= report["probe_accuracy_on_held_out_prompts"] <= 1
    with pytest.raises(ValueError, match="state of pass 4"):
        reset.fit(folder, dict(CFG, edits=[{"k": 4, "source": 2, "passes": 5}]), n_controls=1)


def test_a_replay_of_the_whole_state_is_an_exact_repeat_of_the_earlier_pass(model, run, fitted):
    _, prompts = run
    prompt = next(p for p in prompts if p["id"] == fitted["report"]["held_out_prompts"][0])
    record = reset.replay_prompt(model, prompt, fitted, CFG)
    assert set(record["edits"]) == {reset.edit_name(e) for e in EDITS} and len(record["next_token_loss_by_pass_count"]) == 5
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(prompt["input_ids"])[None])
        states = loop.run(5)
        ids = torch.tensor(prompt["input_ids"])
        loss = lambda state: float(-torch.log_softmax(loop.readout(state)[0].double(), dim=-1)[1:-1].gather(-1, ids[2:, None]).mean())  # noqa: E731
    assert record["next_token_loss_by_pass_count"] == pytest.approx([loss(s) for s in states], rel=1e-6)
    for edit in EDITS:
        found = record["edits"][reset.edit_name(edit)]
        whole = found["subspaces"]["whole_state"]["candidate"]
        # pass k+1 reading the whole state of pass ``source`` is pass ``source + 1`` again; the run then goes on to ``passes``
        assert whole["state_likeness"] == pytest.approx(1.0, abs=1e-4) and whole["experts_shared_with_replayed_pass"] == 1.0
        reference = edit["passes"] - (edit["k"] - edit["source"])
        assert whole["kl_from_replay_reference"] == pytest.approx(0.0, abs=1e-8) and whole["next_token_loss"] == pytest.approx(loss(states[reference - 1]), rel=1e-5)
        assert whole["clean"]["next_token_loss"]["clean"] == pytest.approx(loss(states[edit["passes"] - 1]), rel=1e-5)
        assert found["replayed_pass"] == edit["source"] + 1
        for name in fitted["candidates"]:
            entry = found["subspaces"][name]
            assert len(entry["controls"]) == 3 and len(entry["candidate"]["probe_share_by_pass"]) == 3
            assert entry["candidate"]["kl_from_clean"] >= 0 and len(entry["candidate"]["coordinate"]["b3"]) == 1
    json.dumps(phase3.to_jsonable(record))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"))])
def test_the_whole_run_from_a_config(model, run, tmp_path, monkeypatch, device):
    import yaml

    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    folder, prompts = run
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps({"id": p["id"], "category": p["category"], "text": " ".join(map(str, p["input_ids"]))}) for p in prompts) + "\n", encoding="utf-8")
    source_config = tmp_path / "source.yaml"
    source_config.write_text(
        yaml.safe_dump({"model": {"repo": "tiny", "shipped_passes": 3}, "capture": CAPTURE["capture"], "prompts": {"file": str(tmp_path / "prompts.jsonl"), "per_category": 100, "seed": 0, "max_tokens": 64}}),
        encoding="utf-8",
    )
    (folder / "manifest.json").write_text(json.dumps({"run_id": "source", "config": str(source_config), "git_commit": "0" * 40}), encoding="utf-8")
    out = tmp_path / "out"
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump({"run_id": "tiny_reset", "source_run": str(folder), "output_dir": str(out), **CFG}), encoding="utf-8")
    placed = model if device == "cpu" else copy.deepcopy(model).to(device)
    monkeypatch.setattr(reset, "load_model", lambda cfg: (placed, Numbers(), "tiny"))
    reset.main(str(config), "fit")  # no model is needed for this step
    assert (out / "fit.npz").exists() and not (out / "manifest.json").exists()
    fit_time = (out / "fit.npz").stat().st_mtime_ns
    reset.main(str(config))
    assert (out / "fit.npz").stat().st_mtime_ns == fit_time  # the stored fit is used, not made again
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["tested"]) == 2 and manifest["host"]["device"].startswith(device) and "out of distribution" in manifest["extrapolation"]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["prompts"] == 2 and len(summary["next_token_loss_by_pass_count"]) == 5 and set(summary["edits"]) == {reset.edit_name(e) for e in EDITS}
    hold = summary["edits"][reset.edit_name(EDITS[1])]
    assert hold["replayed_pass"] == 3 and hold["subspaces"]["whole_state"]["read_as_the_repeated_pass"]["controls_min"] is None
    assert hold["subspaces"]["whole_state"]["kl_from_replay_reference"]["candidate"] == pytest.approx(0.0, abs=1e-6)
    assert hold["subspaces"]["whole_state"]["next_token_loss"]["candidate"] == pytest.approx(hold["unedited"]["next_token_loss_of_the_reference"], rel=1e-5)
    assert hold["subspaces"]["class_means"]["next_token_loss"]["controls_max"] >= hold["subspaces"]["class_means"]["next_token_loss"]["controls_min"]
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "EXTRAPOLATION" in text and "## Pass 4 reads the state of pass 3 with the candidate's content taken from the state of pass 2" in text and "nan" not in text.lower()


def test_a_hold_of_the_whole_state_repeats_one_pass_and_a_hold_of_nothing_is_the_unedited_run(model, run, fitted):
    from loopmem.hooks.inkling_capture import run_recorded
    from loopmem.interventions.counter_swap import held_run

    _, prompts = run
    ids = torch.tensor(prompts[0]["input_ids"])
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids[None])
        states, _ = run_recorded(loop, 6)
        log_probs = [torch.log_softmax(loop.readout(state)[0].double(), dim=-1) for state in states]
    loss = lambda log_p: float(-log_p[1:-1].gather(-1, ids[2:, None]).mean())  # noqa: E731
    # every pass reads the whole state of pass 2: it writes the state of pass 3 again, and nothing moves
    whole = held_run(loop, states, log_probs, torch.eye(2 * HIDDEN), source=2, start=3, passes=6, probe=fitted["probe"], coordinates=[5], input_ids=ids)
    assert whole["pass"] == [4, 5, 6] and whole["dimension"] == 2 * HIDDEN
    assert max(whole["kl_from_the_output_at_the_start"]) < 1e-8 and max(whole["relative_step"]) < 1e-4
    assert whole["next_token_loss"] == pytest.approx([loss(log_probs[2])] * 3, rel=1e-5) and len(whole["probe_share_by_pass"][0]) == 3
    assert whole["coordinate"][0]["b3"] == pytest.approx(whole["coordinate"][2]["b3"], abs=1e-4)
    # nothing held: the unedited run
    nothing = held_run(loop, states, log_probs, torch.zeros(0, 2 * HIDDEN), source=2, start=3, passes=6, input_ids=ids)
    assert max(nothing["kl_from_the_unedited_output"]) < 1e-8 and nothing["next_token_loss"] == pytest.approx([loss(x) for x in log_probs[3:]], rel=1e-5)
    assert "probe_share_by_pass" not in nothing and min(nothing["relative_step"]) > 1e-3
    # past the unedited run there is no unedited output to compare with
    short = held_run(loop, states[:4], log_probs[:4], torch.eye(2 * HIDDEN), source=2, start=3, passes=6)
    assert short["kl_from_the_unedited_output"][0] is not None and short["kl_from_the_unedited_output"][1:] == [None, None] and "next_token_loss" not in short


def test_holds_from_a_config_are_summarised_next_to_their_controls(model, run, fitted):
    _, prompts = run
    cfg = dict(CFG, edits=[], holds=[{"source": 2, "start": 3, "passes": 6, "controls": 2, "candidates": ["class_means"]}])
    held_out = [p for p in prompts if p["id"] in fitted["report"]["held_out_prompts"]][:2]
    records = [json.loads(json.dumps(phase3.to_jsonable(reset.replay_prompt(model, p, fitted, cfg)))) for p in held_out]
    name = reset.hold_name(cfg["holds"][0])
    assert records[0]["edits"] == {} and set(records[0]["holds"]) == {name} and len(records[0]["next_token_loss_by_pass_count"]) == 6
    assert records[0]["median_relative_step_by_pass"][0] is None and len(records[0]["median_relative_step_by_pass"]) == 6
    found = records[0]["holds"][name]["subspaces"]
    assert set(found) == {"class_means"} and len(found["class_means"]["controls"]) == 2 and found["class_means"]["candidate"]["pass"] == [4, 5, 6]
    summary = reset.summarise_holds(records)[name]
    assert summary["pass"] == [4, 5, 6] and len(summary["unedited"]["next_token_loss_by_pass_count"]) == 6 and summary["unedited"]["median_relative_step_by_pass"][0] is None
    s = summary["subspaces"]["class_means"]
    assert s["dim"] == 2 and s["controls"] == 2
    for measure in reset.HELD:
        assert len(s[measure]["candidate"]) == 3 and all(lo <= hi for lo, hi in zip(s[measure]["controls_min"], s[measure]["controls_max"]))
    assert s["next_token_loss"]["candidate"][0] == pytest.approx(np.mean([r["holds"][name]["subspaces"]["class_means"]["candidate"]["next_token_loss"][0] for r in records]))
    assert all(0 <= x <= 1 for x in s["read_as_the_held_pass"]["candidate"])
    text = reset.hold_tables({name: summary})
    assert "## From pass 3 on, every pass reads its state with the candidate's content taken from the state of pass 2 (to 6 passes)" in text
    assert "share of positions read as pass 3" in text and "nan" not in text.lower()
    assert reset.summarise_holds([{"edits": {}}]) == {} and reset.hold_tables({}) == ""
