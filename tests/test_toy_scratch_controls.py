"""The re-check of the toys' scratch-subspace test with controls of the right size, on small untrained models."""

import json

import numpy as np
import pytest
import torch

from loopmem.runs import toy_scratch_controls as controls
from loopmem.runs.toy_battery import section_scratch
from loopmem.toy.analysis import load
from loopmem.toy.models import build_model
from loopmem.toy.train import TrainSpec, save_checkpoint

CFG = {"scratch": {"seed": 550000, "n_prompts": 96, "pca_dim": 2, "n_controls": 3}}


def checkpoint(tmp_path, arch: str):
    spec = TrainSpec(
        id=f"ptr-{arch}-fixed-s0", task="ptr", arch=arch, variant="fixed", seed=0, task_args={"n_nodes": 5, "max_hops": 2, "n_queries": 2},
        model_args={"d_model": 16, "n_heads": 2}, n_fixed=3, n_max=4,
    )  # fmt: skip
    torch.manual_seed(0)
    path = tmp_path / f"{spec.id}.pt"
    save_checkpoint(path, build_model(spec.model_config()), spec, [])
    return path


@pytest.fixture(scope="module", params=["msg", "iter"])
def report(request, tmp_path_factory):
    loaded = load(checkpoint(tmp_path_factory.mktemp(request.param), request.param))
    return request.param, loaded, controls.model_report(loaded, CFG, much_less=0.05)


def test_the_phase_1_controls_give_the_numbers_of_the_battery(report):
    arch, loaded, found = report
    stored = json.loads(json.dumps(section_scratch(loaded, CFG)))
    assert set(found) == set(stored) and ("antisymmetric_b2_minus_b3" in found) == (arch == "msg")
    compared = controls.against_battery(found, stored, much_less=0.05)
    assert compared["verdicts_identical"] and compared["largest_relative_difference"] < 1e-6 and compared["numbers_compared"] == 3 * len(found)
    for label, entry in found.items():
        old = stored[label]["random_controls"]["each"]
        for a, b in zip(entry["controls"]["pooled"]["each"], old):
            assert a["effect_between_max"] == pytest.approx(b["effect_between_max"], rel=1e-6, abs=1e-12)
            assert a["effect_last"] == pytest.approx(b["effect_last"], rel=1e-6, abs=1e-12)


def test_every_candidate_is_set_against_the_three_kinds_of_control(report):
    _, loaded, found = report
    setup_passes = 3
    for entry in found.values():
        assert set(entry["controls"]) == set(controls.KINDS) and 0 < entry["variance_share_within"] <= 1
        for kind in controls.KINDS:
            c = entry["controls"][kind]
            assert len(c["each"]) == 3 and len(c["edit_size_ratio"]) == setup_passes and all(r > 0 for r in c["edit_size_ratio"])
            assert set(c["verdict"]) == {"1_low_variance_in_input", "2_variance_appears_in_loop", "3_read_by_next_pass", "4_output_reads_much_less", "qualifies"}
        # the resized controls are the pooled subspaces: the same variances, other effects
        pooled, resized = entry["controls"]["pooled"], entry["controls"]["resized"]
        assert [x["input_variance"] for x in pooled["each"]] == [x["input_variance"] for x in resized["each"]]
        assert pooled["edit_size_ratio"] == resized["edit_size_ratio"]


def test_summary_and_tables(report):
    arch, _, found = report
    reports = {"ptr-x": {"candidates": json.loads(json.dumps(found)), "against_battery": {"numbers_compared": 3, "largest_relative_difference": 1e-9, "verdicts_identical": True}}}
    summary = controls.summarise(reports)
    assert summary["candidates"] == len(found) and summary["A1"]["verdicts_identical"]
    assert summary["A3"]["pooled"]["models_with_the_subspace"] == (1 if arch == "msg" else 0)
    assert 0 <= summary["A5"]["resized"]["3"] <= len(found) and summary["A5"]["within"]["of"] == len(found)
    assert summary["A2"]["edit_size_ratio_pooled"]["min"] <= summary["A2"]["edit_size_ratio_pooled"]["median"] <= summary["A2"]["edit_size_ratio_pooled"]["max"]
    text = controls.tables(reports, json.loads(json.dumps(summary)), 0.05)
    assert "| ptr-x | answer_at_last_pass |" in text and "## Against the predictions" in text and "nan" not in text.lower()
    assert np.isfinite(summary["A2"]["edit_size_ratio_within"]["median"])
