"""The Phase 5 analysis on small untrained toys: the bookkeeping, and what holds by construction."""

import json

import pytest
import torch

from loopmem.metrics.classify import Thresholds
from loopmem.runs import toy_phase5 as p5
from loopmem.toy.analysis import load
from loopmem.toy.models import build_model
from loopmem.toy.train import TrainSpec, save_checkpoint

FROZEN = Thresholds(tail=3, max_lag=8, converged_step=0.01, drift_update_cosine=0.95, drift_step_ratio=0.9, chaos_rate=0.1)
SETTINGS = dict(p5.SETTINGS, prompts=64, depth=12, depth_prompts=16, windows=(8, 12), report_passes=(2, 4, 12), jacobian_prompts=2, gate_passes=6, pseudo_register=4)


def checkpoint(tmp_path, arm: str, **model_args):
    spec = TrainSpec(
        id=f"ptr-msg-{arm}-s0", task="ptr", arch="msg", variant="fixed", seed=0, task_args={"n_nodes": 5, "max_hops": 2, "n_queries": 2},
        model_args={"d_model": 16, "n_heads": 2, "core_attention": "last", **model_args}, n_fixed=3, n_min=1, n_max=4,
    )  # fmt: skip
    torch.manual_seed(0)
    model = build_model(spec.model_config())
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "readers" in name or "gates" in name:
                param.mul_(3.0)  # so that the message matters in an untrained model
    path = tmp_path / f"{spec.id}.pt"
    save_checkpoint(path, model, spec, [])
    return path


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    made = {"reg4-fixed": {"register": 4}, "carry-fixed": {"carry": True}, "fixed": {}}
    return {f"ptr-msg-{arm}-s0": p5.model_report(load(checkpoint(folder, arm, **args)), FROZEN, much_less=0.05, n_controls=3, s=SETTINGS) for arm, args in made.items()}


def test_a_protected_register_is_out_of_reach_of_the_input_and_the_output(reports):
    t = reports["ptr-msg-reg4-fixed-s0"]["register_test"]
    assert t["protected"] and t["coordinates_per_block"] == 4 and t["equal_share"] == pytest.approx(8 / 32) and t["passes"] == 3
    assert t["input_variance"] == 0 and t["effect_last"] == 0  # by construction: not written by the prelude, not read by the coda
    assert len(t["variance_share_by_pass"]) == 3 and all(0 < v < 1 for v in t["variance_share_by_pass"])  # the loop writes it
    assert len(t["effect_between"]) == 2 and t["effect_between_max"] == max(t["effect_between"]) > 0  # and the next pass reads it
    for kind in ("within", "resized"):
        c = t["controls"][kind]
        assert c["effect_between_max"]["min"] <= c["effect_between_max"]["median"] <= c["effect_between_max"]["max"] and len(c["edit_size_ratio"]) == 3
        assert c["verdict"]["1_low_variance_in_input"] and c["verdict"]["2_variance_appears_in_loop"] and set(c["verdict"]) >= {"3_read_by_next_pass", "qualifies"}
    assert set(t["accuracy"]) == {"clean", "register_cleared_in_the_state_of_pass_1", "register_cleared_in_the_state_of_pass_2"}
    assert set(t["jacobian"]) == {1, 2}
    for point in t["jacobian"].values():
        assert point["operating_points"] == 4 and point["register_block_leading_modulus"] <= point["whole_jacobian_leading_modulus"] * 3 + 1e-9
        assert 0 <= point["share_of_the_leading_eigenvectors_inside_the_register"] <= 1 and 0 <= point["register_block_share_of_eigenvalues_within_0.2_of_1"] <= 1
        assert point["control_blocks_leading_modulus"]["min"] <= point["control_blocks_leading_modulus"]["max"]
    # the unprotected comparison: the same test on the last coordinates of a model without a register
    plain = reports["ptr-msg-fixed-s0"]["register_test"]
    assert not plain["protected"] and plain["coordinates_per_block"] == 4 and plain["input_variance"] > 0 and plain["effect_last"] > 0


def test_depth_clock_and_carry_gate(reports):
    for model_id, r in reports.items():
        d = r["depth"]
        assert d["trajectories"] == 32 and d["passes"] == [2, 4, 12] and set(d["classes"]) == {8, 12}
        assert all(sum(shares.values()) == pytest.approx(1.0) for shares in d["classes"].values())
        assert d["median_twin_distance"][0] > 0 and 0 <= d["share_of_twins_nearer_than_at_the_start"] <= 1
        assert r["clock"]["passes"] == [5, 6, 7, 8] and r["clock"]["chance"] == 0.25 and 0 <= r["clock"]["held_out_accuracy"] <= r["clock"]["held_out_accuracy_odd_from_even"] <= 1
        assert ("carry_gate" in r) == (model_id == "ptr-msg-carry-fixed-s0")
    gate = reports["ptr-msg-carry-fixed-s0"]["carry_gate"]["by_pass"]
    assert set(gate) == {2, 3, 4, 5, 6}
    for row in gate.values():  # at the start the gate is sigmoid(-2) everywhere
        assert row["mean"] == pytest.approx(0.1192, abs=1e-3) and row["share_above_0.9"] == 0 and row["share_below_0.1"] == 0


def test_summary_and_tables(reports):
    stored = {k: json.loads(json.dumps(p5.rounded(v, 8))) for k, v in reports.items()}
    accuracy = {k: {"1": 0.2, "4": 1.0, "64": 0.5} for k in stored}
    summary = json.loads(json.dumps(p5.summarise(stored, accuracy)))
    assert summary["models"] == 3 and set(summary["arms"]) == {"reg4-fixed", "carry-fixed", "fixed"} and p5.arm_of("ptr-msg-ftS-loop-s1") == "ftS-loop"
    entry = summary["arms"]["reg4-fixed"][0]
    assert entry["register"]["protected"] and entry["register"]["effect_last"] == 0 and entry["accuracy_by_passes"]["64"] == 0.5
    assert "carry_gate_mean" in summary["arms"]["carry-fixed"][0] and "carry_gate_mean" not in entry
    text = p5.tables(summary)
    assert "## Accuracy by number of passes" in text and "## The register" in text and "## The carry gate" in text and "nan" not in text.lower()
    assert "| ptr-msg-reg4-fixed-s0 | yes | 4 |" in text and "| ptr-msg-fixed-s0 | no | 4 |" in text
