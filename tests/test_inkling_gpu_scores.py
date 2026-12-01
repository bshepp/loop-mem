"""The scoring of an Inkling capture, on files written by hand."""

import json

import numpy as np
import pytest

from loopmem.runs import inkling_gpu_scores as scores

LAYERS = 2


def write(directory, pid: str, category: str, positions: int, step=(0.5, 1.0), coordinate=(30.0, 30.0, -4.0), beta=0.8, tested: dict | None = None, record: dict | None = None):
    (directory / "raw").mkdir(parents=True, exist_ok=True)
    (directory / "prompts").mkdir(parents=True, exist_ok=True)
    arrays = {
        "channel/beta3": np.full((2, LAYERS, 4, positions), beta, dtype=np.float32),
        "coordinate/b3": np.stack([np.full((positions, 1), c, dtype=np.float32) for c in coordinate]),
        "metric/state_relative_step": np.stack([np.full(positions, s) for s in step]),
        "routing/shared_with_previous_pass": np.full((2, LAYERS, positions), 0.6, dtype=np.float32),
        "decode/next_token_nll": np.full((3, positions - 1), 2.0),
    }
    arrays["channel/beta3"][..., 0] = 0.0  # the first position is left out of every mean
    arrays["coordinate/b3"][:, 0] = -1000.0
    arrays["metric/state_relative_step"][:, 0] = 99.0
    for key, value in (tested or {}).items():
        arrays[f"{key}/kl"] = np.concatenate([[50.0], np.full(positions - 1, value)])
        arrays[f"{key}/top1_same"] = np.concatenate([[False], np.ones(positions - 1, dtype=bool)])
    np.savez(directory / "raw" / f"{pid}.npz", **arrays)
    body = {"id": pid, "category": category, "n_tokens": positions, "library_forward_max_abs_logit_difference": 0.0, **(record or {})}
    (directory / "prompts" / f"{pid}.json").write_text(json.dumps(body), encoding="utf-8")


def keys(mean_all=(0.1, 0.6), single=0.05, other=2.0, depth=(0.2, 0.1, 0.15), forced=0.08) -> dict:
    out = {}
    for k, value in zip((2, 3), mean_all):
        out[f"necessity/mean_all/read_by_pass{k}"] = value
        out[f"necessity/other_prompt/read_by_pass{k}"] = other
        out[f"necessity/no_message/read_by_pass{k}"] = value
        for reader in ("query", "key", "value", "mlp"):
            out[f"necessity/mean_{reader}/read_by_pass{k}"] = single * (2 if reader == "value" else 1)
    for k, value in zip((1, 2, 3), depth):
        out[f"depth/mean/read_by_pass{k}"] = value
    out["routing/forced/pass1_experts"] = forced
    out["routing/forced/own_experts_one_position_along"] = 2 * forced
    return out


def case(candidate: float | None, controls: list) -> dict:
    return {"candidate": {"positions": [2], "kl_mean": candidate}, "controls": [{"positions": [1], "kl_mean": c} for c in controls]}


@pytest.fixture
def run(tmp_path):
    positions = {
        "punctuation": {"read_by_pass2": case(0.5, [0.1, 0.2]), "read_by_pass3": case(0.15, [0.1, 0.2, 0.3])},
        "first": {"read_by_pass2": case(0.5, []), "read_by_pass3": case(None, [0.1])},  # no controls, no candidate: not cases
    }
    write(tmp_path, "a", "prose", 5, tested=keys(), record={"positions": positions})
    write(tmp_path, "b", "prose", 9, step=(0.4, 0.3), coordinate=(34.0, 26.0, 4.0), beta=0.6, tested=keys(mean_all=(0.3, 0.2)))
    write(tmp_path, "c", "prose_long", 21, record={"library_forward_max_abs_logit_difference": 2e-3})
    return tmp_path


def test_pooled_means_leave_the_first_position_out_and_weight_prompts_by_their_positions(run):
    s = scores.scores(run)
    assert s["prompts"] == 3 and s["positions"] == 4 + 8 + 20
    assert s["by_category"] == {"prose": {"prompts": 2, "positions": 12}, "prose_long": {"prompts": 1, "positions": 20}}
    assert s["C1"] == {"prompts_checked": 3, "largest": 2e-3, "prompts_above_1e-3": 1}
    weight = s["C2"]["weight_on_block3"]
    assert weight["all"]["read_by_pass2"]["query"]["mean"] == pytest.approx((4 * 0.8 + 8 * 0.6 + 20 * 0.8) / 32)
    assert weight["long categories"]["read_by_pass3"]["mlp"]["mean"] == pytest.approx(0.8)
    assert weight["categories of the pilot"]["read_by_pass2"]["key"]["prompts"] == 2
    after3 = s["C2"]["coordinate"]["all"]["after_pass3"]
    assert after3["mean"] == pytest.approx((4 * -4 + 8 * 4 + 20 * -4) / 32) and after3["share_positive"] == pytest.approx(8 / 32)
    assert after3["low"] <= after3["mean"] <= after3["high"]
    assert s["C5"]["shared_with_previous_pass"]["all"]["pass2_and_3"]["mean"] == pytest.approx(0.6)
    assert s["next_token_loss"]["all"]["3_passes"]["mean"] == pytest.approx(2.0)


def test_steps_are_medians_over_positions_and_given_by_category(run):
    c3 = scores.scores(run)["C3"]
    assert c3["overall"]["all"]["pass1_to_2"]["median"] == pytest.approx(0.5)  # 24 positions at 0.5, 8 at 0.4
    assert c3["overall"]["categories of the pilot"]["pass2_to_3"]["median"] == pytest.approx(0.3)  # 8 at 0.3, 4 at 1.0
    assert c3["by_category"]["prose_long"] == {"pass1_to_2": 0.5, "pass2_to_3": 1.0}
    assert c3["by_category"]["prose"]["pass2_to_3"] == pytest.approx(0.3)


def test_necessity_depth_and_forced_routing_come_from_the_tested_prompts_only(run):
    s = scores.scores(run)
    c4 = s["C4"]
    assert c4["prompts_tested"] == 2 and c4["positions_tested"] == 12
    last = c4["necessity"]["all"]["mean_all"]["read_by_pass3"]
    assert last["mean"] == pytest.approx((4 * 0.6 + 8 * 0.2) / 12) and last["top1_same"] == pytest.approx(1.0) and last["prompts"] == 2
    assert c4["necessity"]["all"]["other_prompt"]["read_by_pass2"]["mean"] == pytest.approx(2.0)
    assert "long categories" in c4["necessity"] and c4["necessity"]["long categories"]["mean_all"]["read_by_pass3"]["mean"] is None
    assert c4["depth"]["all"]["read_by_pass3"]["mean"] == pytest.approx(0.15)
    at_last = c4["at_the_last_pass"]
    assert at_last["message_over_depth"] == pytest.approx(((4 * 0.6 + 8 * 0.2) / 12) / 0.15)
    assert at_last["largest_single_reader"] == "value" and at_last["largest_single_reader_over_all_four"] == pytest.approx(0.1 / ((4 * 0.6 + 8 * 0.2) / 12))
    assert c4["necessity_mean_all_by_category"]["prose_long"]["read_by_pass3"]["mean"] is None
    assert s["C5"]["forced"]["all"]["pass1_experts"]["mean"] == pytest.approx(0.08)


def test_position_cases_count_a_candidate_against_its_controls(run):
    c6 = scores.scores(run)["C6"]
    assert set(c6) == {"punctuation"}  # the class without controls or without a candidate has no case
    assert c6["punctuation"]["read_by_pass2"] == {"cases": 1, "above_every_control": 1, "above_the_median_control": 1, "candidate_mean_kl": 0.5, "control_mean_kl": pytest.approx(0.15)}
    third = c6["punctuation"]["read_by_pass3"]
    assert third["above_every_control"] == 0 and third["above_the_median_control"] == 0 and third["control_mean_kl"] == pytest.approx(0.2)


def test_the_tables_are_written(run, capsys):
    scores.main(str(run))
    text = (run / "d66_scores.md").read_text(encoding="utf-8")
    for heading in ("## C1.", "## C2.", "## C3.", "## C4.", "## C5.", "## C6.", "## Next-token loss"):
        assert heading in text
    assert "| prose_long | 0.500 | 1.000 | yes |" in text and "| prose | 0.400 | 0.300 | no |" in text
    assert "| punctuation | 2 | 1 | 1 (100%) | 1 (100%) | 0.5000 | 0.1500 |" in text
    assert "1 pass |" in text and "nan" not in text.lower()
    assert json.loads((run / "d66_scores.json").read_text(encoding="utf-8"))["positions"] == 32


def test_reader_weights_are_also_given_by_core_layer_and_the_output_can_be_named(run):
    s = scores.scores(run)
    by_layer = s["C2"]["weight_on_block3_by_layer"]
    assert set(by_layer) == {"read_by_pass2", "read_by_pass3"} and np.asarray(by_layer["read_by_pass3"]).shape == (LAYERS, 4)
    assert by_layer["read_by_pass2"][0][0] == pytest.approx((4 * 0.8 + 8 * 0.6 + 20 * 0.8) / 32)
    scores.main(str(run), "other_name")
    text = (run / "other_name.md").read_text(encoding="utf-8")
    assert "By core layer, all prompts" in text and "| 1 | 0.75, 0.75, 0.75, 0.75 | 0.75, 0.75, 0.75, 0.75 |" in text
    assert not (run / "d66_scores.md").exists()
