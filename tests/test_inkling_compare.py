"""The comparison of two Inkling runs, on raw files written by hand."""

import json

import numpy as np
import pytest

from loopmem.runs import inkling_compare as compare


def write(directory, pid: str, arrays: dict, record: dict | None = None) -> None:
    (directory / "raw").mkdir(parents=True, exist_ok=True)
    (directory / "prompts").mkdir(parents=True, exist_ok=True)
    np.savez(directory / "raw" / f"{pid}.npz", **arrays)
    (directory / "prompts" / f"{pid}.json").write_text(json.dumps(record or {}), encoding="utf-8")


def arrays(step=0.5, top1=3, experts=((1, 2), (3, 4)), kl=0.02) -> dict:
    return {
        "decode/top1": np.full((3, 4), top1, dtype=np.int64),
        "metric/state_relative_step": np.full((2, 4), step),
        "metric/state_norm": np.full((3, 4), 10.0),
        "experts": np.array(experts, dtype=np.int16).reshape(1, 1, 2, 2),
        "necessity/mean_all/read_by_pass3/kl": np.array([kl, 1e-9, 0.0, kl]),
        "necessity/mean_all/read_by_pass3/top1_same": np.array([True, True, False, True]),
        "routing/forced/pass1_experts/kl": np.full(4, 0.1),
    }


@pytest.fixture
def runs(tmp_path):
    first, second = tmp_path / "cpu", tmp_path / "gpu"
    positions = lambda kl, drawn: {"punctuation": {"read_by_pass3": {"candidate": {"positions": [2], "kl_mean": kl}, "controls": [{"positions": drawn, "kl_mean": None}]}}}  # noqa: E731
    write(first, "a", arrays(), {"library_forward_max_abs_logit_difference": 0.0, "positions": positions(0.05, [1])})
    write(second, "a", arrays(), {"library_forward_max_abs_logit_difference": 2e-5, "positions": positions(0.0505, [1])})
    write(first, "b", arrays())
    changed = arrays(step=0.51, experts=((2, 1), (3, 5)), kl=0.0201)  # the first set in another order, the second changed
    changed["decode/top1"][0, 0] = 7
    changed["necessity/mean_all/read_by_pass3/kl"][1] = 3e-9  # below the floor: not compared relatively
    changed["extra"] = np.zeros(2)
    write(second, "b", changed)
    write(first, "only-in-first", arrays())
    np.savez(first / "raw" / "message_means.npz", x=np.zeros(1))
    np.savez(second / "raw" / "message_means.npz", x=np.ones(1))
    return first, second


def test_choices_are_counted_and_numbers_are_compared_above_the_floor(runs):
    c = compare.compare(*runs)
    assert c["prompts"] == ["a", "b"] and c["positions"] == 8  # the means file is not a prompt
    choices, numbers = c["choices"], c["numbers"]
    assert choices["decode/top1"] == {"arrays": 2, "entries": 24, "same": 23, "different": 1}
    assert choices["experts"]["entries"] == 4 and choices["experts"]["different"] == 1  # as sets: the reordered one is the same
    assert choices["necessity"] == {"arrays": 2, "entries": 8, "same": 8, "different": 0}  # the top-1 agreement
    kl = numbers["necessity"]  # and the KL, in the same part of the record: 0.02 against 0.0201 at two positions
    assert kl["entries"] == 8 and kl["compared_above_floor"] == 4 and kl["largest_absolute"] == pytest.approx(1e-4)
    assert kl["largest_relative"] == pytest.approx(0.005) and kl["beyond_tolerance"] == 0
    step = numbers["metric/state_relative_step"]
    assert step["compared_above_floor"] == 16 and step["beyond_tolerance"] == 8
    assert step["largest_relative"] == pytest.approx(0.02) and step["median_relative"] == pytest.approx(0.01)
    assert numbers["metric"]["largest_absolute"] == 0.0 and numbers["routing/forced"]["beyond_tolerance"] == 0
    assert c["arrays_in_one_run_only_or_of_another_shape"] == {"extra": 1}
    assert c["per_prompt"]["b"]["largest_relative_difference_of_the_step"] == pytest.approx(0.02)
    assert c["per_prompt"]["a"]["largest_relative_difference_of_the_step"] == 0.0


def test_the_records_give_the_hook_check_and_the_position_tests(runs):
    r = compare.compare(*runs)["records"]
    assert r["library_forward"] == {"first": {"prompts": 1, "largest": 0.0}, "second": {"prompts": 1, "largest": 2e-5}}
    p = r["positions"]
    assert p["entries"] == 2 and p["same_control_positions"] == 2
    assert p["largest_absolute_kl_difference"] == pytest.approx(5e-4) and p["largest_relative_kl_difference"] == pytest.approx(0.01)


def test_the_tables_are_written_next_to_the_second_run(runs, capsys):
    first, second = runs
    compare.main(str(first), str(second))
    text = (second / "compare_cpu.md").read_text(encoding="utf-8")
    assert "# `gpu` against `cpu`" in text and "2 prompts both runs have, 8 positions" in text
    assert "| `decode/top1` | 24 | 1 | 95.8333% |" in text
    assert "`extra` 1" in text and "largest difference between the driver's logits" in text
    assert json.loads((second / "compare_cpu.json").read_text(encoding="utf-8"))["positions"] == 8
