"""The re-implemented published detector (Blayney et al.) on series whose label can be worked out by hand."""

import json

import numpy as np
import pytest

from loopmem.metrics.published_detector import classify_cosine_series, window_before

N = 32
T = np.arange(N)


def classify(columns: list, closeness: float = 0.05) -> dict:
    return classify_cosine_series(np.stack(columns, axis=1), closeness)


def test_each_rule_on_a_series_made_for_it():
    wave = 0.90 + 0.04 * np.cos(
        2 * np.pi * T / 4
    )  # never within 0.05 of 1; eight cycles of amplitude 0.04
    out = classify(
        [
            np.full(N, 0.9999),  # there all along
            np.where(T < 3, 0.5, 0.99),  # 29 of 32 close: exactly round(0.9 * 32)
            wave,
            0.90
            + 0.01
            * np.cos(
                2 * np.pi * T / 4
            ),  # the same wave under the amplitude threshold of 0.025
            np.linspace(0.80, 0.94, N),  # rises by 0.14 over the window, more than 0.05
            np.linspace(0.94, 0.80, N),  # falls: not a slider
            np.linspace(0.90, 0.93, N),  # rises by 0.03, less than 0.05
            0.90
            + 0.04
            * np.cos(2 * np.pi * T / N),  # one cycle in the window: two are required
        ]
    )
    assert out["label"].tolist() == [
        "fixed_point",
        "fixed_point",
        "orbit",
        "unknown",
        "slider",
        "unknown",
        "unknown",
        "unknown",
    ]
    assert out["n_close"].tolist()[:3] == [32, 29, 0]
    # a Hann-windowed wave of amplitude a that fits the window is estimated at a * (n - 1) / n
    assert out["amplitude"][2] == pytest.approx(0.04 * (N - 1) / N, rel=0.02) and out[
        "frequency"
    ][2] == pytest.approx(0.25)
    assert out["gradient"][4] == pytest.approx(0.14 / (N - 1), rel=1e-3)


def test_one_close_recurrence_fewer_is_no_longer_a_fixed_point():
    out = classify([np.where(T < 3, 0.5, 0.99), np.where(T < 4, 0.5, 0.99)])
    assert (
        out["n_close"].tolist() == [29, 28]
        and out["label"][0] == "fixed_point"
        and out["label"][1] != "fixed_point"
    )


def test_a_two_state_cycle_ten_percent_apart_is_a_fixed_point_by_this_rule():
    # two unit vectors a tenth of their length apart: the cosine between them is 1 - 0.1**2 / 2
    cycle = np.where(T % 2 == 0, 1.0 - 0.005, 1.0)
    assert classify([cycle], 0.05)["label"].tolist() == ["fixed_point"]
    assert classify([cycle], 0.01)["label"].tolist() == ["fixed_point"]
    tight = classify(
        [cycle], 0.002
    )  # a threshold fine enough to see it: half the recurrences are close
    assert (
        tight["label"].tolist() == ["orbit"]
        and tight["n_close"][0] == 16
        and tight["frequency"][0] == pytest.approx(0.5)
    )


def test_every_token_is_judged_on_its_own():
    rng = np.random.default_rng(0)
    series = np.clip(
        0.93
        + 0.03 * rng.standard_normal((N, 40))
        + 0.03 * np.cos(2 * np.pi * T / 5)[:, None] * rng.random(40),
        -1,
        1,
    )
    together = classify_cosine_series(series, 0.05)
    for column in range(series.shape[1]):
        alone = classify_cosine_series(series[:, [column]], 0.05)
        assert alone["label"][0] == together["label"][column]
        assert alone["amplitude"][0] == pytest.approx(
            together["amplitude"][column], rel=1e-5
        )
    assert len(set(together["label"])) >= 2  # the mix is not all one label


def test_the_window_is_the_last_recurrences_before_the_final_one():
    kept = np.linspace(1.0, 0.0, 128)[:, None] * np.ones(
        (1, 3)
    )  # one minus cosine after 0..127 recurrences
    window = window_before(kept, 32)
    assert window.shape == (32, 3) and window.dtype == np.float32
    assert window[0, 0] == pytest.approx(1.0 - kept[96, 0]) and window[
        -1, 0
    ] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        window_before(kept, 129)


def test_the_run_tables_set_the_published_verdict_against_ours(tmp_path):
    from loopmem.runs import huginn_published_detector as run

    (tmp_path / "prompts").mkdir()
    (tmp_path / "series").mkdir()
    settled = np.full(128, 1e-6)
    far_wave = 1.0 - (0.90 + 0.04 * np.cos(2 * np.pi * np.arange(128) / 4))
    # prompt a: begin-of-text, a settled position, an orbit the published rule sees; ours calls the last one cyclic
    np.savez(
        tmp_path / "series" / "a.npz",
        one_minus_cosine_to_128=np.stack([settled, settled, far_wave], axis=1).astype(
            np.float32
        ),
    )
    (tmp_path / "prompts" / "a.json").write_text(
        json.dumps(
            {"category": "x", "labels": {"128": ["converged", "converged", "cyclic"]}}
        ),
        encoding="utf-8",
    )
    # prompt b: ours leaves position 1 unsettled, the published rule calls it a fixed point
    np.savez(
        tmp_path / "series" / "b.npz",
        one_minus_cosine_to_128=np.stack([settled, np.full(128, 0.004)], axis=1).astype(
            np.float32
        ),
    )
    (tmp_path / "prompts" / "b.json").write_text(
        json.dumps({"category": "y", "labels": {"128": ["converged", "cyclic"]}}),
        encoding="utf-8",
    )
    (tmp_path / "prompts" / "c.json").write_text(
        json.dumps({"category": "y", "labels": {}}), encoding="utf-8"
    )  # no series kept

    result = run.analyse(tmp_path)
    assert result["n_prompts"] == 2 and result["prompts_without_series"] == ["c"]
    entry = result["settings"]["final128_closeness0.05"]
    assert entry["positions"] == 3 and entry["labels"] == {
        "fixed_point": 2,
        "orbit": 1,
        "slider": 0,
        "unknown": 0,
    }
    assert entry["prompts_with_other_than_fixed_point"] == 1
    assert entry["against_ours"]["ours_not_converged"] == {
        "fixed_point": 1,
        "orbit": 1,
        "slider": 0,
        "unknown": 0,
    }
    assert entry["against_ours"]["ours_converged"]["fixed_point"] == 1
    assert (
        entry["other_than_fixed_point"][0]["prompt"] == "a"
        and entry["other_than_fixed_point"][0]["position"] == 2
    )
    assert entry["by_category"]["x"] == {
        "positions": 2,
        "other_than_fixed_point": 1,
        "prompts": 1,
        "prompts_with": 1,
    }
    run.main(str(tmp_path))
    text = (tmp_path / "published_detector.md").read_text(encoding="utf-8")
    assert "| 128 | 0.05 | 3 | 2 | 1 | 0 | 0 | 1 (33.33%) | 1 of 2 (50.00%) |" in text
    assert "| 128 | 0.05 | 1 | 0 (0.00%) | 2 | 1 (50.00%) |" in text


def test_two_runs_on_the_same_prompts_are_set_against_each_other(tmp_path):
    from loopmem.runs import huginn_compare

    def record(labels, steps, top1, eigen):
        jacobian = {
            "step4": {
                "one_position": {
                    "n_returned": 1,
                    "real": [eigen[0]],
                    "imag": [eigen[1]],
                    "converged": True,
                }
            }
        }
        return {
            "n_tokens": 3,
            "labels": {"4": labels},
            "relative_step": steps,
            "coda_top1": top1,
            "jacobian": jacobian,
        }

    first = {
        "p": record(
            ["converged", "converged", "cyclic"],
            [[1, 0.5, 0.01], [1, 0.0005, 0.02]],
            [[1, 2, 3], [1, 2, 3]],
            (0.6, 0.8),
        ),
        "only_here": {},
    }
    second = {
        "p": record(
            ["converged", "converged", "converged"],
            [[1, 0.504, 0.0102], [1, 0.0007, 0.02]],
            [[1, 2, 3], [1, 2, 4]],
            (0.3, 0.4),
        )
    }
    result = huginn_compare.compare(first, second)
    assert (
        result["prompts"] == ["p"] and result["positions"] == 2
    )  # the first position is left out
    assert result["classes"]["4"] == {
        "compared": 2,
        "different": 1,
        "pairs": {"cyclic -> converged": 1},
    }
    assert (
        result["step"]["compared"] == 3 and result["step"]["beyond_tolerance"] == 1
    )  # 0.0005 is under the floor; 0.01 -> 0.0102 is 2%
    assert result["step"]["largest"] == pytest.approx(0.02) and result["below_floor"][
        "largest_absolute"
    ] == pytest.approx(0.0002)
    assert result["top1"] == {"compared": 4, "different": 1}
    assert result["eigenvalues"][0]["first"] == pytest.approx(1.0) and result[
        "eigenvalues"
    ][0]["second"] == pytest.approx(0.5)
    text = huginn_compare.tables(result, "a", "b")
    assert (
        "| 4 | 2 | 1 | cyclic -> converged: 1 |" in text
        and "1 beyond 1%" in text
        and "1 of 4 differ" in text
    )


def test_the_numbers_for_the_predictions_are_counted_from_the_records(tmp_path):
    from loopmem.runs import huginn_gpu_scores as scores

    def write(directory, name, category, labels, steps):
        (directory / "prompts").mkdir(parents=True, exist_ok=True)
        record = {
            "category": category,
            "n_tokens": len(labels),
            "labels": {"128": labels, "512": labels},
            "report_steps": [32, 512],
            "relative_step": steps,
        }
        (directory / "prompts" / f"{name}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )

    first, second = tmp_path / "f32", tmp_path / "bf16"
    write(
        first,
        "a",
        "x",
        ["converged", "converged", "cyclic"],
        [[1.0, 0.004, 0.02], [1.0, 1e-6, 0.03]],
    )
    write(first, "b", "y", ["converged", "converged"], [[1.0, 0.002], [1.0, None]])
    write(
        second,
        "a",
        "x",
        ["converged", "chaotic", "chaotic"],
        [[1.0, 0.01, 0.03], [1.0, 0.004, 0.03]],
    )
    result = scores.scores(first, second)
    g2 = result["g2"]["512"]
    counted = {
        k: g2["all"][k]
        for k in ("prompts", "prompts_with", "positions", "not_converged", "labels")
    }
    assert counted == {
        "prompts": 2,
        "prompts_with": 1,
        "positions": 3,
        "not_converged": 1,
        "labels": {"cyclic": 1},
    }
    # the interval for positions resamples prompts: two prompts, one with half its positions counted, the other none
    assert g2["all"]["positions_interval"] == pytest.approx((0.0, 0.5)) and g2["all"][
        "prompts_interval"
    ] == pytest.approx(scores.wilson(1, 2))
    assert scores.resampled([(10, 1)] * 50) == pytest.approx((0.1, 0.1)) and np.isnan(
        scores.resampled([])[0]
    )
    wide = scores.resampled(
        [(100, 100)] * 5 + [(100, 0)] * 95
    )  # every counted position sits in 5 prompts of 100
    narrow = scores.wilson(500, 10000)
    assert wide[1] - wide[0] > 5 * (narrow[1] - narrow[0])
    assert (
        g2["by_category"]["x"]["not_converged"] == 1
        and g2["by_length"]["0 to 16 tokens"]["positions"] == 3
    )
    assert result["g4"][32]["positions"] == 3 and result["g4"][32][
        "mean"
    ] == pytest.approx((0.004 + 0.02 + 0.002) / 3)
    assert (
        result["g4"][512]["positions"] == 2
    )  # a step that was not recorded is left out
    assert (
        result["g5"]["prompts_in_both"] == 1
        and result["g5"]["float32"][32]["mean"] == pytest.approx(0.012)
        and result["g5"]["other"][32]["mean"] == pytest.approx(0.02)
    )
    low, high = scores.wilson(1, 3)
    assert 0.05 < low < 1 / 3 < high < 0.8 and scores.wilson(0, 100)[
        0
    ] == pytest.approx(0.0, abs=1e-12)
    moving = result["still_moving"]
    assert (
        moving["positions"] == 2
        and moving["recurrence"] == 512
        and moving["prompts_with_one_above_noise"] == 1
    )
    assert (
        moving["above"]["1e-05"] == {"positions": 1, "labels": {"cyclic": 1}}
        and moving["above"]["0.01"]["positions"] == 1
    )
    assert result["two_starts"]["prompts"] == 0

    def record(labels, last, distance, same):
        steps = [[1.0] * len(labels), last]
        return {"category": "x", "n_tokens": len(labels), "labels": {"512": labels}, "report_steps": [32, 512], "relative_step": steps,
                "second_seed": {"relative_distance": [[0.5] * len(labels), distance], "same_final_top1": same}}  # fmt: skip

    both = {
        "alike": record(["converged"] * 3, [1.0, 1e-6, 1e-6], [1e-6, 2e-6, 3e-6], True),
        "orbit": record(
            ["converged", "cyclic", "cyclic"],
            [1.0, 0.05, 0.04],
            [1e-6, 0.06, 0.02],
            True,
        ),
        "two_ends": record(
            ["converged"] * 4, [1.0, 1e-6, 2e-6, 1e-6], [1e-6, 1e-6, 0.9, 0.3], False
        ),
        "one_start": {
            "category": "x",
            "n_tokens": 2,
            "labels": {"512": ["converged"] * 2},
            "report_steps": [32, 512],
            "relative_step": [[1.0, 1.0], [1.0, 0.004]],
        },
    }
    t = scores.two_starts(both)
    assert (
        t["prompts"],
        t["positions"],
        t["same_final_top1"],
        t["apart_anywhere"],
    ) == (3, 7, 2, 2)
    assert [e["id"] for e in t["apart_only_where_moving"]] == ["orbit"] and t[
        "apart_only_where_moving"
    ][0]["positions_apart"] == 2
    assert t["apart_where_settled"] == [
        {
            "id": "two_ends",
            "category": "x",
            "n_tokens": 4,
            "positions_apart": 2,
            "first": 2,
            "largest_distance": 0.9,
            "positions_apart_and_settled": 2,
            "first_settled": 2,
        }
    ]
    m = scores.still_moving(both)
    assert m["prompts_with_one_above_noise"] == 2 and m["above"]["1e-05"] == {
        "positions": 3,
        "labels": {"cyclic": 2, "converged": 1},
    }
    assert m["above"]["0.001"]["positions"] == 3 and m["above"]["0.01"] == {
        "positions": 2,
        "labels": {"cyclic": 2},
    }
    report = scores.tables(
        {
            "run": "r",
            "n_prompts": 4,
            "g2": {},
            "g4": {},
            "still_moving": m,
            "two_starts": t,
        }
    )
    assert (
        "2 of 4 prompts (50.00%) have a position whose step is above 1e-05" in report
        and "| 0.01 | 2 | 25.00% | cyclic: 2 |" in report
    )
    assert (
        "in 1 only at positions where the first run is still moving, in 1 at positions where it is settled"
        in report
    )
    assert (
        "| `two_ends` | x | 4 | 2 | 2 | 0.9 | 2 | 2 |" in report
        and "| `orbit` | x | 3 | 2 | 1 | 0.06 | 0 | – |" in report
    )
    scores.main(str(first), str(second))
    text = (first / "d59_scores.md").read_text(encoding="utf-8")
    assert (
        "| all | 2 | 1 (50.00%) | 9.45% to 90.55% | 3 | 1 (33.33%) | 0.00% to 50.00% |"
        in text
        and "## G5" in text
        and "G3" not in text
    )
