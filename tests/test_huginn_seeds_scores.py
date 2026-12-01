"""The scoring of the run from several initial states, on records written by hand."""

import json

import numpy as np
import pytest

from loopmem.runs import huginn_seeds_scores as scores

FLOOR, TOKENS = 1e-5, 6


def record(
    pid: str, last_step: list[list[float]], split: dict | None = None, **extra
) -> dict:
    starts = len(last_step)
    position = split["position"] if split else None
    groups = [
        [0] * starts
        if position is None or p < position
        else [0, 1] + [0] * (starts - 2)
        for p in range(TOKENS)
    ]
    top1 = [[7] * TOKENS for _ in range(starts)]
    if split:
        top1[1][position] = 9
    return {
        "id": pid,
        "category": extra.get("category", "prose"),
        "n_tokens": TOKENS,
        "seeds": list(range(starts)),
        "floor": FLOOR,
        "same_tolerance": 1e-2,
        "last_step": last_step,
        "distance_to_first": [[0.0] * TOKENS]
        + [[2e-6] * TOKENS for _ in range(starts - 1)],
        "top1": top1,
        "groups": groups,
        "n_groups": [len(set(g)) for g in groups],
        "first_split": position,
        "split": split,
        "token_at_split": " x" if split else None,
    }


def settled(starts: int = 4) -> list[list[float]]:
    return [[1e-6] * TOKENS for _ in range(starts)]


def a_split(position: int = 3) -> dict:
    outcome = lambda side: {"ends_at": side, "settled": True}  # noqa: E731
    return {
        "position": position,
        "group_sizes": [1, 3],  # by group: group 0 is the first start alone
        "groups_compared": [1, 0],  # a is the larger group
        "start_index": {"a": 1, "b": 0},
        "distance_between": [0.0, 1e-6, 1e-6, 0.8, 0.4, 0.2],
        "eigenvalues": {
            "a": {"real": [0.3, 0.3], "imag": [0.4, -0.4], "converged": True},
            "b": {"real": [-0.9, 0.1], "imag": [0.0, 0.0], "converged": False},
        },
        "line": [
            {"share": 0.25, "ends_at": "a", "settled": True},
            {"share": 0.5, "ends_at": "a", "settled": True},
            {"share": 0.75, "ends_at": "b", "settled": True},
        ],
        "mixed_starts": {
            "a_with_b_at_position": outcome("a"),
            "a_with_b_from_position": outcome("a"),
            "b_with_a_at_position": outcome("b"),
            "b_with_a_from_position": outcome("b"),
        },
    }


def moving_at(position: int, starts: list[int], step: float) -> list[list[float]]:
    rows = settled()
    for s in starts:
        rows[s][position] = step
    return rows


@pytest.fixture
def run(tmp_path):
    seeds, full = tmp_path / "seeds", tmp_path / "full"
    (seeds / "prompts").mkdir(parents=True)
    (seeds / "states").mkdir()
    (full / "prompts").mkdir(parents=True)
    records = [
        record("one-1", settled()),
        record("one-2", settled()),
        record("two-1", settled(), a_split()),
        record("mixed-1", moving_at(2, [0, 2, 3], 5e-3), category="control_shuffle"),
        record("none-1", moving_at(4, [0, 1, 2, 3], 2e-2)),
        record("slow-1", moving_at(4, [1], 2e-4)),
        record(
            "first-position", moving_at(0, [0, 1, 2, 3], 0.5)
        ),  # the first position is left out
    ]
    for r in records:
        (seeds / "prompts" / f"{r['id']}.json").write_text(
            json.dumps(r), encoding="utf-8"
        )
    a = np.zeros((TOKENS, 8), dtype=np.float32)
    b = a.copy()
    a[3, 0], b[3, 1] = 1.0, 1.0
    np.savez(seeds / "states" / "two-1.npz", a=a, b=b)
    for pid, late in (("mixed-1", [5e-3, 2e-3, 1e-6]), ("none-1", [2e-2, 2e-2, 2e-2])):
        step = np.full((3, TOKENS), 1e-6)
        step[:, 2] = late
        labels = ["converged"] * TOKENS
        if pid == "none-1":
            labels[2] = "cyclic"
        (full / "prompts" / f"{pid}.json").write_text(
            json.dumps(
                {
                    "report_steps": [256, 384, 512],
                    "relative_step": step.tolist(),
                    "labels": {"256": ["converged"] * TOKENS, "512": labels},
                }
            ),
            encoding="utf-8",
        )
    return seeds, full


def test_each_prompt_is_in_the_one_row_its_starts_put_it_in(run):
    seeds, full = run
    s = scores.scores(seeds, full)
    assert s["rows"] == {
        "one": ["first-position", "one-1", "one-2"],
        "two": ["two-1"],
        "mixed": ["mixed-1"],
        "none": ["none-1"],
        "slow": ["slow-1"],
    }
    assert s["prompts_meeting_two_conditions"] == []
    assert s["counts"]["two"]["prompts"] == 1 and s["counts"]["two"]["of"] == 7
    lo, hi = s["counts"]["two"]["interval"]
    assert lo < 1 / 7 < hi
    assert s["positions"] == 7 * (TOKENS - 1)
    assert s["positions_by_kind"] == {
        "all_settled": 7 * (TOKENS - 1) - 3,
        "none_settled": 1,
        "mixed": 1,
        "slow": 1,
    }
    assert s["by_category"]["mixed"] == {"control_shuffle": 1, "prose": 0}
    assert s["one_end_state"]["same_top1_everywhere"] == 3


def test_a_prompt_with_two_end_states_is_described_from_its_record(run):
    seeds, full = run
    decode = lambda i: f"<{i}>"  # noqa: E731
    s = scores.scores(seeds, full, decode, {"two-1": [1, 2, 3, 4, 5, 6]})
    (row,) = s["two_end_states"]
    assert row["group_sizes"] == [3, 1]  # at a, at b: a is the larger group
    assert row["first_start_ends_at"] == "b" and row["starts_0_and_1_end_apart"]
    assert row["distance_at_split"] == 0.8 and row["distance_at_last"] == 0.2
    assert row["alike_before"] and row["positions_with_two"] == 3
    assert row["eigenvalues"]["a"] == {
        "leading_modulus": pytest.approx(0.5),
        "leading_is_complex": True,
        "converged": True,
    }
    assert row["eigenvalues"]["b"] == {
        "leading_modulus": pytest.approx(0.9),
        "leading_is_complex": False,
        "converged": False,
    }
    assert row["line"] == {
        "changes": 1,
        "between": [0.5, 0.75],
        "outcomes": ["a", "b"],
        "all_settled": True,
    }
    assert row["top1_differs"] == [
        {
            "position": 3,
            "a": 9,
            "b": 7,
            "a_token": "<9>",
            "b_token": "<7>",
            "after": "<4>",
            "text_continues": "<5>",
        }
    ]
    assert s["positions_with_two_end_states"] == 3
    assert s["differences"]["prompts"] == ["two-1"]
    assert s["differences"]["cosine"][0][0] == pytest.approx(1.0)
    assert s["differences"]["share_in_largest_100"]["two-1"] == pytest.approx(1.0)


def test_the_full_run_is_read_for_the_same_prompts(run):
    seeds, full = run
    s = scores.scores(seeds, full)
    (mixed,) = s["mixed"]
    assert mixed["starts_settled_everywhere"] == [1] and mixed["positions"] == 1
    assert mixed["full_run"]["largest_step"] == {256: 5e-3, 384: 2e-3, 512: 1e-6}
    assert mixed["full_run"]["unsettled_positions"] == 0
    assert s["against_full_run"]["none"] == {
        "prompts_in_full_run": 1,
        "step_above_1e-5_at_last": 1,
        "step_above_1e-3_at_last": 1,
        "labelled_unsettled": 1,
    }
    assert s["against_full_run"]["mixed"]["step_above_1e-5_at_last"] == 0
    assert s["against_full_run"]["one"]["prompts_in_full_run"] == 0


def test_a_line_that_changes_twice_or_never_is_reported_as_such():
    row = lambda share, side: {"share": share, "ends_at": side, "settled": True}  # noqa: E731
    twice = scores.boundary([row(0.2, "a"), row(0.4, "b"), row(0.6, "a")])
    assert twice["changes"] == 2 and twice["between"] == [0.2, 0.4]
    never = scores.boundary([row(0.2, "a"), row(0.4, "a")])
    assert (
        never["changes"] == 0
        and never["between"] is None
        and never["outcomes"] == ["a"]
    )


def test_the_tables_are_written_without_a_tokenizer_or_a_full_run(run, capsys):
    seeds, _ = run
    scores.main(str(seeds))
    text = (seeds / "d63_scores.md").read_text(encoding="utf-8")
    assert (
        "| At some position the starts settle to two or more different states | 1 of 7 | 14.3% |"
        in text
    )
    assert "| `two-1` | 3 |  | 9 | 7 |  |" in text  # ids, since nothing decodes them
    assert "0.500 (complex pair)" in text and "0.900 (real), not converged" in text
    assert "The same prompts in the full run" not in text
    assert (
        json.loads((seeds / "d63_scores.json").read_text(encoding="utf-8"))["prompts"]
        == 7
    )
