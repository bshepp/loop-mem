"""The scoring of a whole-sequence spectra run, on records written by hand."""

import json

import pytest

from loopmem.runs import inkling_whole_scores as scores


def eigen(real: float, imag: float, position: int, confirmed: bool = True) -> dict:
    return {"eigenvalue": [real, imag], "modulus": (real**2 + imag**2) ** 0.5, "position": position, "share_of_the_vector_there": 0.5,
            "residual_in_the_one_position_map": 0.001, "confirmed": confirmed}  # fmt: skip


def record(pid: str, s1: list[dict], s2: list[dict], errors: list[float]) -> dict:
    def point(found: list[dict], reads: str) -> dict:
        return {"reads": reads, "one_position": {}, "full_sequence": {"converged": True, "real": [e["eigenvalue"][0] for e in found],
                "imag": [e["eigenvalue"][1] for e in found], "by_eigenvalue": found}}  # fmt: skip

    checks = {"S1": {"1": [{"by_size": {"0.001": {"relative_error": e}, "0.1": {"relative_error": 9.0}}} for e in errors]}}
    return {"id": pid, "n_tokens": 7, "operating_points": {"S1": point(s1, "pass 2"), "S2": point(s2, "pass 3")}, "mode_checks": checks}


@pytest.fixture
def runs(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    for folder in (new, old):
        (folder / "prompts").mkdir(parents=True)
    a = record("a", [eigen(1.0, 0.0, 1), eigen(0.5, 0.2, 3)], [eigen(1.6, 0.0, 1), eigen(1.0, 0.3, 2)], [0.01, 0.2])
    b = record("b", [eigen(0.97, 0.0, 4), eigen(0.9, 0.0, 0, confirmed=False)], [eigen(0.8, 0.0, 5), eigen(1.2, 0.0, 0)], [0.02])
    for r in (a, b):
        (new / "prompts" / f"{r['id']}.json").write_text(json.dumps(r), encoding="utf-8")
    earlier = record("a", [eigen(1.0, 0.0, 1), eigen(0.5, 0.21, 3)], [eigen(1.6, 0.0, 1), eigen(1.0, 0.3, 2)], [])
    for point in earlier["operating_points"].values():
        del point["full_sequence"]["by_eigenvalue"]  # the earlier run kept no eigenvectors
    (old / "prompts" / "a.json").write_text(json.dumps(earlier), encoding="utf-8")
    return new, old


def test_the_numbers_for_each_prediction(runs):
    new, old = runs
    s = scores.scores(new, old)
    assert [p["new"] for p in s["prompts"]] == [False, True]
    assert s["W1"]["compared"] == 2 and s["W1"]["largest_difference"] == pytest.approx(abs((0.25 + 0.04) ** 0.5 - (0.25 + 0.0441) ** 0.5))
    assert s["W3"] == {"new_prompts": 1, "leading_modulus_above_1_at_S2": 1} and s["W4"] == {"new_prompts": 1, "leading_modulus_0.95_or_more_at_S1": 1}
    assert s["W5"] == {"prompts": 2, "leading_at_S2_at_position_1_to_3": 1}  # prompt b's leading eigenvalue sits at position 0
    assert s["W6"] == {"eigenvalues_above_1_at_the_first_position": 1}
    assert s["W7"] == {"new_prompts": 1, "with_a_real_eigenvalue_near_plus_1_at_S1": 1} and s["W8"] == {"eigenvalues": 8, "confirmed": 7}
    assert s["W9"] == {"size": "0.001", "directions": 3, "within_5_percent": 2}
    assert s["positions_of_eigenvalues_above_1"] == [0, 1, 2]  # 1.6 at 1, 1.044 at 2, 1.2 at 0; the eigenvalue of exactly 1 is not above 1
    assert s["prompts"][0]["S2"]["leading_position"] == 1 and s["prompts"][0]["S1"]["real_near_plus_1"] == [1.0]


def test_the_tables_are_written(runs, capsys):
    new, old = runs
    scores.main(str(new), str(old))
    text = (new / "d76_scores.md").read_text(encoding="utf-8")
    assert "| a | 7 | no | S2, read by pass 3 | 1.600 1.044 | 1 2 | 1.600 | 1 | 2 |" in text and "W8: eigenvalues confirmed at a position | 7 of 8" in text
    assert json.loads((new / "d76_scores.json").read_text(encoding="utf-8"))["W8"]["confirmed"] == 7 and "nan" not in text.lower()
    scores.main(str(new))  # without an earlier run every prompt is new
    assert json.loads((new / "d76_scores.json").read_text(encoding="utf-8"))["W1"]["compared"] == 0
