"""The frozen trajectory classes from stored states, on trajectories whose class is known by construction."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from loopmem.metrics.classify import Thresholds  # noqa: E402
from loopmem.runs import inkling_classes as classes  # noqa: E402

FROZEN = Thresholds(tail=3, max_lag=8, converged_step=0.01, drift_update_cosine=0.95, drift_step_ratio=0.9, chaos_rate=0.1)
PASSES, DIM = 12, 8


def capture(tmp_path):
    """Two prompts. Stored positions: one that settles (each step half the one before), one on an exact cycle of
    period 3, one that wanders, and a first position (left out)."""
    g = torch.Generator().manual_seed(0)
    fixed, direction = torch.randn(DIM, generator=g), torch.randn(DIM, generator=g)
    fixed, direction = fixed / fixed.norm(), direction / direction.norm()
    settles = torch.stack([fixed + 0.5 ** (k + 1) * direction for k in range(PASSES)])
    phases = torch.randn(3, DIM, generator=g)
    cycles = torch.stack([phases[k % 3] for k in range(PASSES)])
    wanders = torch.randn(PASSES, DIM, generator=g)
    (tmp_path / "raw").mkdir()
    (tmp_path / "prompts").mkdir()
    for name, category, positions, states in (
        ("a", "one", [0, 3], torch.stack([wanders, settles], dim=1)),  # the wanderer sits at the first position
        ("b", "two", [2, 5], torch.stack([cycles, wanders], dim=1)),
    ):
        np.savez_compressed(tmp_path / "raw" / f"{name}.npz", **{"sample/positions": np.array(positions), "sample/states": states.numpy()})
        (tmp_path / "prompts" / f"{name}.json").write_text(json.dumps({"id": name, "category": category}), encoding="utf-8")
    np.savez_compressed(tmp_path / "raw" / "message_means.npz", x=np.zeros(1))
    (tmp_path / "manifest.json").write_text(json.dumps({"run_id": "tiny", "extrapolation": "trained at 3 passes"}), encoding="utf-8")
    return tmp_path


def test_classes_of_trajectories_known_by_construction(tmp_path):
    result = classes.analyse(capture(tmp_path), FROZEN)
    assert result["passes"] == PASSES and result["positions"] == 3 and result["prompts"] == 2 and result["windows"] == [8, 12]
    for form in classes.FORMS:
        f = result["forms"][form]
        early, late = f["windows"][8], f["windows"][12]
        # at 8 passes the settling position still moves by more than the threshold; at 12 it has arrived
        assert early["share"]["converged"] == 0 and late["share"]["converged"] == pytest.approx(1 / 3)
        assert early["share"]["cyclic"] == pytest.approx(1 / 3) and late["share"]["cyclic"] == pytest.approx(1 / 3)
        assert late["share"]["unclassified"] == pytest.approx(1 / 3) and late["share"]["chaotic"] == 0  # no twin
        assert late["share_by_category"]["one"]["converged"] == 1.0 and late["share_by_category"]["two"]["cyclic"] == 0.5
        assert sum(late["share"].values()) == pytest.approx(1.0) and "share_by_category" not in early
        returns = f["median_return_by_pass"]
        assert returns[1][0] is None and returns[3][2] is None and returns[3][3] is not None and len(returns[6]) == PASSES
    # the cycle's return after three passes is exact: with three positions the median is another position's, so look at it alone
    exact = classes.return_by_pass(torch.from_numpy(np.load(tmp_path / "raw" / "b.npz")["sample/states"]), 3)
    assert np.isnan(exact[:3]).all() and exact[3:, 0].max() == 0 and exact[3:, 1].min() > 0.1


def test_the_whole_run_writes_labelled_tables(tmp_path, monkeypatch, capsys):
    folder = capture(tmp_path)
    thresholds = tmp_path / "thresholds.yaml"
    thresholds.write_text("status: draft\nthresholds: {tail: 3, max_lag: 8, converged_step: 0.01, drift_update_cosine: 0.95, drift_step_ratio: 0.9, chaos_rate: 0.1}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not frozen"):
        classes.main(str(folder), str(thresholds))
    thresholds.write_text(thresholds.read_text(encoding="utf-8").replace("draft", "frozen"), encoding="utf-8")
    classes.main(str(folder), str(thresholds))
    stored = json.loads((folder / "classes.json").read_text(encoding="utf-8"))
    assert stored["run"] == "tiny" and stored["thresholds"]["converged_step"] == 0.01 and set(stored["forms"]) == set(classes.FORMS)
    text = (folder / "classes.md").read_text(encoding="utf-8")
    assert "**EXTRAPOLATION:** trained at 3 passes" in text and "No twin run was made" in text and "nan" not in text.lower()
    assert "## The state as the next pass reads it" in text and "| 12 |" in text
