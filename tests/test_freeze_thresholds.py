"""Freezing thresholds.yaml from a fit report: mechanical, once only, and readable by the loader afterwards."""

import json
from pathlib import Path

import pytest
import yaml

from loopmem.metrics.classify import Thresholds, load_thresholds
from loopmem.runs.freeze_thresholds import freeze

FIT = {
    "thresholds": {
        "tail": 4, "max_lag": 8, "converged_step": 0.001, "drift_update_cosine": 0.9, "drift_step_ratio": 0.8, "chaos_rate": 0.03,
    },
    "fit_score": 0.97,
    "held_out_score": 0.95,
    "git_commit": "abc1234",
}  # fmt: skip


UNSET = """# Classification thresholds for trajectory classes and probe decisions.
#
# STATUS: NOT SET. The selection rule below was fixed before any toy-model data existed.
#
# Code must refuse to classify target-model trajectories while `status` is not `frozen`.
status: unset
frozen_at_commit: null

selection_rule:
  written: 2026-11-29
  trajectory_classes:
    grid:
      tail: [2, 4]
    fixed_in_advance:
      max_lag: 8
      twin_rel_eps: 1.0e-4
      chaos_saturation: 0.1

thresholds: {}
"""


@pytest.fixture()
def files(tmp_path):
    target = tmp_path / "thresholds.yaml"
    target.write_text(UNSET, encoding="utf-8")
    fit = tmp_path / "thresholds_fit.json"
    fit.write_text(json.dumps(FIT), encoding="utf-8")
    return target, fit


def test_freeze_writes_the_fitted_numbers_and_marks_the_file_frozen(files):
    target, fit = files
    freeze(target, fit, commit="def5678", date="2026-11-29", much_less=0.05)
    assert load_thresholds(target) == Thresholds(**FIT["thresholds"])
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert data["status"] == "frozen" and data["frozen_at_commit"] == "def5678" and str(data["frozen_on"]) == "2026-11-29"
    assert data["fit"]["held_out_score"] == 0.95 and data["fit"]["report_sha256"]
    assert data["other_frozen_values"]["scratch_much_less_ratio"] == 0.05
    assert data["other_frozen_values"]["probe_decodable_selectivity"] == 0.5
    assert "selection_rule" in data and "trajectory_classes" in data["selection_rule"]  # the rule stays in the file


def test_a_frozen_file_cannot_be_frozen_again(files):
    target, fit = files
    freeze(target, fit, commit="def5678", date="2026-11-29", much_less=0.05)
    with pytest.raises(RuntimeError, match="already frozen"):
        freeze(target, fit, commit="0000000", date="2026-12-01", much_less=0.1)
    assert load_thresholds(target) == Thresholds(**FIT["thresholds"])
