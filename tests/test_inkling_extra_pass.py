"""Where a pass beyond the trained count lies, on stored states written by hand so that the answer is known."""

import json

import numpy as np
import pytest
import torch

from loopmem.runs import inkling_extra_pass as extra

HIDDEN = 8


def write(folder, name: str, passes: int, positions: int, seed: int, centres: np.ndarray):
    """A prompt whose state of pass k is ``centres[k]`` plus noise; the first position is stored too and must be left out."""
    rng = np.random.default_rng(seed)
    states = centres[:passes, None, :] + 0.05 * rng.standard_normal((passes, positions, 2 * HIDDEN))
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    np.savez(folder / "raw" / f"{name}.npz", **{"sample/positions": np.arange(positions), "sample/states": states.astype(np.float32)})


@pytest.fixture
def folders(tmp_path):
    rng = np.random.default_rng(0)
    centres = rng.standard_normal((3, 2 * HIDDEN))
    four = np.concatenate([centres, centres[1:2] + 0.1 * rng.standard_normal((1, 2 * HIDDEN))])  # pass 4 goes back to pass 2
    long_run, trained_run = tmp_path / "four", tmp_path / "three"
    for i in range(4):
        write(long_run, f"p{i}", 4, 6, i, four)
        write(trained_run, f"p{i}", 3, 6, i, centres)  # the same prompts: not to be fitted on
    for i in range(4, 30):
        write(trained_run, f"p{i}", 3, 6, i, centres)
    np.savez(trained_run / "raw" / "message_means.npz", x=np.zeros(1))
    (long_run / "manifest.json").write_text(json.dumps({"run_id": "four", "model": {"shipped_passes": 3}, "extrapolation": "run at 4 passes"}), encoding="utf-8")
    return long_run, trained_run


def test_stored_views_leave_out_first_positions_and_named_prompts(folders):
    long_run, trained_run = folders
    views, owners = extra.stored_views(long_run, HIDDEN)
    assert views.shape == (4, 4 * 5, 2 * HIDDEN) and owners.count("p0") == 5
    assert torch.allclose(views[..., :HIDDEN].square().mean(-1), torch.ones(4, 20), atol=1e-3)  # each block normalised
    fit, fit_owners = extra.stored_views(trained_run, HIDDEN, skip=set(owners))
    assert fit.shape == (3, 26 * 5, 2 * HIDDEN) and not set(fit_owners) & set(owners) and "message_means" not in fit_owners


def test_a_later_pass_that_goes_back_is_found_to_go_back(folders, capsys):
    long_run, trained_run = folders
    extra.main(str(long_run), str(trained_run))
    result = json.loads((long_run / "extra_pass.json").read_text(encoding="utf-8"))
    assert result["trained_passes"] == 3 and result["passes"] == 4 and result["positions"] == 20 and result["prompts"] == 4 and result["fit_prompts"] == 26
    assert result["probe_accuracy_on_trained_passes"] == 1.0
    later = result["later_passes"]["4"]
    assert later["placed_by_the_probe"][1] > 0.9 and later["share_of_positions_nearest_pass"][1] > 0.9  # at pass 2
    assert later["reversion"] == pytest.approx(1.0, abs=0.2) and int(np.argmax(later["cosine_with_pass"])) == 1
    along = result["signature"]["along"]
    assert along[1] == pytest.approx(0.0, abs=1e-9) and along[2] == pytest.approx(1.0) and later["along_the_signature"] == along[3]
    text = (long_run / "extra_pass.md").read_text(encoding="utf-8")
    assert "EXTRAPOLATION" in text and "| 4 |" in text and "nan" not in text.lower()


def test_without_a_second_capture_the_fit_is_on_every_other_prompt(folders):
    long_run, _ = folders
    extra.main(str(long_run))
    result = json.loads((long_run / "extra_pass.json").read_text(encoding="utf-8"))
    assert result["prompts"] == 2 and result["fit_prompts"] == 2 and result["positions"] == 10
    assert result["later_passes"]["4"]["placed_by_the_probe"][1] > 0.9 and result["probe_accuracy_on_trained_passes"] == 1.0
    assert "run at 4 passes" in (long_run / "extra_pass.md").read_text(encoding="utf-8")
