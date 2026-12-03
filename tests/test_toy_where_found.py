"""The "where found" test on small untrained message-passing toys: the bookkeeping and the parts known exactly."""

import json

import numpy as np
import pytest
import torch

from loopmem.runs import toy_where_found as found
from loopmem.toy.analysis import load
from loopmem.toy.models import build_model
from loopmem.toy.train import TrainSpec, save_checkpoint

SETTINGS = {"population_prompts": 96, "prompts": 2, "seed": 11, "leading": 3, "middle_ranks": (8, 16), "max_passes": 4, "max_k": 2}


def checkpoint(tmp_path, task: str, variant: str = "sampled"):
    args = {"cnt_mod": {"modulus": 5, "max_passes": 6}, "ptr": {"n_nodes": 5, "max_hops": 2, "n_queries": 2}}[task]
    spec = TrainSpec(
        id=f"{task}-msg-{variant}-s0", task=task, arch="msg", variant=variant, seed=0, task_args=args,
        model_args={"d_model": 16, "n_heads": 2}, n_fixed=4, n_min=1, n_max=6,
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
    return {task: found.model_report(load(checkpoint(folder, task, variant)), n_controls=3, settings=SETTINGS) for task, variant in (("cnt_mod", "sampled"), ("ptr", "fixed"))}


def test_direction_sets_take_the_leading_eigenvalues_and_some_from_the_middle():
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((12, 12))
    values, vectors = np.linalg.eig(matrix)
    sets = found.direction_sets(values, vectors, leading=4, middle_ranks=(8,))
    order = np.argsort(-np.abs(values))
    assert sets[0]["modulus"] == pytest.approx(abs(values[order[0]])) and {s["group"] for s in sets} == {"leading", "middle"}
    for s in sets:
        assert s["raw"].shape == (1 if s["real"] else 2, 12)
        np.testing.assert_allclose(np.linalg.norm(s["raw"], axis=1), 1.0)
        value = complex(*s["eigenvalue"])
        image = matrix @ s["raw"].T  # an invariant subspace: the image of the set lies in its own span
        residual = image - s["raw"].T @ np.linalg.lstsq(s["raw"].T, image, rcond=None)[0]
        assert np.abs(residual).max() < 1e-8 and abs(value) == pytest.approx(s["modulus"])
    assert len({tuple(np.round(np.abs(s["eigenvalue"]), 9)) for s in sets}) == len(sets)  # a pair is one set


def test_halves_split_a_subspace_into_what_the_output_can_and_cannot_read():
    basis = found.orthonormalise(torch.randn(2, 8, generator=torch.Generator().manual_seed(0)))
    anti, sym = found.halves(basis, -1), found.halves(basis, 1)
    assert torch.allclose(anti[:, :4], -anti[:, 4:], atol=1e-6) and torch.allclose(sym[:, :4], sym[:, 4:], atol=1e-6)
    assert torch.allclose(anti @ sym.T, torch.zeros(len(anti), len(sym)), atol=1e-6)
    only_sym = torch.cat([torch.eye(4)[:1], torch.eye(4)[:1]], dim=1) / 2**0.5
    assert len(found.halves(only_sym, -1)) == 0 and len(found.halves(only_sym, 1)) == 1
    assert found.overlap(only_sym, torch.cat([torch.eye(4), torch.eye(4)], dim=1) / 2**0.5) == pytest.approx(1.0)


def test_a_report_tests_every_set_at_its_own_state(reports):
    r = reports["cnt_mod"]
    assert r["passes"] == 4 and r["ks"] == [1, 2] and r["position"] == 1 and r["count_subspace_dim"] == 4
    assert len(r["points"]) == 2 * 2 and reports["ptr"]["count_subspace_dim"] is None and reports["ptr"]["position"] == 6
    for report in reports.values():
        for point in report["points"]:
            assert 3 <= len(point["sets"]) <= 5 and point["sets"][0]["group"] == "leading"
            for s in point["sets"]:
                k = s["k"]
                assert k == point["k"] and s["dim"] == (1 if s["real"] else 2) and 0 <= s["antisymmetric_share"] <= 1 + 1e-6
                plain, resized = s["raw"]["plain"], s["raw"]["resized"]
                assert set(resized) == {"edit_share", "effect_next", "effect_last", "persistence_next", "persistence_after"} if k + 2 <= report["passes"] else "persistence_after" not in resized
                assert resized["effect_next"]["controls"] == 3 and plain["effect_next"]["candidate"] == pytest.approx(resized["effect_next"]["candidate"], rel=1e-5, abs=1e-12)
                # with edits of matched size every control removes as much as the candidate
                assert resized["edit_share"]["controls_min"] == pytest.approx(resized["edit_share"]["candidate"], rel=1e-3)
                assert resized["edit_share"]["controls_max"] == pytest.approx(resized["edit_share"]["candidate"], rel=1e-3)
                # in raw coordinates the hole left in the next state is the eigenvalue's, when the edit is small enough to be linear
                if s["linear"]["relative_error"] < 0.02 and s["real"]:
                    assert resized["persistence_next"]["candidate"] == pytest.approx(s["modulus"], rel=0.1, abs=0.02)
                # the part the output layers cannot read does not move the output (float32: to rounding)
                if s["antisymmetric_part"]:
                    assert abs(s["antisymmetric_part"]["effect_last"]["candidate"]) < 1e-6
                if s["symmetric_part"] and s["antisymmetric_share"] < 0.99:
                    assert s["symmetric_part"]["effect_last"]["candidate"] >= -1e-6  # a KL in float32
    json.dumps(found.rounded(reports["ptr"], 8))


def test_summary_and_tables(reports):
    stored = {name: json.loads(json.dumps(found.rounded(r, 8))) for name, r in reports.items()}
    summary = found.summarise(stored)
    sets = sum(len(p["sets"]) for r in stored.values() for p in r["points"])
    assert summary["models"] == 2 and summary["sets"] == sets and summary["C1_C2"]["raw"]["sets"] == sets
    assert summary["C3"]["largest_effect_at_the_output"] < 1e-6 and summary["C5"]["operating_points"] == 4 and summary["C5"]["chance"] == pytest.approx(4 / 128)
    assert summary["C4"]["sets"] == sum(bool(s["antisymmetric_part"]) for p in stored["ptr"]["points"] for s in p["sets"])
    assert set(summary["by_model"]) == {"cnt_mod-msg-sampled-s0", "ptr-msg-fixed-s0"} and summary["linear"]["sets"] == sets
    text = found.tables(summary)
    assert "## By model" in text and "C3: largest output effect" in text and "nan" not in text.lower()
    assert found.rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0) and found.rank_correlation([1, 2], [2, 1]) is None
