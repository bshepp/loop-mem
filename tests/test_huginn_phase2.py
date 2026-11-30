"""Phase 2 runner pieces on a tiny randomly initialised model with Huginn's architecture (the reviewed code)."""

import json

import numpy as np
import pytest
import torch

from loopmem.hooks import huginn
from loopmem.metrics.classify import Thresholds

pytestmark = pytest.mark.needs_huginn_code

import transformers  # noqa: E402

if int(transformers.__version__.split(".")[0]) != 4:
    pytest.skip("Huginn's model code targets transformers 4.x (the huginn environment)", allow_module_level=True)
if not (huginn.snapshot_dir() / "raven_modeling_minimal.py").exists():
    pytest.skip("Huginn code snapshot not in the local Hugging Face cache", allow_module_level=True)

from loopmem.runs import huginn_phase2 as phase2  # noqa: E402

CFG = {
    "trajectory": {
        "num_steps": 24, "seed": 0, "twin_rel_eps": 1e-4, "second_seed": 1, "second_seed_every": 1,
        "report_steps": [1, 2, 8, 24], "windows": [4, 16], "decode_steps": [1, 2, 8, 24],
    },
    "perturbation": {"inject_at_steps": [4], "rel_eps": [0.1], "positions": ["all", "last"], "horizons": [1, 4]},
    "swap": {"at_step": 8, "follow_steps": 3},
    "jacobian": {"at_steps": [4], "k": 4, "ncv": 20, "tol": 1e-6, "maxiter": 50, "full_sequence_max_tokens": 8},
}  # fmt: skip
T = Thresholds(tail=4, max_lag=8, converged_step=1e-3, drift_update_cosine=0.9, drift_step_ratio=0.5, chaos_rate=0.1)


@pytest.fixture(scope="module")
def tiny_model():
    config_cls, model_cls = huginn.load_code_classes(huginn.snapshot_dir())
    config = config_cls(
        n_embd=64, n_heads=4, n_layers=8, block_size=32, vocab_size=128, intermediate_size=96, mean_recurrence=4,
        n_layers_in_prelude=2, n_layers_in_recurrent_block=4, n_layers_in_coda=2,
    )  # fmt: skip
    torch.manual_seed(1234)
    model = model_cls(config).eval().requires_grad_(False)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("weight") and param.ndim == 1:
                param.uniform_(0.5, 1.5)
    return model


def prompt(ids: list[int], name: str = "p") -> dict:
    return {"id": name, "category": "test", "input_ids": ids}


def test_analyse_prompt_records_metrics_classes_and_decodes_per_position(tiny_model):
    record, loop, states = phase2.analyse_prompt(tiny_model, prompt([5, 9, 2, 7, 1, 3]), CFG, T, answer_id=11, second_seed=True)
    assert states.shape == (25, 6, 64)
    assert record["relative_step"].shape == (4, 6) and record["coda_kl"].shape == (4, 6)
    assert set(record["labels"]) == {4, 16} and len(record["labels"][16]) == 6
    assert set(record["rules_met"][16]) == {"converged", "cyclic", "chaotic", "drifting"} and len(record["rules_met"][16]["drifting"]) == 6
    assert len(record["answer_is_top1"]) == 4 and 0.0 <= record["answer_probability"][0] <= 1.0
    assert record["second_seed"]["relative_distance"].shape == (4, 6)
    # the decode at step 24 is the model's own output for 24 recurrences from the same initial state
    with torch.no_grad():
        reference = tiny_model(torch.tensor([[5, 9, 2, 7, 1, 3]]), num_steps=24, input_states=loop.start).logits[0]
    assert record["coda_top1"][-1].tolist() == reference.argmax(-1).tolist()
    json.dumps(phase2.to_jsonable(record))  # the record can be written as it is


def test_perturbation_table_covers_every_choice(tiny_model):
    _, loop, states = phase2.analyse_prompt(tiny_model, prompt([5, 9, 2, 7, 1, 3]), CFG, None, None, False)
    rows = phase2.perturbation_table(loop, states, CFG, seed=3)
    assert [(r["inject_at_step"], r["positions"]) for r in rows] == [(4, "all"), (4, "last")]
    for row in rows:
        assert set(row["by_horizon"]) == {1, 4}
        one = row["by_horizon"][1]
        assert one["ratio_to_initial"] > 0 and np.isclose(one["per_recurrence"], one["ratio_to_initial"])


def test_swap_tests_follow_both_swaps(tiny_model):
    _, a, a_states = phase2.analyse_prompt(tiny_model, prompt([5, 9, 2, 7, 1, 3], "a"), CFG, None, None, False)
    _, b, b_states = phase2.analyse_prompt(tiny_model, prompt([8, 4, 6, 1, 2, 9], "b"), CFG, None, None, False)
    out = phase2.swap_tests(tiny_model, a, b, a_states, b_states, CFG)
    assert len(out["state_swap"]) == 3 and len(out["injection_swap"]) == 3
    # one step after a state swap, the receiver holds what its own map makes of the donor's state
    with torch.no_grad():
        expected = huginn.core_step(tiny_model, b_states[8][None], a.injected)[0]
    distance = float(torch.linalg.vector_norm(expected - a_states[9]) / torch.linalg.vector_norm(a_states[9]))
    assert np.isclose(out["state_swap"][0]["relative_distance_to_own_state"], distance)


def test_jacobian_eigenvalues_for_one_position_and_the_full_sequence(tiny_model):
    _, _, states = phase2.analyse_prompt(tiny_model, prompt([5, 9, 2, 7, 1, 3]), CFG, None, None, False)
    out = phase2.jacobian_eigenvalues(tiny_model, torch.tensor([5, 9, 2, 7, 1, 3]), states, CFG, seed=0)
    entry = out["step4"]
    assert entry["one_position"]["dim"] == 64 and entry["full_sequence"]["dim"] == 6 * 64
    assert entry["one_position"]["n_returned"] >= 1


def test_pool_leaves_out_the_first_position_and_counts_classes(tiny_model):
    records = []
    for name, ids in (("a", [5, 9, 2, 7, 1, 3]), ("b", [8, 4, 6, 1, 2, 9])):
        record, _, _ = phase2.analyse_prompt(tiny_model, prompt(ids, name), CFG, T, answer_id=11, second_seed=name == "a")
        records.append(json.loads(json.dumps(phase2.to_jsonable(record))))
    pooled = phase2.pool(records)
    assert pooled["n_prompts"] == 2 and pooled["n_positions"] == 10
    assert sum(pooled["classes_by_window"]["16"]["all"].values()) == 10
    overlap = pooled["classes_by_window"]["16"]["labelled_converged_and_meets_drift_rule"]
    expected = sum(
        label == "converged" and drift
        for r in records
        for label, drift in zip(r["labels"]["16"][1:], r["rules_met"]["16"]["drifting"][1:])
    )
    assert overlap == expected <= pooled["classes_by_window"]["16"]["all"].get("converged", 0)
    assert pooled["first_answer_token"]["test"]["n"] == 2
    assert pooled["second_seed"]["n_prompts"] == 1
    assert len(pooled["relative_step"]["median"]) == 4
