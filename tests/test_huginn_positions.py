"""The slow-mode follow-up of Phase 2: decay rates on known sequences, the causal structure it relies on, and the run
on a tiny randomly initialised model with Huginn's architecture (the reviewed code)."""

import json

import numpy as np
import pytest
import torch

from loopmem.hooks import huginn

pytestmark = pytest.mark.needs_huginn_code

import transformers  # noqa: E402

if int(transformers.__version__.split(".")[0]) != 4:
    pytest.skip("Huginn's model code targets transformers 4.x (the huginn environment)", allow_module_level=True)
if not (huginn.snapshot_dir() / "raven_modeling_minimal.py").exists():
    pytest.skip("Huginn code snapshot not in the local Hugging Face cache", allow_module_level=True)

from loopmem.jacobian.operator import jacobian_operator  # noqa: E402
from loopmem.runs import huginn_positions as positions  # noqa: E402

IDS = [5, 9, 2, 7, 1, 3]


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


def test_decay_rate_of_a_geometric_sequence_is_its_ratio():
    steps = 0.3 * 0.9 ** np.arange(1, 41)  # steps[n - 1] is the step into recurrence n
    assert np.isclose(positions.decay_rate(steps, 10, 40), 0.9)
    assert positions.decay_rate(steps, 39, 40) is None  # two points are not a rate


def test_decay_summary_stops_at_the_noise_floor():
    steps = np.maximum(0.5 * 0.8 ** np.arange(1, 201), 1e-6)  # reaches 1e-5 between recurrences 48 and 49
    out = positions.decay_summary(steps, floor=1e-5, span=16, settled_from=20)
    assert out["last_above_floor"] == 48
    assert out["recent"]["recurrences"] == [32, 48] and np.isclose(out["recent"]["rate"], 0.8)
    assert out["settled"]["recurrences"] == [20, 48] and np.isclose(out["settled"]["rate"], 0.8)
    short = positions.decay_summary(steps, floor=1e-5, span=16, settled_from=40)
    assert short["settled"] is None  # fewer than `span` recurrences between 40 and the floor
    never = positions.decay_summary(np.full(30, 0.1), floor=1e-5, span=16, settled_from=8)
    assert never["last_above_floor"] == 30 and np.isclose(never["recent"]["rate"], 1.0)


def test_the_whole_sequence_jacobian_is_block_lower_triangular(tiny_model):
    """The claim the follow-up rests on: the eigenvalues of the whole-sequence map are those of the one-position maps."""
    loop = huginn.bind(tiny_model, torch.tensor(IDS)[None], seed=0, forward_ad=True)
    with torch.no_grad():
        base = loop.run(6)[-1]
    t, h = base.shape[1], base.shape[2]
    op = jacobian_operator(loop.step, base.clone())
    dense = np.stack([op.matvec(e) for e in np.eye(t * h)], axis=1).reshape(t, h, t, h)  # [out position, :, in position, :]
    scale = np.abs(dense).max()
    for p in range(t):
        assert np.abs(dense[p, :, p + 1 :]).max(initial=0.0) < 1e-6 * scale  # no position depends on a later one
        block = jacobian_operator(loop.position_map(base, p), base[0, p].clone())
        own = np.stack([block.matvec(e) for e in np.eye(h)], axis=1)
        np.testing.assert_allclose(own, dense[p, :, p], atol=1e-5 * scale)
    whole = np.linalg.eigvals(dense.reshape(t * h, t * h))
    blocks = np.concatenate([np.linalg.eigvals(dense[p, :, p]) for p in range(t)])
    np.testing.assert_allclose(np.sort(np.abs(whole))[-8:], np.sort(np.abs(blocks))[-8:], rtol=1e-4)


def test_a_case_is_analysed_and_tabulated(tiny_model):
    cfg = {
        "trajectory": {"num_steps": 40, "seed": 0, "floor": 1e-5, "rate_span": 8, "settled_from": 16},
        "jacobian": {"at_steps": [8, 40], "k": 3, "ncv": 20, "tol": 1e-6, "maxiter": 50},
    }
    case = {"prompt": "p", "positions": {2: [0.0, 5.0], 5: [7.0, 8.0]}}
    record = positions.analyse_case(tiny_model, IDS, [f"t{i}" for i in IDS], case, cfg)
    assert record["relative_step"].shape == (40, 6) and len(record["decay_by_position"]) == 6
    assert set(record["positions"]) == {"2", "5"}
    entry = record["positions"]["2"]
    assert entry["token"] == "t2" and set(entry["jacobian"]) == {"step8", "step40"}
    result = entry["jacobian"]["step40"]
    assert result["dim"] == 64 and result["n_returned"] == 3 and result["seconds"] >= 0
    # the eigenvalue found is the leading one of the dense one-position Jacobian at that state
    loop = huginn.bind(tiny_model, torch.tensor(IDS)[None], seed=0, forward_ad=True)
    with torch.no_grad():
        base = loop.run(40)[-1]
    block = jacobian_operator(loop.position_map(base, 2), base[0, 2].clone())
    dense = np.stack([block.matvec(e) for e in np.eye(64)], axis=1)
    assert np.isclose(positions.leading_modulus(result), np.abs(np.linalg.eigvals(dense)).max(), rtol=1e-4)

    stored = json.loads(json.dumps(positions.to_jsonable(record)))
    text = positions.tables([stored])
    assert "| p | 2 | `'t2'` | 0.000 to 5.000 | 8 |" in text and "| yes |" in text
    assert "| p | 5 | `'t3'` | 7.000 to 8.000 | 40 |" in text and "| NO |" in text  # a missed prediction is said plainly
    assert "Rate by position" in text
    late = positions.tables([stored], predicted_at=40)
    assert "| p | 2 | `'t2'` | 0.000 to 5.000 | 8 |" in late and late.count("not predicted") == 2  # one per position, at recurrence 8
