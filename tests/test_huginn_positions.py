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


def test_turning_angle_of_a_rotation_is_its_angle():
    theta = 2.2
    n = torch.arange(41, dtype=torch.float64)
    plane = torch.stack([torch.cos(theta * n), torch.sin(theta * n)], dim=-1)  # a circle, one turn of theta per recurrence
    still = torch.cat([0.97**n[:, None], torch.zeros(41, 1, dtype=torch.float64)], dim=-1)  # shrinks along a line: no turning
    states = torch.stack([torch.nn.functional.pad(plane, (0, 2)), torch.nn.functional.pad(still, (0, 2))], dim=1)  # [recurrences, 2 positions, 4]
    angle = positions.turning_angle(states, 9, 40)
    assert np.isclose(angle[0], theta) and np.isclose(angle[1], 0.0, atol=1e-6)


def test_predictions_are_read_and_judged_on_modulus_and_angle():
    assert positions.prediction([0.9, 1.0]) == {"modulus": [0.9, 1.0], "angle": None}
    both = positions.prediction({"modulus": [0.95, 1.1], "angle": [1.9, 2.6]})
    pair = {"n_returned": 3, "real": [-0.6, -0.6, 0.5], "imag": [0.8, -0.8, 0.0]}  # modulus 1.0 at 2.21 rad, then 0.5
    modulus, angle = positions.leading(pair)
    assert np.isclose(modulus, 1.0) and np.isclose(angle, np.arctan2(0.8, -0.6))
    assert positions.verdict(both, pair) == "yes" and positions.verdict(positions.prediction([0.9, 1.1]), pair) == "yes"
    assert positions.verdict(positions.prediction({"modulus": [0.95, 1.1], "angle": [0.0, 1.0]}), pair) == "NO"  # right size, wrong angle
    assert positions.verdict(positions.prediction([0.0, 0.9]), pair) == "NO"
    assert np.isnan(positions.leading({"n_returned": 0, "real": [], "imag": []})[0])


def test_a_case_is_analysed_and_tabulated(tiny_model):
    cfg = {
        "trajectory": {"num_steps": 40, "seed": 0, "floor": 1e-5, "rate_span": 8, "settled_from": 16},
        "jacobian": {"at_steps": [8, 40], "predicted_at": 40, "k": 3, "ncv": 20, "tol": 1e-6, "maxiter": 50},
    }
    case = {"prompt": "p", "positions": {2: [0.0, 5.0], 5: {"modulus": [7.0, 8.0], "angle": [0.0, 3.2]}}, "mean_over": [33, 40]}
    record = positions.analyse_case(tiny_model, IDS, [f"t{i}" for i in IDS], case, cfg)
    assert record["relative_step"].shape == (40, 6) and len(record["decay_by_position"]) == 6
    assert set(record["positions"]) == {"2", "5"} and record["predicted_at"] == "step40"
    entry = record["positions"]["2"]
    assert entry["token"] == "t2" and set(entry["jacobian"]) == {"step8", "step40", "mean33-40"}
    assert entry["predicted"] == {"modulus": [0.0, 5.0], "angle": None} and 0.0 <= entry["turning_angle_late"] <= np.pi
    result = entry["jacobian"]["step40"]
    assert result["dim"] == 64 and result["n_returned"] == 3 and result["seconds"] >= 0
    # the eigenvalue found is the leading one of the dense one-position Jacobian at that state
    loop = huginn.bind(tiny_model, torch.tensor(IDS)[None], seed=0, forward_ad=True)
    with torch.no_grad():
        states = loop.run(40)
    for label, base in (("step40", states[-1]), ("mean33-40", states[33:41].mean(0))):
        block = jacobian_operator(loop.position_map(base, 2), base[0, 2].clone())
        dense = np.stack([block.matvec(e) for e in np.eye(64)], axis=1)
        assert np.isclose(positions.leading_modulus(entry["jacobian"][label]), np.abs(np.linalg.eigvals(dense)).max(), rtol=1e-4), label

    stored = json.loads(json.dumps(positions.to_jsonable(record)))
    text = positions.tables([stored])
    assert "| p | 2 | `'t2'` | 0.000 to 5.000 | – | recurrence 40 |" in text and "| yes | yes |" in text
    assert "| p | 5 | `'t3'` | 7.000 to 8.000 | 0.000 to 3.200 | recurrence 40 |" in text and "| yes | NO |" in text  # a miss is said plainly
    assert text.count("not predicted") == 4  # recurrence 8 and the mean point, at both positions
    assert "mean of recurrences 33-40" in text and "Rate by position" in text
    elsewhere = positions.tables([dict(stored, predicted_at="mean33-40")])
    assert "| mean of recurrences 33-40 |" in elsewhere and elsewhere.count("not predicted") == 4
    assert positions.tables([dict(stored, predicted_at=None)]).count("not predicted") == 0
    only = positions.analyse_case(tiny_model, IDS, [f"t{i}" for i in IDS], {"prompt": "p", "positions": {2: [0.0, 5.0]}, "at_steps": [40]}, cfg)
    assert set(only["positions"]["2"]["jacobian"]) == {"step40"}  # a case can name its own operating points


def test_following_a_state_recovers_the_rate_and_angle_of_a_known_map():
    import math

    from loopmem.runs import huginn_midpoint as midpoint

    centre = torch.tensor([[10.0, 0.0]] * 3)
    offset = torch.tensor([0.5, 0.0])

    class Spiral:
        """Every position turns about ``centre`` by ``theta`` and comes nearer by ``rate``, each recurrence."""

        def __init__(self, rate, theta):
            self.rate, self.c, self.s = rate, math.cos(theta), math.sin(theta)

        def step(self, state):
            d = state - centre
            return centre + self.rate * torch.stack([self.c * d[..., 0] - self.s * d[..., 1], self.s * d[..., 0] + self.c * d[..., 1]], -1)

    orbit = torch.stack([centre + offset, centre - offset])
    arrays, end = midpoint.follow(Spiral(0.9, 2.0), centre + offset, 200, 1, {"mean": centre, "orbit": orbit})
    assert arrays["relative_step"].shape == (200,) and np.isnan(arrays["cosine"][0]) and end.shape == centre.shape
    s = midpoint.summarise(arrays, floor=1e-5, window=[8, 40], span=16, orbit_tolerance=0.02)
    assert abs(s["early"]["rate"] - 0.9) < 0.01 and abs(s["early"]["angle"] - 2.0) < 5e-3
    assert s["ends_at"] == "a fixed point" and s["end_to_mean"] < 1e-6
    assert np.isclose(s["start_to_mean"], 0.05) and s["start_to_orbit"] < 1e-9
    arrays, _ = midpoint.follow(Spiral(1.0, math.pi), centre + offset, 50, 1, {"mean": centre, "orbit": orbit})  # a flip that stays
    s = midpoint.summarise(arrays, floor=1e-5, window=[8, 40], span=16, orbit_tolerance=0.02)
    assert s["ends_at"] == "the orbit" and abs(s["early"]["rate"] - 1.0) < 0.01 and abs(s["early"]["angle"] - math.pi) < 5e-3
    arrays, _ = midpoint.follow(Spiral(1.05, 2.0), centre + 0.01 * offset, 30, 1, {"mean": centre, "orbit": orbit})  # one that leaves
    s = midpoint.summarise(arrays, floor=1e-5, window=[8, 30], span=16, orbit_tolerance=0.02)
    assert abs(s["early"]["rate"] - 1.05) < 0.01 and s["ends_at"] == "neither yet"


def test_a_midpoint_case_is_followed_and_tabulated(tiny_model):
    from loopmem.runs import huginn_midpoint as midpoint

    cfg = {
        "trajectory": {"num_steps": 40, "seed": 0, "floor": 1e-5},
        "follow": {"recurrences": 12, "rate_window": [2, 10], "rate_span": 8, "orbit_tolerance": 0.02},
        "jacobian": {"k": 2, "ncv": 20, "tol": 1e-6, "maxiter": 50, "seed": 0},
    }
    case = {"prompt": "p", "position": 3, "mean_over": [30, 40], "shares": [0.0, 1.0]}
    record, raw = midpoint.analyse_case(tiny_model, IDS, case, cfg)
    assert set(record["runs"]) == {"0.0", "1.0"} and raw["share1.0/relative_step"].shape == (12,)
    assert record["runs"]["1.0"]["start_to_orbit"] < 1e-6  # share 1 starts on a state of the orbit, to float32 rounding
    with torch.no_grad():  # and its first step is the trajectory's next one
        states = huginn.bind(tiny_model, torch.tensor(IDS)[None], seed=0).run(41)[:, 0]
    expected = float(torch.linalg.vector_norm(states[41, 3] - states[40, 3]) / torch.linalg.vector_norm(states[41, 3]))
    assert np.isclose(record["runs"]["1.0"]["first_step"], expected, rtol=1e-4, atol=1e-9)
    stored = json.loads(json.dumps(positions.to_jsonable(record)))
    assert midpoint.tables([stored]).count("\n| p |") == 2


def test_the_response_to_a_small_displacement_is_the_jacobian_product(tiny_model):
    from loopmem.runs import huginn_midpoint as midpoint

    ids = torch.tensor(IDS)[None]
    plain, forward = huginn.bind(tiny_model, ids, seed=0), huginn.bind(tiny_model, ids, seed=0, forward_ad=True)
    with torch.no_grad():
        base = plain.run(6)[-1, 0]
    direction = torch.randn(base.shape[-1], generator=torch.Generator().manual_seed(3))
    out = midpoint.response_along(plain, forward, base, 3, direction, [0.001, 0.3])
    small, large = out["by_size"][0], out["by_size"][2]
    assert small["size"] == 0.001 and out["by_size"][1]["size"] == -0.001 and large["size"] == 0.3
    assert small["relative_error"] < 0.02 and small["cosine_with_linear"] > 0.999  # a small one is the linear response
    assert large["relative_error"] > 2 * small["relative_error"]  # a large one is not
    assert np.isclose(small["along"], out["linear"]["along"], atol=0.02 * out["linear"]["norm"])
    cfg = {"trajectory": {"num_steps": 40, "seed": 0}, "response": {"sizes": [0.01]}}
    record = midpoint.response_case(tiny_model, IDS, {"prompt": "p", "position": 3, "mean_over": [30, 40]}, cfg)
    assert midpoint.response_tables([json.loads(json.dumps(positions.to_jsonable(record)))]).count("\n| p |") == 3
