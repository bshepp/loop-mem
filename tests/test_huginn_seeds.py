"""Several initial states per prompt: the comparison of end states on a map whose end states are known, and the
runner on a tiny randomly initialised model with Huginn's architecture (the reviewed code)."""

import json

import numpy as np
import pytest
import torch

from loopmem.hooks import huginn
from loopmem.loop import PassLoop

pytestmark = pytest.mark.needs_huginn_code

import transformers  # noqa: E402

if int(transformers.__version__.split(".")[0]) != 4:
    pytest.skip(
        "Huginn's model code targets transformers 4.x (the huginn environment)",
        allow_module_level=True,
    )
if not (huginn.snapshot_dir() / "raven_modeling_minimal.py").exists():
    pytest.skip(
        "Huginn code snapshot not in the local Hugging Face cache",
        allow_module_level=True,
    )

from loopmem.runs import huginn_seeds as seeds  # noqa: E402

SPLIT = 2
CFG = {
    "seeds": {
        "first": 0,
        "count": 6,
        "recurrences": 80,
        "batch": 4,
        "floor": 1e-5,
        "same_tolerance": 1e-2,
        "moving": 1e-3,
    },
    "jacobian": {"k": 2, "ncv": 8, "tol": 1e-8, "maxiter": 200, "seed": 0},
    "line": {"shares": [0.1, 0.3, 0.7, 0.9], "recurrences": 80},
}


class TwoEnds(PassLoop):
    """A causal map with two end states. Coordinate 0 at position ``SPLIT`` goes to +1 or -1 by its own sign
    (``tanh(3x)``); at later positions it follows the position before; everywhere else the state goes to 2."""

    first_pass = 0

    def __init__(self, start: torch.Tensor, forward_ad: bool = False):
        self.start = start

    def step(self, state: torch.Tensor) -> torch.Tensor:
        rest = 0.5 * state[..., 1:] + 1.0
        x = state[..., 0]
        before = 0.5 * x[:, :SPLIT] + 1.0
        at = torch.tanh(3.0 * x[:, SPLIT : SPLIT + 1])
        after = 0.5 * x[:, SPLIT + 1 :] + 0.5 * x[:, SPLIT:-1]
        return torch.cat(
            [torch.cat([before, at, after], dim=1)[..., None], rest], dim=-1
        )

    def readout(self, state: torch.Tensor) -> torch.Tensor:
        return torch.stack([state[..., 0], -state[..., 0]], dim=-1)


def starts(signs: list[float]) -> torch.Tensor:
    x = torch.randn(len(signs), 5, 8, generator=torch.Generator().manual_seed(0))
    x[:, SPLIT, 0] = torch.tensor(signs)
    return x


def test_end_states_are_grouped_and_a_state_still_moving_is_left_out():
    ends = torch.tensor(
        [[1.0, 0.0], [1.001, 0.0], [-1.0, 0.0], [0.3, 0.3], [-1.0, 0.004]]
    )
    settled = torch.tensor([True, True, True, False, True])
    assert seeds.group_states(ends, settled, 1e-2) == [0, 0, 1, -1, 1]
    assert seeds.group_states(ends, settled, 1e-4) == [0, 1, 2, -1, 3]


def test_following_keeps_the_end_state_and_the_last_step_whatever_the_batch():
    x = starts([0.4, -0.2, 0.7])
    ends, last = seeds.follow(TwoEnds, x, 80, batch=2)
    reference = TwoEnds(x).run(80)
    assert (
        torch.equal(ends, reference[-1])
        and ends.shape == (3, 5, 8)
        and last.shape == (3, 5)
    )
    assert (
        torch.allclose(last, seeds.relative_distance(reference[-1], reference[-2]))
        and float(last.max()) < 1e-5
    )
    with pytest.raises(TypeError):
        seeds.follow(TwoEnds, x.half(), 2, batch=2)


def test_a_split_is_found_at_its_first_position_and_examined_there():
    x = starts([0.4, -0.2, 0.7, 0.1, -0.9, 0.5])
    record, kept = seeds.analyse_starts(TwoEnds, x, CFG)
    assert record["first_split"] == SPLIT and record["n_groups"] == [1, 1, 2, 2, 2]
    assert (
        record["groups"][SPLIT] == [0, 1, 0, 0, 1, 0] and record["groups"][0] == [0] * 6
    )
    assert record["top1"][:, SPLIT].tolist() == [
        0,
        1,
        0,
        0,
        1,
        0,
    ]  # the readout follows the end state
    assert (
        float(record["distance_to_first"][1, SPLIT]) > 0.3
        and float(record["distance_to_first"][2].max()) < 1e-4
    )
    s = record["split"]
    assert (
        s["position"] == SPLIT
        and s["group_sizes"] == [4, 2]
        and s["start_index"] == {"a": 0, "b": 1}
    )
    assert np.all(s["distance_between"][:SPLIT] < 1e-4) and np.all(
        s["distance_between"][SPLIT:] > 0.3
    )
    # the one-position map at the split has slope 3 (1 - x^2) in coordinate 0 and 0.5 in the others: 0.5 leads
    for name in ("a", "b"):
        result = s["eigenvalues"][name]
        assert result["converged"] and np.isclose(
            max(np.hypot(result["real"], result["imag"])), 0.5, atol=1e-4
        )
    assert [row["ends_at"] for row in s["line"]] == ["a", "a", "b", "b"] and all(
        row["settled"] for row in s["line"]
    )
    # this map's outcome at the split position is set by the start at that position alone
    mixed = {k: v["ends_at"] for k, v in s["mixed_starts"].items()}
    assert mixed == {
        "a_with_b_at_position": "b", "a_with_b_from_position": "b", "b_with_a_at_position": "a", "b_with_a_from_position": "a",
    }  # fmt: skip
    assert (
        kept["a"].shape == (5, 8)
        and np.isclose(kept["a"][SPLIT, 0], 1.0, atol=1e-2)
        and np.isclose(kept["b"][SPLIT, 0], -1.0, atol=1e-2)
    )
    json.dumps(seeds.to_jsonable(record))  # the record can be written as it is


def test_starts_that_end_alike_have_no_split_and_the_tables_say_so():
    record, kept = seeds.analyse_starts(TwoEnds, starts([0.4, 0.2, 0.7]), CFG)
    assert (
        kept is None
        and record["first_split"] is None
        and "split" not in record
        and record["n_groups"] == [1] * 5
    )
    rows = [
        json.loads(
            json.dumps(
                seeds.to_jsonable(
                    {
                        "id": "one",
                        "category": "x",
                        "n_tokens": 5,
                        "seeds": [0, 1, 2],
                        **record,
                    }
                )
            )
        )
    ]
    split, _ = seeds.analyse_starts(TwoEnds, starts([0.4, -0.2, 0.7, 0.1]), CFG)
    rows.append(
        json.loads(
            json.dumps(
                seeds.to_jsonable(
                    {
                        "id": "two",
                        "category": "y",
                        "n_tokens": 5,
                        "seeds": [0, 1, 2, 3],
                        "token_at_split": " w",
                        **split,
                    }
                )
            )
        )
    )
    moving = dict(
        rows[0],
        id="three",
        last_step=[
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.02, 0.03],
            [0.0, 0.0, 0.0, 0.0, 1e-4],
        ],
    )
    orbit = dict(rows[0], id="four", last_step=[[0.0, 0.0, 0.0, 0.0, 0.05]] * 3)
    assert seeds.moving_positions(moving, 1e-3) == {
        "all_settled": [1, 2],
        "none_settled": [],
        "mixed": [3, 4],
        "slow": [],
    }
    assert seeds.moving_positions(orbit, 1e-3)["none_settled"] == [4]
    text = seeds.tables(rows + [moving, orbit], 1e-3)
    assert "4 prompts; starts per prompt: 3 (3 prompts), 4 (1 prompts)." in text
    assert (
        "| Every start settles at every position, to one end state | 1 of 4 |" in text
    )
    assert "| More than one settled end state at some position | 1 of 4 |" in text
    assert (
        "| At some position some starts settle and others keep moving | 1 of 4 |"
        in text
    )
    assert "| At some position no start settles and all keep moving | 1 of 4 |" in text
    assert "| x | 3 | 0 | 1 | 1 |" in text and "| y | 1 | 1 | 0 | 0 |" in text
    assert (
        "### `two` (y, 5 tokens, 4 starts)" in text
        and "First split at position 2 (token `' w'`)" in text
    )
    assert (
        "reached by 3, 1 starts; 0 starts not settled there" in text
        and "at every position before 2: yes" in text
    )
    assert (
        "0.500 at a, 0.500 at b" in text
        and "| 0.3 | a |" in text
        and "| 0.7 | b |" in text
    )
    assert "| a's initial state, b's at the split position only | b | yes |" in text
    assert "| `three` | x | 5 | 3 | 2 | 3 | 2 | 2.00e-02 |" in text
    assert "None." not in text and "None." in seeds.tables(rows[:1], 1e-3)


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


def test_a_prompt_is_started_from_its_seeds_on_the_model(tiny_model):
    ids = [5, 9, 2, 7, 1, 3]
    cfg = {**CFG, "seeds": {**CFG["seeds"], "recurrences": 12, "batch": 2}}
    record, _ = seeds.analyse_prompt(
        tiny_model, {"id": "p", "category": "test", "input_ids": ids}, [0, 1, 2], cfg
    )
    assert (
        record["seeds"] == [0, 1, 2]
        and record["last_step"].shape == (3, 6)
        and record["top1"].shape == (3, 6)
    )
    # each start is the seeded initial state of the driver, followed for the same number of recurrences
    for row, seed in enumerate(record["seeds"]):
        states = huginn.bind(tiny_model, torch.tensor(ids)[None], seed=seed).run(12)[
            :, 0
        ]
        own = seeds.relative_distance(states[-1], states[-2]).double().numpy()
        assert np.allclose(record["last_step"][row], own, rtol=1e-3, atol=1e-7)
        assert (
            record["top1"][row].tolist()
            == huginn.coda_logits(tiny_model, states[-1][None])[0].argmax(-1).tolist()
        )
    assert np.allclose(record["distance_to_first"][0], 0.0)


def test_a_run_writes_records_and_tables_takes_named_prompts_first_and_resumes(
    tiny_model, tmp_path, monkeypatch
):
    import yaml

    def prompt(ids, name):
        return {"id": name, "category": "test", "input_ids": ids}

    prompts = [
        prompt([5, 9, 2, 7, 1, 3], "a"),
        prompt([8, 4, 6, 1, 2, 9], "b"),
        prompt([3, 1, 2], "c"),
        prompt([4, 4, 1], "d"),
    ]
    monkeypatch.setattr(seeds.huginn, "load_model", lambda *args, **kwargs: tiny_model)
    monkeypatch.setattr(seeds, "select_prompts", lambda cfg, tokenizer: prompts)
    data = tmp_path / "prompts.jsonl"
    data.write_text("{}", encoding="utf-8")
    cfg = {
        **CFG, "run_id": "t", "output_dir": str(tmp_path / "out"), "model": {"dtype": "float32", "device": "cpu"},
        "prompts": {"file": str(data), "limit": 2, "first": ["c"]},
        "seeds": {**CFG["seeds"], "count": 2, "count_for": {"c": 3}, "recurrences": 12},
    }  # fmt: skip
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    seeds.main(str(config))
    out = tmp_path / "out"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [p["id"] for p in manifest["prompts"]] == [
        "c",
        "a",
        "b",
    ]  # the named prompt first, then the first two of the order
    assert sorted(p.stem for p in (out / "prompts").glob("*.json")) == ["a", "b", "c"]
    assert (
        len(
            json.loads((out / "prompts" / "c.json").read_text(encoding="utf-8"))[
                "seeds"
            ]
        )
        == 3
    )
    assert (
        len(
            json.loads((out / "prompts" / "a.json").read_text(encoding="utf-8"))[
                "seeds"
            ]
        )
        == 2
    )
    assert "3 prompts; starts per prompt: 2 (2 prompts), 3 (1 prompts)." in (
        out / "tables.md"
    ).read_text(encoding="utf-8")
    (out / "prompts" / "b.json").unlink()
    stamp = (out / "prompts" / "a.json").stat().st_mtime_ns
    seeds.main(str(config))
    assert (out / "prompts" / "b.json").exists() and (
        out / "prompts" / "a.json"
    ).stat().st_mtime_ns == stamp
