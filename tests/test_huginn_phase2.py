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


def test_summary_tables_are_built_from_the_run_files(tiny_model, tmp_path):
    from loopmem.runs import huginn_summary

    prompts = [prompt([5, 9, 2, 7, 1, 3], "a"), prompt([8, 4, 6, 1, 2, 9], "b")]
    kept = []
    (tmp_path / "prompts").mkdir()
    for p in prompts:
        record, loop, states = phase2.analyse_prompt(tiny_model, p, CFG, T, answer_id=11, second_seed=p["id"] == "a")
        record["perturbation"] = phase2.perturbation_table(loop, states, CFG, seed=3)
        record["seconds"]["total"] = 1.0
        if p["id"] == "a":
            record["jacobian"] = phase2.jacobian_eigenvalues(tiny_model, torch.tensor(p["input_ids"]), states, CFG, seed=0)
        else:
            record["swap"] = {"donor": "a", **phase2.swap_tests(tiny_model, loop, kept[0][0], states, kept[0][1], CFG)}
        kept.append((loop, states))
        (tmp_path / "prompts" / f"{p['id']}.json").write_text(json.dumps(phase2.to_jsonable(record)), encoding="utf-8")
    records = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((tmp_path / "prompts").glob("*.json"))]
    (tmp_path / "metrics.json").write_text(json.dumps(phase2.to_jsonable(phase2.pool(records))), encoding="utf-8")
    manifest = {"prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    huginn_summary.main(str(tmp_path))
    text = (tmp_path / "tables.md").read_text(encoding="utf-8")
    assert "2 of 2 prompts done" in text
    assert "| test | 2/2 | 10 |" in text  # two prompts of six tokens: ten positions once the first is left out
    assert "1 pairs of equal token length" in text
    for title in ("## Trajectory classes", "## Perturbation ratio", "## Leading Jacobian eigenvalues", "## State swap and injection swap"):
        assert title in text
    # the class counts in the table are the pooled counts
    counts = phase2.pool(records)["classes_by_window"]["16"]["all"]
    row = next(line for line in text.splitlines() if line.startswith("| 16 | 10 |"))
    for name, n in counts.items():
        assert f"{n} (" in row


def test_an_optional_section_that_fails_is_recorded_and_does_not_stop_the_run():
    record = {"seconds": {}}
    phase2.attempt(record, "perturbation", lambda: [{"ok": True}])
    assert record["perturbation"] == [{"ok": True}] and "errors" not in record and record["seconds"]["perturbation"] >= 0

    def broken():
        raise RuntimeError("no convergence at all")

    phase2.attempt(record, "jacobian", broken)
    assert "jacobian" not in record
    assert record["errors"] == {"jacobian": "RuntimeError: no convergence at all"}
    assert record["seconds"]["jacobian"] >= 0


def test_a_resumed_run_counts_the_optional_sections_already_on_disk():
    records = [
        {"category": "arithmetic", "perturbation": [], "jacobian": {}},
        {"category": "arithmetic", "perturbation": []},
        {"category": "prose", "errors": {"jacobian": "RuntimeError: x"}, "perturbation": []},
        {"category": "prose"},
    ]
    counts = phase2.sections_on_disk(records)
    assert counts["perturbation"] == {"arithmetic": 2, "prose": 1}
    assert counts["jacobian"] == {"arithmetic": 1, "prose": 1}  # an attempt that failed is not tried again on another prompt


def test_the_decay_of_the_step_is_set_against_the_leading_eigenvalue():
    from loopmem.runs import huginn_summary

    steps = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96]
    # after the first position: one position whose step shrinks by 0.9 per recurrence, and the last one by 0.8,
    # both down to a floor of 1e-7
    record = {
        "id": "p", "n_tokens": 3, "report_steps": steps,
        "relative_step": [[1.0, max(0.9**s, 1e-7), max(0.8**s, 1e-7)] for s in steps],
        "jacobian": {
            "step16": {"full_sequence": {"real": [0.5], "imag": [0.0]}},
            "step64": {"full_sequence": {"real": [0.9, 0.5], "imag": [0.0, 0.0]}, "one_position": {"real": [0.6, 0.6], "imag": [0.53, -0.53]}},
        },
    }  # fmt: skip
    rows = {r["what"]: r for r in huginn_summary.decay_rows([record, {"id": "q", "n_tokens": 3, "report_steps": steps, "relative_step": []}], floor=1e-5)}
    largest, last = rows["largest step over positions"], rows["step of the last position"]
    assert largest["interval"] == (64, 96) and largest["rate"] == pytest.approx(0.9)  # 0.9**96 is still above the floor
    assert largest["leading_modulus"] == pytest.approx(0.9) and largest["map"] == "full sequence" and largest["jacobian_at"] == 64
    assert last["interval"] == (32, 48) and last["rate"] == pytest.approx(0.8)  # 0.8**64 is below it
    assert last["leading_modulus"] == pytest.approx(np.hypot(0.6, 0.53)) and last["map"] == "one position"
    text = huginn_summary.decay_table([record])
    assert "0.900" in text and "64–96" in text
    assert huginn_summary.decay_table([]) == "_no Jacobian run yet_\n"


def test_the_late_decay_of_every_prompt_and_where_it_is_still_moving():
    from loopmem.runs import huginn_summary

    steps = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96]
    floor = lambda rate: [max(rate**s, 1e-7) for s in steps]  # noqa: E731
    slow = {"id": "slow", "category": "c", "n_tokens": 4, "report_steps": steps, "relative_step": np.array([floor(1.0), floor(0.5), floor(0.97), floor(0.97)]).T.tolist()}
    fast = {"id": "fast", "category": "c", "n_tokens": 3, "report_steps": steps, "relative_step": np.array([floor(1.0), floor(0.8), floor(0.6)]).T.tolist()}
    rows = huginn_summary.late_decay_rows([fast, slow, {"id": "empty", "category": "c", "n_tokens": 3, "report_steps": steps, "relative_step": []}])
    assert [r["prompt"] for r in rows] == ["slow", "fast"]  # slowest first; a prompt with no steps is left out
    assert rows[0]["interval"] == (64, 96) and rows[0]["rate"] == pytest.approx(0.97)
    assert rows[0]["first_moving"] == 2 and rows[0]["n_moving"] == 2  # position 1 settled long before; the first position is left out
    assert rows[1]["interval"] == (32, 48) and rows[1]["rate"] == pytest.approx(0.8) and rows[1]["first_moving"] == 1 and rows[1]["n_moving"] == 1
    assert not rows[0]["settled"] and rows[1]["settled"]  # 0.97**96 is 0.054: still moving at the last recurrence
    settles = dict(slow, id="settles", report_steps=steps + [512], relative_step=slow["relative_step"] + [[1.0, 1e-7, 1e-7, 1e-7]])
    orbit = dict(fast, id="orbit", relative_step=np.array([floor(1.0), [0.03] * len(steps), floor(0.6)]).T.tolist())
    rows = huginn_summary.late_decay_rows([fast, settles, orbit])
    assert [(r["prompt"], r["settled"]) for r in rows] == [("orbit", False), ("settles", True), ("fast", True)]  # unsettled first
    assert rows[0]["rate"] == pytest.approx(1.0) and rows[0]["last_step"] == pytest.approx(0.03)
    text = huginn_summary.late_decay_table([fast, settles, orbit], near=0.05)
    assert text.startswith("1 of 3 prompts are still moving at the last recurrence")
    assert "Of the 2 that settled, 1 have a rate within 0.05 of 1" in text
    assert "| settles | c | 4 | below 1e-5 | 64–96 | 0.970 | yes | 2 | 2 |" in text and "| fast | c | 3 | below 1e-5 | 32–48 | 0.800 | no | 1 | 1 |" in text
    assert "| orbit | c | 3 | 0.0300 | 64–96 | 1.000 | not settled | 1 | 1 |" in text


def test_the_figure_takes_a_typical_a_slow_and_an_unsettled_prompt():
    from loopmem.runs import plot_huginn_phase2

    steps = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 512]
    series = lambda rate: [max(rate**s, 1e-7) for s in steps]  # noqa: E731

    def record(name: str, rates: list[float], orbit: bool = False) -> dict:
        columns = [series(1.0)] + [series(r) for r in rates] + ([[0.03] * len(steps)] if orbit else [])
        return {"id": name, "category": "c", "n_tokens": len(columns), "report_steps": steps, "relative_step": np.array(columns).T.tolist()}

    records = [record("fast", [0.5, 0.6]), record("usual", [0.5, 0.8]), record("slower", [0.5, 0.85]), record("slow", [0.5, 0.6, 0.95]), record("orbit", [0.5], orbit=True)]
    chosen = plot_huginn_phase2.choose(records)
    assert [(c[1]["id"], c[2]) for c in chosen] == [("usual", None), ("slow", 3), ("orbit", 2)]  # the median of the settled ones, no position picked out
    assert chosen[0][0].startswith("Settles at the usual rate|") and "0.80" in chosen[0][0] and chosen[2][0] == "Does not settle|still moving at recurrence 512"
    assert [c[1]["id"] for c in plot_huginn_phase2.choose(records[:1])] == ["fast"]  # one prompt: one panel


def test_swap_crossovers_count_the_recurrences_until_the_state_changes_sides():
    from loopmem.runs import huginn_summary

    def followed(own: list[float], donor: list[float]) -> list[dict]:
        return [{"steps_after": g + 1, "top1_is_own_final": False, "top1_is_donor_final": True, "relative_distance_to_own_state": a,
                 "relative_distance_to_donor_state": b} for g, (a, b) in enumerate(zip(own, donor))]  # fmt: skip

    quick = {"own_and_donor_answers_differ": True, "state_swap": followed([0.6, 0.4, 0.3], [0.3, 0.5, 0.6]), "injection_swap": followed([0.3, 0.5, 0.6], [0.6, 0.4, 0.3])}
    never = {"own_and_donor_answers_differ": False, "state_swap": followed([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]), "injection_swap": followed([0.1, 0.2, 0.6], [0.9, 0.8, 0.5])}
    assert huginn_summary.swap_crossovers([quick, never]) == {"state_swap": [2, None], "injection_swap": [2, 3]}
    text = huginn_summary.swap_tables([{"swap": quick}, {"swap": never}])
    assert "nearer the receiver's own trajectory than the donor's: 2: 1, more than 3: 1." in text
    assert "nearer the donor's trajectory than the receiver's own: 2: 1, 3: 1." in text


def test_swap_follow_up_pairs_prompts_of_equal_length_both_ways(tiny_model):
    from loopmem.runs import huginn_swaps

    prompts = [prompt([5, 9, 2], "c"), prompt([8, 4, 6], "a"), prompt([1, 2, 3], "b"), prompt([7, 7], "d"), prompt([3, 4, 5, 6], "e"), prompt([6, 5, 4, 3], "f")]
    pairs = huginn_swaps.ordered_pairs(prompts, per_length=12, seed=0)
    assert [(a["id"], b["id"]) for a, b in pairs] == [("a", "b"), ("a", "c"), ("b", "a"), ("b", "c"), ("c", "a"), ("c", "b"), ("e", "f"), ("f", "e")]
    few = huginn_swaps.ordered_pairs(prompts, per_length=2, seed=0)
    assert len(few) == 4 and few == huginn_swaps.ordered_pairs(prompts, per_length=2, seed=0)  # two of the six, and both of the two
    assert all(len(a["input_ids"]) == len(b["input_ids"]) and a["id"] != b["id"] for a, b in few)
    # the test itself on runs that stop at the recurrence taken as final, as the follow-up makes them
    cfg = {"swap": {"at_step": 4, "follow_steps": 3}}
    runs = {}
    for p in prompts[:2]:
        loop = huginn.bind(tiny_model, torch.tensor(p["input_ids"])[None], seed=0)
        with torch.no_grad():
            runs[p["id"]] = (loop, loop.run(10)[:, 0])
    out = phase2.swap_tests(tiny_model, runs["a"][0], runs["c"][0], runs["a"][1], runs["c"][1], cfg)
    assert len(out["state_swap"]) == 3 and out["state_swap"][-1]["steps_after"] == 3
    with torch.no_grad():
        expected = huginn.core_step(tiny_model, runs["a"][1][4][None], runs["c"][0].injected)[0]  # its own state, the donor's input
    distance = float(torch.linalg.vector_norm(expected - runs["a"][1][5]) / torch.linalg.vector_norm(runs["a"][1][5]))
    assert np.isclose(out["injection_swap"][0]["relative_distance_to_own_state"], distance)


def test_the_step_and_the_cosine_to_a_later_state_are_kept_for_every_recurrence(tiny_model):
    record, _, states = phase2.analyse_prompt(tiny_model, prompt([5, 9, 2, 7, 1, 3]), CFG, None, None, False)
    series = phase2.step_and_cosine_series(states, finals=[8, 24, 99])
    assert set(series) == {"relative_step", "one_minus_cosine_to_8", "one_minus_cosine_to_24"}  # 99 is past the end
    assert series["relative_step"].shape == (24, 6) and series["relative_step"].dtype == np.float32
    assert series["one_minus_cosine_to_8"].shape == (8, 6) and series["one_minus_cosine_to_24"].shape == (24, 6)
    # the steps the record reports (1, 2, 8, 24) are rows of the full series
    assert np.allclose(series["relative_step"][[0, 1, 7, 23]], record["relative_step"], rtol=1e-6)
    exact = 1.0 - torch.nn.functional.cosine_similarity(states[:24].double(), states[24].double()[None], dim=-1)
    assert np.allclose(series["one_minus_cosine_to_24"], exact.numpy(), rtol=1e-3, atol=1e-9)


def test_a_seed_names_the_same_start_and_perturbation_in_half_precision(tiny_model):
    from loopmem.metrics.perturbation import random_perturbation

    shape = (1, 6, 64)
    full = huginn.initial_state(tiny_model, torch.zeros(shape), seed=3)
    half = huginn.initial_state(tiny_model, torch.zeros(shape, dtype=torch.bfloat16), seed=3)
    assert half.dtype == torch.bfloat16 and torch.equal(half, full.to(torch.bfloat16))
    assert torch.equal(full, huginn.initial_state(tiny_model, torch.zeros(shape), seed=3)) and not torch.equal(full, huginn.initial_state(tiny_model, torch.zeros(shape), seed=4))
    a = random_perturbation(full, 0.1, torch.Generator().manual_seed(5))
    b = random_perturbation(half, 0.1, torch.Generator().manual_seed(5))
    assert b.dtype == torch.bfloat16 and torch.allclose(b.float(), a, rtol=0.02, atol=1e-3 * float(a.abs().max()))
    # in full precision nothing changed: the direction is drawn in the state's own type, as before
    again = torch.randn(full.shape, generator=torch.Generator().manual_seed(5), dtype=torch.float32)
    again = again / torch.linalg.vector_norm(again, dim=-1, keepdim=True) * 0.1 * torch.linalg.vector_norm(full, dim=-1, keepdim=True)
    assert torch.equal(a, again)


def test_a_half_precision_run_keeps_float32_statistics_and_refuses_jacobian_products(tiny_model):
    import copy

    half = copy.deepcopy(tiny_model).to(torch.bfloat16)
    record, _, states = phase2.analyse_prompt(half, prompt([5, 9, 2, 7, 1, 3]), CFG, T, answer_id=11, second_seed=True)
    assert states.dtype == torch.bfloat16
    assert np.isfinite(record["relative_step"]).all() and record["second_seed"]["relative_distance"].shape == (4, 6)
    assert phase2.step_and_cosine_series(states, [24])["one_minus_cosine_to_24"].dtype == np.float32
    with pytest.raises(TypeError, match="float32 or float64"):
        phase2.jacobian_eigenvalues(half, torch.tensor([5, 9, 2, 7, 1, 3]), states, CFG, seed=0)


def test_a_limit_takes_the_first_prompts_of_the_same_order(tmp_path):
    class Words:
        def encode(self, text, add_special_tokens=True):
            return list(range(len(text.split())))

    rows = [{"id": f"{c}-{i}", "category": c, "text": "a b c" if i else "a b c d e f g h i j"} for c in ("x", "y") for i in range(6)]
    file = tmp_path / "prompts.jsonl"
    file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cfg = {"prompts": {"file": str(file), "per_category": 3, "seed": 0, "max_tokens": 8}}
    whole = phase2.select_prompts(cfg, Words())
    assert len(whole) == 6 and [p["category"] for p in whole] == ["x", "y"] * 3 and all(not p["id"].endswith("-0") for p in whole)
    cfg["prompts"]["limit"] = 4
    assert [p["id"] for p in phase2.select_prompts(cfg, Words())] == [p["id"] for p in whole[:4]]


def test_a_run_writes_records_series_and_pooled_metrics_and_resumes(tiny_model, tmp_path, monkeypatch):
    import yaml

    prompts = [prompt([5, 9, 2, 7, 1, 3], "a"), prompt([8, 4, 6, 1, 2, 9], "b"), prompt([3, 1, 2], "c")]
    monkeypatch.setattr(phase2.huginn, "load_model", lambda *args, **kwargs: tiny_model)
    monkeypatch.setattr(phase2, "select_prompts", lambda cfg, tokenizer: prompts)
    data = tmp_path / "prompts.jsonl"
    data.write_text("{}", encoding="utf-8")
    cfg = {
        **CFG, "run_id": "t", "output_dir": str(tmp_path / "out"), "pool_every": 2,
        "trajectory": {**CFG["trajectory"], "series": [8, 24]},
        "model": {"dtype": "float32", "device": "cpu"}, "prompts": {"file": str(data)},
        "extras": {"prompts_per_category": 1, "jacobian_prompts_per_category": 1, "swap_candidates_kept": 2, "swap_max_tokens": 6},
    }  # fmt: skip
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    phase2.main(str(config))
    out = tmp_path / "out"
    assert sorted(p.stem for p in (out / "prompts").glob("*.json")) == ["a", "b", "c"]
    assert np.load(out / "series" / "a.npz")["one_minus_cosine_to_24"].shape == (24, 6) and (out / "series" / "c.npz").exists()
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8"))["n_prompts"] == 3  # pooled at the end as well as every second prompt
    first = json.loads((out / "prompts" / "a.json").read_text(encoding="utf-8"))
    assert "perturbation" in first and "jacobian" in first
    assert json.loads((out / "prompts" / "b.json").read_text(encoding="utf-8"))["swap"]["donor"] == "a"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["host"]["device"] == "cpu" and manifest["host"]["gpu"] is None and manifest["precision"].startswith("weights float32")
    # a second start leaves what is there alone and only fills the gap
    (out / "prompts" / "c.json").unlink()
    stamp = (out / "prompts" / "a.json").stat().st_mtime_ns
    phase2.main(str(config))
    assert (out / "prompts" / "c.json").exists() and (out / "prompts" / "a.json").stat().st_mtime_ns == stamp


def test_the_commit_of_a_cloud_run_comes_from_the_environment(monkeypatch):
    from loopmem.runs import common

    monkeypatch.setenv("LOOPMEM_GIT_COMMIT", "abc123")
    assert common.git_commit() == "abc123"
    monkeypatch.delenv("LOOPMEM_GIT_COMMIT")
    assert common.git_commit() != "abc123"


def test_the_twin_run_in_the_same_batch_gives_the_two_trajectories_run_apart(tiny_model):
    apart = phase2.analyse_prompt(tiny_model, prompt([5, 9, 2, 7, 1, 3]), CFG, T, answer_id=11, second_seed=False)
    cfg = {**CFG, "trajectory": {**CFG["trajectory"], "twin_in_batch": True}}
    together = phase2.analyse_prompt(tiny_model, prompt([5, 9, 2, 7, 1, 3]), cfg, T, answer_id=11, second_seed=False)
    assert together[2].shape == apart[2].shape == (25, 6, 64)
    assert torch.allclose(together[2], apart[2], rtol=1e-4, atol=1e-6)
    assert np.allclose(together[0]["twin_distance"], apart[0]["twin_distance"], rtol=1e-2, atol=1e-9)  # a difference of nearly equal states
    assert together[0]["labels"] == apart[0]["labels"]
    # the pair itself: row for row what each start gives alone
    loop = huginn.bind(tiny_model, torch.tensor([[5, 9, 2, 7, 1, 3]]), seed=0)
    other = loop.start + 0.01 * torch.ones_like(loop.start)
    with torch.no_grad():
        own, twin = phase2.run_with_twin(loop, other, 6)
        alone = huginn.bind(tiny_model, torch.tensor([[5, 9, 2, 7, 1, 3]]), start=other).run(6)[:, 0]
    assert torch.allclose(own, loop.run(6)[:, 0], rtol=1e-4, atol=1e-6) and torch.allclose(twin, alone, rtol=1e-4, atol=1e-6)
    assert own.untyped_storage().data_ptr() != twin.untyped_storage().data_ptr()
