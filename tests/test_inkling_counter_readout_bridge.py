"""The counter as a scratch register (what the output layers read of it) and the bridge transplant, on a tiny random model."""

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.interventions.counter_swap import edit_in_view, reader_view  # noqa: E402
from loopmem.interventions.memory_tests import output_effect  # noqa: E402
from loopmem.interventions.subspace import orthonormalise  # noqa: E402
from loopmem.runs import inkling_bridge as bridge  # noqa: E402
from loopmem.runs import inkling_counter_readout as readout  # noqa: E402

HIDDEN = 64


@pytest.fixture(scope="module")
def model():
    config = Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=HIDDEN, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=8, d_rel=4, rel_extent=16, max_position_embeddings=64,
        layer_types=["hybrid_sliding", "hybrid"] * 4, n_layers_per_attn_res_block=2,
        moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2,
        loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3, loop_gate_rank=8,
        eos_token_id=1,
    )  # fmt: skip
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(config).eval().requires_grad_(False)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "message" in name:
                param.normal_(std=0.3)
    return model


def subspace(k: int, seed: int) -> torch.Tensor:
    return orthonormalise(torch.randn(k, 2 * HIDDEN, generator=torch.Generator().manual_seed(seed)))


def test_the_counter_tests_on_one_prompt_and_the_verdict(model):
    fitted = {
        "means": torch.randn(3, 2 * HIDDEN, generator=torch.Generator().manual_seed(9)),
        "candidates": {"a": subspace(2, 1)},
        "controls": {"state2": {"a": [subspace(2, 10 + i) for i in range(3)]}, "state3": {"a": [subspace(2, 20 + i) for i in range(3)]}},
    }
    prompt = {"id": "p", "category": "c", "input_ids": [5, 17, 99, 3, 42, 8, 61, 23, 77]}
    record = readout.test_prompt(model, prompt, fitted)
    tests = record["candidates"]["a"]
    assert set(tests) == {f"{t}/{m}" for t in readout.TESTS for m in readout.MATCHING}
    for test in readout.TESTS:
        as_they_are, same_size = tests[f"{test}/matched_variance"], tests[f"{test}/matched_size"]
        assert len(as_they_are["kl"]) == 4 and as_they_are["kl"][0] == pytest.approx(same_size["kl"][0], rel=1e-3)  # the candidate is not rescaled
        # the controls are, to its size (measured as the reader sees it, after it normalises the edited state again: equal to a few percent)
        assert same_size["edit_size"] == pytest.approx([same_size["edit_size"][0]] * 4, rel=0.03)
    # the candidate's rows are the single-subspace edits of counter_swap
    loop = inkling_loop.bind(model, torch.tensor(prompt["input_ids"])[None])
    clean = loop.run(3)
    clean_logits, positions = loop.readout(clean[-1]), list(range(1, 9))
    scored = torch.arange(9) > 0
    basis = fitted["candidates"]["a"]
    between = loop.readout(loop.step(edit_in_view(basis, reader_view(clean[0], HIDDEN), HIDDEN, positions)(clean[1])))
    assert tests["swap/between/matched_variance"]["kl"][0] == pytest.approx(output_effect(clean_logits[0], between[0], scored)["kl"], rel=5e-3)
    last = loop.readout(edit_in_view(basis, reader_view(clean[1], HIDDEN), HIDDEN, positions)(clean[2]))
    assert tests["swap/last_from_pass_2/matched_variance"]["kl"][0] == pytest.approx(output_effect(clean_logits[0], last[0], scored)["kl"], rel=5e-3)
    mean_last = loop.readout(edit_in_view(basis, fitted["means"][2], HIDDEN, positions)(clean[2]))
    assert tests["mean/last/matched_variance"]["kl"][0] == pytest.approx(output_effect(clean_logits[0], mean_last[0], scored)["kl"], rel=5e-3)

    inside = lambda v: {"input_variance": v, "state_variance": [0.5, 2.0, 3.0]}  # noqa: E731
    report = {"candidates": {"a": 2}, "variances": {"a": {"candidate": inside(0.1), "controls": {"state2": [inside(1.0 + i) for i in range(3)], "state3": [inside(1.0)] * 3}}}}
    summary = readout.summarise([record, record], report, much_less=0.05)
    found = summary["candidates"]["a"]
    assert summary["prompts"] == 2 and summary["positions"] == 16 and len(found["verdicts"]) == len(readout.VERDICTS) * 2
    verdict = found["verdicts"]["swap, from the pass before/matched_size"]
    assert verdict["1_low_variance_in_input"] and verdict["2_variance_appears_in_loop"] and isinstance(verdict["qualifies"], bool)
    assert verdict["output_layers_over_next_pass"] == pytest.approx(found["tests"]["swap/last_from_pass_2/matched_size"]["candidate"] / found["tests"]["swap/between/matched_size"]["candidate"])
    text = readout.tables(summary, 0.05)
    assert "## The four conditions" in text and "In distribution" in text and "nan" not in text.lower()


def test_pairs_and_positions():
    a, b = [5, 17, 99, 3, 42, 8, 61], [5, 17, 23, 77, 42, 8, 61]
    assert bridge.aligned(a, b) and not bridge.aligned(a, a) and not bridge.aligned(a, b + [4]) and not bridge.aligned(a, a[:-1] + [9])
    assert bridge.position_sets(a, b) == {"from_the_city_on": [2, 3, 4, 5, 6], "the_city": [2, 3], "between_the_city_and_the_last": [4, 5], "the_last": [6]}
    row = lambda i, ids, country, answer, relation="capital": {"id": i, "input_ids": ids, "answer": answer, "meta": {"relation": relation}}  # noqa: E731
    rows = {"r": row("r", a, "X", " x"), "d": row("d", b, "Y", " y"), "same_answer": row("same_answer", [5, 17, 30, 31, 42, 8, 61], "Z", " x"),
            "other_relation": row("other_relation", [5, 17, 40, 41, 42, 8, 61], "W", " w", "currency"), "longer": row("longer", [5, 17, 50, 51, 52, 42, 8, 61], "V", " v")}  # fmt: skip
    report = {"held_out_prompts": list(rows), "labels": {"r": "X", "d": "Y", "same_answer": "Z", "other_relation": "W", "longer": "V"}}
    assert set(bridge.choose_pairs(rows, report, 2, 0)) == {("r", "d"), ("d", "r"), ("d", "same_answer"), ("same_answer", "d")}
    assert bridge.choose_pairs(rows, report, 1, 0) == bridge.choose_pairs(rows, report, 1, 0) and len(bridge.choose_pairs(rows, report, 1, 0)) == 3


def test_the_transplant_on_one_pair_and_its_summary(model):
    receiver = {"id": "r", "input_ids": [5, 17, 99, 3, 42, 8, 61], "answer_ids": [11, 12], "meta": {"relation": "capital"}}
    donor = {"id": "d", "input_ids": [5, 17, 23, 77, 42, 8, 61], "answer_ids": [13], "meta": {"relation": "capital"}}
    fitted = {"bases": {1: subspace(3, 1), 2: subspace(3, 2)}, "controls": {1: [subspace(3, 10), subspace(3, 11)], 2: [subspace(3, 20), subspace(3, 21)]}}
    record = bridge.transplant_pair(model, receiver, donor, fitted, [1, 2], 3)
    assert record["positions"] == {"from_the_city_on": 5, "the_city": 2, "between_the_city_and_the_last": 2, "the_last": 1} and set(record["edits"]) == {"1", "2"}

    def library(prompt: list[int], answer: list[int]) -> float:
        log_p = torch.log_softmax(model(input_ids=torch.tensor([prompt + answer])).logits[0].double(), dim=-1)
        return float(sum(log_p[len(prompt) - 1 + i, token] for i, token in enumerate(answer)))

    assert record["clean"]["own"] == pytest.approx(library(receiver["input_ids"], [11, 12]), rel=1e-5) and record["clean"]["donor"] == pytest.approx(library(receiver["input_ids"], [13]), rel=1e-5)
    assert record["donor_prompt"]["donor"] == pytest.approx(library(donor["input_ids"], [13]), rel=1e-5)

    # the same edits made one at a time with the single-subspace editor, for the receiver's own answer
    ids = torch.tensor([receiver["input_ids"] + [11, 12]])
    loop = inkling_loop.bind(model, ids)
    clean = loop.run(3)
    donor_states = inkling_loop.bind(model, torch.tensor([donor["input_ids"]])).run(3)
    score = lambda states: float(sum(torch.log_softmax(loop.readout(states[-1])[0].double(), dim=-1)[6 + i, token] for i, token in enumerate([11, 12])))  # noqa: E731
    for k in (1, 2):
        content = reader_view(clean[k - 1], HIDDEN).clone()
        content[:, :7] = reader_view(donor_states[k - 1], HIDDEN)
        by = record["edits"][str(k)]["own"]
        for name, positions in (("the_last", [6]), ("the_city", [2, 3]), ("from_the_city_on", [2, 3, 4, 5, 6])):
            assert by["whole_view"][name] == pytest.approx(score(loop.run(3, edits={k: edit_in_view(torch.eye(2 * HIDDEN), content, HIDDEN, positions)})), rel=1e-4, abs=1e-5)
        assert by["subspace"] == pytest.approx(score(loop.run(3, edits={k: edit_in_view(fitted["bases"][k], content, HIDDEN, [6])})), rel=1e-4, abs=1e-5)
        assert by["controls"][1] == pytest.approx(score(loop.run(3, edits={k: edit_in_view(fitted["controls"][k][1], content, HIDDEN, [6])})), rel=1e-4, abs=1e-5)
        assert by["prelude_output"] != pytest.approx(record["clean"]["own"], rel=1e-6)  # the depth-wise input changes something

    p = bridge.preferences(record)
    assert p["clean"] == pytest.approx(record["clean"]["donor"] - record["clean"]["own"]) and len(p["edits"]["2"]["controls"]) == 2
    summary = bridge.summarise([record, record])
    rows = summary["all_pairs"]["edited_state_of_pass"]["2"]
    assert summary["all_pairs"]["pairs"] == 2 and set(bridge.NAMES) <= set(rows) and isinstance(rows["controls"]["subspace_above_every_control"], bool)
    gap = p["donor_prompt"] - p["clean"]
    assert rows["subspace"]["share_of_the_way"] == pytest.approx((p["edits"]["2"]["subspace"] - p["clean"]) / gap, rel=1e-6)
    text = bridge.tables(summary, {"1": 3, "2": 3})
    assert "## All pairs (2)" in text and "In distribution" in text and "nan" not in text.lower()
