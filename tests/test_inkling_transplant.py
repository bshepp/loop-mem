"""Transplanting a value's subspace between prompts (Phase 3 step 9, second half): pairing and scoring on known
inputs, and the edits against direct computations on a tiny random model of Inkling's architecture."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.interventions.counter_swap import reader_view  # noqa: E402
from loopmem.interventions.subspace import project  # noqa: E402
from loopmem.runs import inkling_content as content  # noqa: E402
from loopmem.runs import inkling_phase3 as phase3  # noqa: E402
from loopmem.runs import inkling_transplant as transplant  # noqa: E402

HIDDEN = 64
CAPTURE = {"capture": {"passes": 3, "coordinates": [5], "state_sample_rate": 1.0, "seed": 0}}
PROBE = {"test_share": 0.3, "seed": 0}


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


@pytest.fixture(scope="module")
def run(model, tmp_path_factory):
    """A Phase 3 output folder for twenty addition prompts with their ground truth, as ``inkling_phase3`` writes it."""
    folder = tmp_path_factory.mktemp("phase3")
    (folder / "raw").mkdir()
    (folder / "prompts").mkdir()
    g = torch.Generator().manual_seed(1)
    rows = []
    for i in range(20):
        ids = [1] + torch.randint(2, 120, (int(torch.randint(5, 9, (1,), generator=g)),), generator=g).tolist()
        row = {"id": f"arith-{i:04d}", "category": "arithmetic", "input_ids": ids, "answer": f" {i}",
               "meta": {"carries": [i % 2, (i // 2) % 2], "longest_carry_chain": i % 3}}  # fmt: skip
        record, arrays, _ = phase3.analyse_prompt(model, row, CAPTURE, None, None, None)
        np.savez_compressed(folder / "raw" / f"{row['id']}.npz", **arrays)
        (folder / "prompts" / f"{row['id']}.json").write_text(json.dumps(phase3.to_jsonable(record)), encoding="utf-8")
        rows.append(row)
    return folder, rows


def test_answer_shift_on_known_distributions():
    clean = torch.log(torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64))
    edited = torch.log(torch.tensor([0.1, 0.8, 0.1], dtype=torch.float64))
    shift = transplant.answer_shift(clean, edited, own=0, donor=1)
    assert shift["own_answer_log_prob_change"] == pytest.approx(np.log(0.1 / 0.7))
    assert shift["donor_answer_log_prob_change"] == pytest.approx(np.log(0.8 / 0.2))
    assert shift["top1_is_donor_answer"] is True and shift["top1_is_own_answer"] is False
    assert shift["kl_from_clean"] == pytest.approx(0.7 * np.log(7) + 0.2 * np.log(0.25))
    same = transplant.answer_shift(clean, clean, own=0, donor=1)
    assert same["kl_from_clean"] == 0.0 and same["top1_is_own_answer"] is True and same["own_answer_log_prob_change"] == 0.0


def test_pairs_take_a_donor_with_another_value_another_answer_and_the_same_relation():
    def row(i, country, relation, answer):
        return {"id": f"q{i}", "answer": answer, "meta": {"relation": relation, "bridge": country}}

    rows = [row(0, "A", "capital", " a1"), row(1, "B", "capital", " b1"), row(2, "A", "currency", " a2"), row(3, "B", "currency", " b2"),
            row(4, "C", "language", " c3"), row(5, "A", "capital", None), row(6, "D", "capital", " a1")]  # fmt: skip
    fitted = {"test_ids": [r["id"] for r in rows], "labels": {r["id"]: r["meta"]["bridge"] for r in rows}}
    by_id = {r["id"]: r for r in rows}
    pairs = transplant.choose_pairs(rows, fitted, n=10, seed=0)
    assert {receiver for receiver, _ in pairs} == {"q0", "q1", "q2", "q3", "q6"}  # q4 has no donor with its relation; q5 has no answer
    for receiver, donor in pairs:
        a, b = by_id[receiver], by_id[donor]
        assert a["meta"]["bridge"] != b["meta"]["bridge"] and a["meta"]["relation"] == b["meta"]["relation"] and a["answer"] != b["answer"] and b["answer"]
    assert dict(pairs)["q6"] == "q1"  # q0 and q5 share its answer or have none
    assert transplant.choose_pairs(rows, fitted, n=10, seed=0) == pairs and len(transplant.choose_pairs(rows, fitted, n=2, seed=0)) == 2


def test_the_value_subspace_is_where_the_class_means_differ(run):
    folder, rows = run
    fitted = transplant.fit_value(folder, rows, "carry_out_of_digit_1", [1, 2], HIDDEN, PROBE, n_controls=3)
    fit_ids, test_ids = content.split(rows, PROBE["test_share"], PROBE["seed"])
    assert fitted["fit_ids"] == fit_ids and fitted["test_ids"] == test_ids and fitted["classes"] == [0, 1]
    assert fitted["labels"]["arith-0003"] == 1 and set(fitted["passes"]) == {1, 2}
    sites = content.last_position_sites(folder, fit_ids + test_ids, HIDDEN)
    index = {i: n for n, i in enumerate(sites["ids"])}
    for k, entry in fitted["passes"].items():
        x = sites["sites"][f"state of pass {k}"]
        x_fit = x[[index[i] for i in fit_ids]]
        y = torch.tensor([fitted["labels"][i] for i in fit_ids])
        assert entry["basis"].shape == (1, 2 * HIDDEN) and len(entry["controls"]) == 3 and all(c.shape == (1, 2 * HIDDEN) for c in entry["controls"])
        removed = x_fit - project(x_fit, entry["basis"])
        torch.testing.assert_close(removed[y == 0].mean(0), removed[y == 1].mean(0), atol=1e-5, rtol=0)  # nothing left for a linear probe
        torch.testing.assert_close(entry["mean"], x_fit.mean(0))
        assert set(entry["views"]) == set(test_ids) and torch.equal(entry["views"][test_ids[0]], x[index[test_ids[0]]])
        assert 0 < entry["variance_share"] < 1
    three = transplant.fit_value(folder, rows, "longest_carry_chain", [2], HIDDEN, PROBE, n_controls=1)
    assert three["classes"] == [0, 1, 2] and three["passes"][2]["basis"].shape == (2, 2 * HIDDEN)


def test_transplants_are_the_direct_computations(model, run):
    folder, rows = run
    fitted = transplant.fit_value(folder, rows, "carry_out_of_digit_1", [1, 2], HIDDEN, PROBE, n_controls=2)
    receiver, donor = fitted["test_ids"][0], fitted["test_ids"][1]
    by_id = {r["id"]: r for r in rows}
    record = transplant.transplant_prompt(model, by_id[receiver], donor, own_answer=7, donor_answer=9, fitted=fitted, passes=3)
    assert record["donor"] == donor and set(record["edited_state_of_pass"]) == {1, 2}
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(by_id[receiver]["input_ids"])[None])
        clean = loop.run(3)
        last = clean.shape[2] - 1
        clean_log = torch.log_softmax(loop.readout(clean[-1])[0, last].double(), dim=-1)
        assert record["clean"]["own_answer_log_prob"] == pytest.approx(float(clean_log[7]))
        for k in (1, 2):
            entry = record["edited_state_of_pass"][k]
            assert len(entry["controls"]) == 2 and set(entry["candidate"]) == {"transplant", "mean"} and set(entry["whole_view"]) == {"transplant"}

            def with_donor_view(state: torch.Tensor, k=k) -> torch.Tensor:
                out = state.clone()
                out[:, last] = fitted["passes"][k]["views"][donor]  # the next pass normalises: the scale does not matter
                return out

            edited = loop.run(3, edits={k: with_donor_view})
            direct = torch.log_softmax(loop.readout(edited[-1])[0, last].double(), dim=-1)
            whole = entry["whole_view"]["transplant"]
            assert whole["kl_from_clean"] == pytest.approx(float((clean_log.exp() * (clean_log - direct)).sum()), rel=2e-2, abs=1e-7)
            assert whole["donor_answer_log_prob_change"] == pytest.approx(float(direct[9] - clean_log[9]), rel=2e-2, abs=1e-5)
            assert whole["kl_from_clean"] > 1e-7
    # a prompt given its own content back is left as it was
    own = {**fitted, "passes": {k: {**e, "views": {donor: reader_view(clean[k - 1][0, last], HIDDEN)}, "controls": []} for k, e in fitted["passes"].items()}}
    untouched = transplant.transplant_prompt(model, by_id[receiver], donor, 7, 9, own, passes=3)
    for k in (1, 2):
        for shift in (untouched["edited_state_of_pass"][k]["candidate"]["transplant"], untouched["edited_state_of_pass"][k]["whole_view"]["transplant"]):
            assert abs(shift["kl_from_clean"]) < 1e-9 and abs(shift["own_answer_log_prob_change"]) < 1e-5
    json.dumps(phase3.to_jsonable(record))


def test_summary_and_table_on_known_numbers():
    def shift(own: float, donor: float, becomes: bool) -> dict:
        return {"own_answer_log_prob_change": own, "donor_answer_log_prob_change": donor, "top1_is_donor_answer": becomes, "top1_is_own_answer": not becomes, "kl_from_clean": -own}

    def record(candidate: dict, controls: list[dict], whole: dict) -> dict:
        return {"clean": {"top1_is_own_answer": True},
                "edited_state_of_pass": {"2": {"candidate": {"transplant": candidate, "mean": shift(-0.5, 0.0, False)},
                                               "controls": [{"transplant": c, "mean": shift(-0.1, 0.0, False)} for c in controls],
                                               "whole_view": {"transplant": whole}}}}  # fmt: skip

    records = [
        record(shift(-2.0, 3.0, True), [shift(-0.2, 0.1, False), shift(0.0, 0.3, False)], shift(-4.0, 5.0, True)),
        record(shift(-1.0, 1.0, False), [shift(-0.4, 0.1, False), shift(0.0, -0.1, False)], shift(-2.0, 3.0, True)),
    ]
    summary = transplant.summarise(records)
    assert summary["receivers"] == 2 and summary["clean_top1_is_own_answer"] == 1.0
    row = summary["passes"]["2"]["transplant/donor_answer_log_prob_change"]
    assert row["candidate"] == pytest.approx(2.0) and row["controls_min"] == pytest.approx(0.1) and row["controls_max"] == pytest.approx(0.1)
    assert row["candidate_above_every_control"] is True and row["whole_view"] == pytest.approx(4.0)
    assert summary["passes"]["2"]["transplant/top1_is_donor_answer"]["candidate"] == pytest.approx(0.5)
    assert summary["passes"]["2"]["mean/own_answer_log_prob_change"]["candidate"] == pytest.approx(-0.5)
    assert summary["passes"]["2"]["mean/own_answer_log_prob_change"]["whole_view"] is None
    text = transplant.tables({"two_hop.bridge_country": summary}, {"two_hop.bridge_country": {"dim": {"2": 7}}})
    assert "| two_hop.bridge_country | 2 | donor's content | 7 | 2 | -1.500 | -0.300 to 0.000 | -3.000 | 2.000 | 0.100 to 0.100 | 4.000 | 0.500 | 0.000 to 0.000 | 1.000 |" in text
    assert "| two_hop.bridge_country | 2 | mean content | 7 | 2 | -0.500 | -0.100 to -0.100 | – |" in text
    assert transplant.summarise([]) == {"receivers": 0, "passes": {}}
