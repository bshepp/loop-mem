"""The subspace tests of Phase 3 step 7 on a tiny random model of Inkling's architecture: what the stored states
give, the candidates read off the weights, the tests against direct computations, and the summary on known numbers."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.hooks.inkling_capture import reader_weights  # noqa: E402
from loopmem.interventions.counter_swap import reader_space, reader_view  # noqa: E402
from loopmem.interventions.memory_tests import output_effect  # noqa: E402
from loopmem.runs import inkling_phase3 as phase3  # noqa: E402
from loopmem.runs import inkling_subspaces as subspaces  # noqa: E402

HIDDEN = 64
CAPTURE = {"capture": {"passes": 3, "coordinates": [5], "state_sample_rate": 1.0, "seed": 0}}
TESTS = {"ks": [1, 2], "swap": True, "seed": 0}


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
    """A Phase 3 output folder for ten short prompts, as ``inkling_phase3`` writes it."""
    folder = tmp_path_factory.mktemp("phase3")
    (folder / "raw").mkdir()
    (folder / "prompts").mkdir()
    g = torch.Generator().manual_seed(1)
    prompts = []
    for i in range(10):
        ids = torch.randint(2, 120, (int(torch.randint(8, 14, (1,), generator=g)),), generator=g).tolist()
        prompt = {"id": f"p{i:02d}", "category": "even" if i % 2 == 0 else "odd", "input_ids": ids}
        record, arrays, _ = phase3.analyse_prompt(model, prompt, CAPTURE, None, None, None)
        np.savez_compressed(folder / "raw" / f"{prompt['id']}.npz", **arrays)
        (folder / "prompts" / f"{prompt['id']}.json").write_text(json.dumps(phase3.to_jsonable(record)), encoding="utf-8")
        prompts.append(prompt)
    return folder, prompts


@pytest.fixture(scope="module")
def fitted(model, run):
    folder, prompts = run
    views = subspaces.load_views(folder, HIDDEN)
    fit_ids = [p["id"] for p in prompts[:7]]
    pop = subspaces.population(views, fit_ids)
    candidates, notes = subspaces.build_candidates({"coordinates": [5], "readers": True, "gates": 3, "principal": 2, "input_principal": 2}, model, pop, HIDDEN)
    return views, pop, candidates, notes, subspaces.fit(views, fit_ids, candidates, n_controls=3, seed=0)


def test_views_means_and_variances_from_the_stored_states(model, run, fitted):
    folder, prompts = run
    views, pop, _, _, _ = fitted
    first = views["p00"]
    n = len(prompts[0]["input_ids"]) - 1  # the first position is left out
    assert first["states"].shape == (3, n, 2 * HIDDEN) and first["input"].shape == (n, 2 * HIDDEN)
    # each block is RMS-normalised (the tiny model's block sums are small enough for the constant in the normalisation to show)
    assert torch.allclose(first["states"][:, :, :HIDDEN].square().mean(-1), torch.ones(3, n), atol=5e-3)
    assert torch.equal(first["input"][:, :HIDDEN], first["input"][:, HIDDEN:])  # the prelude output in both halves
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(prompts[0]["input_ids"])[None])
        states = loop.run(3)
    torch.testing.assert_close(first["states"], reader_view(states[:, 0, 1:], HIDDEN))
    positions = sum(len(p["input_ids"]) - 1 for p in prompts[:7])
    assert pop["states"].shape == (3, positions, 2 * HIDDEN) and pop["means"].shape == (3, 2 * HIDDEN)
    torch.testing.assert_close(pop["means"][1], pop["states"][1].mean(0))
    pooled = pop["states"].flatten(0, 1).double()
    assert torch.allclose(torch.trace(pop["covariance"]), pooled.var(dim=0).sum(), rtol=1e-9)
    axis = torch.eye(2 * HIDDEN)[[5, 70]]
    assert np.isclose(subspaces.variance_inside(pop["states"][2], axis), float(pop["states"][2][:, [5, 70]].double().var(dim=0, unbiased=False).sum()))
    described = subspaces.describe(axis, pop)
    assert described["dim"] == 2 and len(described["state_variance"]) == 3 and 0 < described["variance_share"] < 1


def test_reader_directions_are_what_sets_the_weight_on_block_3(model, run):
    _, prompts = run
    basis = subspaces.reader_directions(model)
    assert basis.shape == (16, 2 * HIDDEN)  # four readers in each of four core layers
    assert torch.allclose(basis @ basis.T, torch.eye(16), atol=1e-5)
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(prompts[0]["input_ids"])[None])
        state = loop.run(1)[0]
        b2, b3 = loop.split(state)
        view = reader_view(state, HIDDEN)
        for layer in range(4):
            beta3 = reader_weights(loop.text.message_input, b2.unsqueeze(-2), b3, layer)  # [4, batch, positions]
            q = loop.text.message_input.query[layer].float()
            direction = torch.cat([-q, q], dim=-1)  # [4, 2 * hidden]
            # the weight is a function of the view along that one direction, and the basis contains the direction
            torch.testing.assert_close(torch.logit(beta3), torch.einsum("rd,btd->rbt", direction, view) * HIDDEN**-0.5, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close((direction @ basis.T) @ basis, direction, atol=1e-4, rtol=1e-4)


def test_gate_directions_are_the_leading_directions_of_the_message_rows(model):
    basis, singular = subspaces.gate_directions(model, 3)
    assert basis.shape == (3, 2 * HIDDEN) and len(singular) == 64  # 16 gates of rank 8 give 128 rows of 64 numbers
    assert torch.allclose(basis @ basis.T, torch.eye(3), atol=1e-5)
    torch.testing.assert_close(basis[:, :HIDDEN], basis[:, HIDDEN:])  # the same direction in both block views
    core = model.model.layers[2:6]
    rows = torch.cat([getattr(layer, name).down_proj.weight[:, HIDDEN:].float() for layer in core for name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")])
    assert rows.shape == (128, HIDDEN)
    w = basis[:, :HIDDEN] * 2**0.5
    assert np.isclose(float((rows @ w.T).square().sum()), sum(s**2 for s in singular[:3]), rtol=1e-4)
    assert singular == sorted(singular, reverse=True)


def test_candidates_are_built_from_the_config_and_matched_by_controls(model, fitted, tmp_path):
    views, pop, candidates, notes, fit = fitted
    assert {name: len(basis) for name, basis in candidates.items()} == {
        "coordinate_5": 2, "reader_weights": 16, "gate_inputs": 3, "principal_directions": 2, "input_principal_directions": 2,
    }  # fmt: skip
    for basis in candidates.values():
        assert torch.allclose(basis @ basis.T, torch.eye(len(basis)), atol=1e-4)
    assert candidates["coordinate_5"].abs().sum(0).nonzero().flatten().tolist() == [5, HIDDEN + 5]
    assert len(notes["gate_inputs"]["singular_values_of_the_stacked_rows"]) == 12
    # the principal directions hold more of the states' variance than anything else of their size
    top = subspaces.describe(candidates["principal_directions"], pop)["variance_share"]
    assert all(top >= subspaces.describe(basis, pop)["variance_share"] - 1e-6 for name, basis in candidates.items() if len(basis) <= 2)
    for name, entry in fit["subspaces"].items():
        report = entry["report"]
        assert len(entry["controls"]) == 3 and all(c.shape == entry["candidate"].shape for c in entry["controls"])
        assert len(report["controls"]) == 3 and len(report["state_variance"]) == 3
        if name != "principal_directions":  # nothing else holds as much variance as the leading principal directions
            assert all(np.isclose(c["variance_share"], report["variance_share"], rtol=2e-2, atol=1e-6) for c in report["controls"]), name
            assert report["mean_overlap_of_controls_with_candidate"] < 0.6
    # bases from files, and the subspaces of a counter run
    np.save(tmp_path / "extra.npy", torch.randn(3, 2 * HIDDEN, generator=torch.Generator().manual_seed(0)).numpy())
    (tmp_path / "counter").mkdir()
    np.savez(tmp_path / "counter" / "subspaces.npz", **{"class_means": torch.eye(2 * HIDDEN)[:2].numpy(), "control/class_means/0": torch.eye(2 * HIDDEN)[2:4].numpy()})
    more, _ = subspaces.build_candidates({"files": {"extra": str(tmp_path / "extra.npy")}, "counter_run": str(tmp_path / "counter")}, model, pop, HIDDEN)
    assert set(more) == {"extra", "counter_class_means"} and more["extra"].shape == (3, 2 * HIDDEN)
    assert torch.allclose(more["extra"] @ more["extra"].T, torch.eye(3), atol=1e-5)


def test_the_tests_on_one_prompt_are_the_direct_computations(model, run, fitted):
    _, prompts = run
    _, _, _, _, fit = fitted
    whole = {"means": fit["means"], "subspaces": {"whole_view": {"candidate": torch.eye(2 * HIDDEN), "controls": []}}}
    _, donor = subspaces.test_prompt(model, prompts[8], None, whole, dict(TESTS, swap=False), passes=3)
    assert donor[0] == "p08" and donor[1].shape[0] == 3
    record, own = subspaces.test_prompt(model, prompts[9], donor, whole, TESTS, passes=3)
    assert record["donor"] == "p08" and own[0] == "p09"
    result = record["subspaces"]["whole_view"]["candidate"]
    assert set(result["effect_between"]) == {1, 2} and set(result["persistence"][1]) == {"pass2", "pass3"} and set(result["persistence"][2]) == {"pass3"}

    with torch.no_grad():
        loop, clean, clean_logits = subspaces.clean_run(model, prompts[9], 3)
        t = clean.shape[2]
        scored = torch.zeros(1, t, dtype=torch.bool)
        scored[:, 1:] = True
        space = reader_space(HIDDEN)

        def with_view(state: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
            """``state`` with the reader's view at every position after the first replaced by ``view``."""
            out = state.clone()
            out[:, 1:] = view.expand(1, t, -1)[:, 1:]
            return out

        for k in (1, 2):
            # with the whole view replaced, pass k+1 reads the mean view itself at every position after the first
            edited = loop.run(3, edits={k: lambda s, k=k: with_view(s, fit["means"][k - 1])})
            direct = output_effect(clean_logits, loop.readout(edited[-1]), scored)["kl"]
            assert result["effect_between"][k] == pytest.approx(direct, rel=2e-2, abs=1e-6)
            assert result["effect_between"][k] > 1e-5
            # the swap gives it the donor's view: the later states are what the pass makes of the donor's state there
            swapped = loop.run(3, edits={k: lambda s, k=k: with_view(s, reader_view(phase3.fit_donor(donor[1], t)[k - 1], HIDDEN))})
            moved = output_effect(clean_logits, loop.readout(swapped[-1]), scored)["kl"]
            assert result["swap"][k]["kl_from_clean"] == pytest.approx(moved, rel=2e-2, abs=1e-6)
            assert 0.0 < result["swap"][k]["donor_likeness"][f"pass{k + 1}"] < 1.5
        last = output_effect(clean_logits, loop.readout(space.edit(torch.eye(2 * HIDDEN), fit["means"][2], list(range(1, t)))(clean[-1])), scored)["kl"]
        assert result["effect_last"] == pytest.approx(last, rel=1e-6)
        # the first position is never edited
        edit = space.edit(torch.eye(2 * HIDDEN), fit["means"][0], list(range(1, t)))
        assert torch.equal(edit(clean[0])[:, 0], clean[0][:, 0]) and not torch.allclose(edit(clean[0])[:, 1:], clean[0][:, 1:])
    json.dumps(phase3.to_jsonable(record))


def test_every_candidate_is_measured_next_to_its_controls(model, run, fitted):
    _, prompts = run
    _, _, _, _, fit = fitted
    _, donor = subspaces.test_prompt(model, prompts[8], None, {"means": fit["means"], "subspaces": {}}, TESTS, passes=3)
    record, _ = subspaces.test_prompt(model, prompts[9], donor, fit, TESTS, passes=3)
    assert set(record["subspaces"]) == set(fit["subspaces"])
    for entry in record["subspaces"].values():
        assert len(entry["controls"]) == 3
        for measured in [entry["candidate"], *entry["controls"]]:
            assert measured["effect_last"] >= 0 and all(v >= 0 for v in measured["effect_between"].values())
            assert set(measured["latch"][1]) == {"intact_update", "cleared_update", "update_ratio", "restoring_cosine"}
            assert set(measured["swap"][2]) == {"donor_likeness", "kl_from_clean", "kl_donor_to_clean", "kl_donor_to_edited", "moved_towards_donor"}
    alone, _ = subspaces.test_prompt(model, prompts[9], None, fit, TESTS, passes=3)
    assert alone["donor"] is None and alone["subspaces"]["coordinate_5"]["candidate"]["swap"] == {}
    assert alone["subspaces"]["coordinate_5"]["candidate"]["effect_between"] == record["subspaces"]["coordinate_5"]["candidate"]["effect_between"]

    stored = [json.loads(json.dumps(phase3.to_jsonable(r))) for r in (record, alone)]
    reports = {name: entry["report"] for name, entry in fit["subspaces"].items()}
    summary = subspaces.summarise(stored, reports, much_less=0.05)
    assert summary["prompts"] == 2 and set(summary["subspaces"]) == set(fit["subspaces"])
    one = summary["subspaces"]["coordinate_5"]
    both = [r["subspaces"]["coordinate_5"]["candidate"]["effect_between"] for r in stored]
    assert one["measurements"]["effect_between/1"]["candidate"] == pytest.approx(np.mean([b["1"] for b in both]))
    assert one["measurements"]["swap/1/moved_towards_donor"]["candidate"] == pytest.approx(stored[0]["subspaces"]["coordinate_5"]["candidate"]["swap"]["1"]["moved_towards_donor"])
    assert one["conditions"]["input_variance"] == reports["coordinate_5"]["input_variance"]
    assert summary["subspaces"]["input_principal_directions"]["verdict"]["1_low_variance_in_input"] is False  # by construction
    text = subspaces.tables(summary, reports)
    assert "| coordinate_5 | 2 |" in text and "## Clear, latch and swap" in text and "nan" not in text.lower()


def test_summary_and_verdict_on_known_numbers():
    def measured(between: float, last: float, persistence: float) -> dict:
        return {"effect_between": {"1": between, "2": between / 2}, "effect_last": last, "persistence": {"1": {"pass2": persistence}}, "latch": {}, "swap": {}}

    def record(candidate: dict, controls: list[dict]) -> dict:
        return {"subspaces": {"v": {"candidate": candidate, "controls": controls}}}

    records = [
        record(measured(1.0, 0.01, 0.9), [measured(0.2, 0.3, 0.1), measured(0.1, 0.2, 0.2)]),
        record(measured(3.0, 0.03, 0.7), [measured(0.4, 0.5, 0.3), measured(0.3, 0.2, 0.2)]),
    ]
    reports = {"v": {"dim": 2, "variance_share": 0.01, "input_variance": 0.001, "state_variance": [0.5, 0.6, 0.7],
                     "controls": [{"input_variance": 0.4, "state_variance": [0.5, 0.6, 0.7]}, {"input_variance": 0.3, "state_variance": [0.5, 0.6, 0.7]}]}}  # fmt: skip
    summary = subspaces.summarise(records, reports, much_less=0.05)
    v = summary["subspaces"]["v"]
    assert v["conditions"] == {"input_variance": 0.001, "state_variance_first_passes": [0.5, 0.6], "effect_between_max": 2.0, "effect_last": 0.02}
    assert v["last_over_between"] == pytest.approx(0.01)
    row = v["measurements"]["effect_between/1"]
    assert row["candidate"] == 2.0 and row["controls_min"] == pytest.approx(0.2) and row["controls_max"] == pytest.approx(0.3) and row["candidate_above_every_control"]
    assert v["measurements"]["persistence/1/pass2"]["candidate"] == pytest.approx(0.8)
    assert v["verdict"] == {"1_low_variance_in_input": True, "2_variance_appears_in_loop": True, "3_read_by_next_pass": True, "4_output_reads_much_less": True, "qualifies": True}
    # an effect after the last pass above 5% of the effect between passes fails condition 4 and nothing else
    records[0]["subspaces"]["v"]["candidate"]["effect_last"] = 0.3
    again = subspaces.summarise(records, reports, much_less=0.05)["subspaces"]["v"]["verdict"]
    assert again["4_output_reads_much_less"] is False and again["3_read_by_next_pass"] is True and again["qualifies"] is False
    text = subspaces.tables(summary, reports)
    assert "| v | 2 | 1.00 | 0.0010 | 0.3000 | 0.5000 0.6000 | 2.0000 (state of pass 1) | 0.2000 to 0.3000 | 0.0200 | 0.2000 to 0.4000 | 0.010 | yes | yes | yes | yes | yes |" in text
    assert "| v | 1 | 2 | 0.8000 | 0.2000 to 0.2000 |" in text
    assert subspaces.summarise([], reports, much_less=0.05) == {"prompts": 0, "much_less": 0.05, "subspaces": {}}
