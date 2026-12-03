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


# --- several subspaces through a pass at once, Jacobian directions, any device ---------------------------------------


def close(a: dict, b: dict, rel: float = 2e-3, absolute: float = 2e-6) -> None:
    """Two measurements of one subspace agree on every number both have."""
    x, y = subspaces.flat(a), subspaces.flat(b)
    shared = set(x) & set(y)
    assert {key.split("/")[0] for key in shared} >= {"effect_between", "effect_last", "persistence", "persistence_anywhere", "latch"}
    for key in shared:
        assert y[key] == pytest.approx(x[key], rel=rel, abs=absolute), key


def test_describe_reads_the_variances_off_the_covariances(fitted):
    _, pop, candidates, _, _ = fitted
    for basis in candidates.values():
        described = subspaces.describe(basis, pop)
        assert described["input_variance"] == pytest.approx(subspaces.variance_inside(pop["input"], basis), rel=1e-6, abs=1e-12)
        for found, states in zip(described["state_variance"], pop["states"]):
            assert found == pytest.approx(subspaces.variance_inside(states, basis), rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("positions", [None, [3]])
def test_a_candidate_and_its_controls_as_one_batch_give_the_numbers_of_one_at_a_time(model, run, fitted, positions):
    _, prompts = run
    _, _, _, _, fit = fitted
    _, donor = subspaces.test_prompt(model, prompts[8], None, {"means": fit["means"], "subspaces": {}}, TESTS, passes=3)
    one, _ = subspaces.test_prompt(model, prompts[9], donor, fit, TESTS, passes=3, positions=positions)
    kept: dict = {}
    together, own = subspaces.test_prompt(model, prompts[9], donor, fit, dict(TESTS, batched=True), passes=3, positions=positions, kept=kept, check=True)
    assert own[0] == "p09" and set(together["subspaces"]) == set(one["subspaces"]) == set(kept)
    for name, entry in one["subspaces"].items():
        close(entry["candidate"], together["subspaces"][name]["candidate"])
        assert len(together["subspaces"][name]["controls"]) == 3
        for a, b in zip(entry["controls"], together["subspaces"][name]["controls"]):
            close(a, b)
        shares = together["subspaces"][name]["candidate"]["removed_share"]
        assert set(shares) == {1, 2} and all(0 < v < 1.5 for v in shares.values())
    checked = together["batched_against_one_at_a_time"]
    assert checked["subspace"] == "coordinate_5" and checked["largest_difference"] < 1e-4 * max(checked["largest_value"], 1.0)
    edited = [3] if positions else list(range(1, len(prompts[9]["input_ids"])))
    assert together["positions_edited"] == (positions or "all after the first")
    first = kept["coordinate_5"][2]
    assert first["edit"].shape == first["next_difference"].shape == (len(edited), 2 * HIDDEN)
    json.dumps(phase3.to_jsonable(together))


def jacobian_record(model, ids: list[int], name: str = "j0") -> tuple[dict, dict]:
    from loopmem.runs import inkling_jacobian

    cfg = {
        "passes": 3,
        "seed": 0,
        "jacobian": {"k": 3, "ncv": 60, "tol": 1e-6, "maxiter": 60, "singular_k": 0, "positions": [],
                     "full_sequence_max_tokens": len(ids), "full_sequence_vectors": True},
        "modes": {"eigenvalues": 3, "sizes": [1e-3]},
    }  # fmt: skip
    record, directions = inkling_jacobian.spectra_for_prompt(model, {"id": name, "category": "test", "input_ids": ids}, cfg, near=0.05)
    return json.loads(json.dumps(inkling_jacobian.to_jsonable(record))), directions


def test_jacobian_directions_are_carried_into_the_view_and_tested_where_they_were_found(model, fitted, tmp_path):
    views, pop, candidates, _, fit = fitted
    ids = [5, 9, 2, 7, 1, 3]
    record, directions = jacobian_record(model, ids)
    with torch.no_grad():
        loop, clean, _ = subspaces.clean_run(model, {"input_ids": ids}, 3)
    sets = subspaces.jacobian_sets(record, directions, clean, HIDDEN)
    kept_rows = sum(len(rows) for by_position in record["mode_checks"].values() for rows in by_position.values())
    assert sets and sum(len(s["basis"]) for s in sets) == kept_rows  # one direction for a real eigenvalue, two for a pair
    for s in sets:
        assert s["k"] == int(s["point"][1]) and s["modulus"] == pytest.approx(np.hypot(*s["eigenvalue"])) and len(s["basis"]) == (1 if s["real"] else 2)
        assert torch.allclose(s["basis"] @ s["basis"].T, torch.eye(len(s["basis"])), atol=1e-5)
    # what a small move of the raw state along a kept direction changes in the reader's view is the carried direction
    s = sets[0]
    raw = torch.from_numpy(directions[f"{s['point']}/position{s['position']}"][:1]).float()
    x = clean[s["k"] - 1][0, s["position"]]
    seen = subspaces.view_directions(x, raw, HIDDEN)[0]
    step = 1e-3 * float(x.norm())
    difference = (reader_view(x + step * raw[0], HIDDEN) - reader_view(x - step * raw[0], HIDDEN)) / (2 * step)
    torch.testing.assert_close(seen, difference, rtol=0, atol=2e-2 * float(seen.abs().max()))
    radial = torch.cat([x[:HIDDEN], torch.zeros(HIDDEN)])[None]  # the length of a block sum is not seen
    assert float(subspaces.view_directions(x, radial, HIDDEN).norm()) < 1e-2 * float(radial.norm()) / float(x[:HIDDEN].square().mean().sqrt())

    spanned = subspaces.spans(sets, least=0.0)
    points = sorted({s["point"] for s in sets})
    assert set(spanned) == {f"jacobian_j0_{p}" for p in points} | {f"jacobian_all_{p}" for p in points}
    assert set(subspaces.spans(sets, least=0.0, per_prompt=[])) == {f"jacobian_all_{p}" for p in points}
    assert subspaces.spans(sets, least=1e9) == {} and subspaces.overlap(spanned[f"jacobian_j0_{points[0]}"], spanned[f"jacobian_all_{points[0]}"]) == pytest.approx(1.0, abs=1e-4)
    assert subspaces.overlap(torch.eye(2 * HIDDEN)[:2], torch.eye(2 * HIDDEN)[1:4]) == pytest.approx(0.5)

    # the Jacobian's answer to a small edit is the pass's answer
    u = raw[0]
    edit = 1e-3 * float(x.norm()) * u
    with torch.no_grad():
        moved = clean[s["k"] - 1].clone()
        moved[0, s["position"]] += edit
        found = loop.step(moved)[0, s["position"]] - clean[s["k"]][0, s["position"]]
    answer = subspaces.linear_answer(model, loop, clean, s["k"], s["position"], edit, found)
    assert answer["edit_over_state"] == pytest.approx(1e-3, rel=1e-3) and answer["relative_error"] < 0.05 and answer["cosine"] > 0.99
    assert answer["gain_found"] == pytest.approx(answer["gain_predicted"], rel=0.05)

    # the local tests, their summary and tables
    for item in sets:
        item["run"] = "tiny"
    second, more = jacobian_record(model, [7, 3, 11, 4, 9], name="j1")
    with torch.no_grad():
        _, other_clean, _ = subspaces.clean_run(model, {"input_ids": [7, 3, 11, 4, 9]}, 3)
    others = subspaces.jacobian_sets(second, more, other_clean, HIDDEN)
    for item in others:
        item["run"] = "tiny"
    prompts = {"j0": {"id": "j0", "category": "test", "input_ids": ids}, "j1": {"id": "j1", "category": "test", "input_ids": [7, 3, 11, 4, 9]}}
    cfg = dict(TESTS, batched=True)
    records = subspaces.local_tests(model, sets + others, prompts, pop, cfg, 3, 3, tmp_path, {"coordinate_5": candidates["coordinate_5"]})
    assert [r["id"] for r in records] == ["j0", "j1"] and records[0]["donor"] == "j1" and (tmp_path / "local" / "j1.json").exists()
    assert sum(len(r["sets"]) for r in records) == len(sets) + len(others)
    for r in records:
        for row in r["sets"]:
            if "skipped" in row:
                assert row["position"] == 0 and row["skipped"] == "at the first position"
                continue
            assert len(row["controls"]) == 3 and 0 <= row["overlaps"]["coordinate_5"] <= 1 and len(row["report"]["controls"]) == 3
            assert set(row["linear"]) == {"edit_over_state", "gain_predicted", "gain_found", "cosine", "relative_error"}
            assert row["candidate"]["effect_between"]["1"] >= 0 and set(row["candidate"]["persistence"][str(row["k"])]) == {f"pass{j}" for j in range(row["k"] + 1, 4)}
    assert subspaces.local_tests(model, sets + others, prompts, pop, cfg, 3, 3, tmp_path, {}) == records  # nothing is run again
    # a second comparison: the same control subspaces, each edit rescaled to the size of the direction's own
    again = subspaces.local_tests(model, sets + others, prompts, pop, dict(cfg, matched_too=True), 3, 3, tmp_path / "matched", {})
    for a, b in zip(records, again):
        for row, other in zip(a["sets"], b["sets"]):
            if "skipped" in row:
                continue
            assert other["candidate"]["effect_between"] == row["candidate"]["effect_between"] and len(other["controls_of_matched_size"]) == 3
            k = str(row["k"])
            for control in other["controls_of_matched_size"]:  # every control now removes as much as the direction does
                # (to the second order: the view is normalised again after the edit, more visibly so in 64 dimensions)
                assert control["removed_share"][k] == pytest.approx(row["candidate"]["removed_share"][k], rel=5e-2)
                assert control["swap"] == {}
    both = subspaces.local_summary(again, much_less=0.05, least=0.95)
    resized = [row for row in both["sets"] if "skipped" not in row]
    assert all(row["edit_share_matched"]["controls_max"] == pytest.approx(row["edit_share"]["candidate"], rel=5e-2) for row in resized)
    assert all("effect_next_matched" in g for g in both["groups"].values())
    assert "controls of matched size" in subspaces.local_tables(json.loads(json.dumps(phase3.to_jsonable(both))))
    summary = subspaces.local_summary(records, much_less=0.05, least=0.95)
    tested = [row for row in summary["sets"] if "skipped" not in row]
    assert len(summary["sets"]) == len(sets) + len(others) and tested
    for row in tested:
        m = row["effect_next"]
        assert m["controls"] == 3 and 0 <= m["controls_below"] <= 3 and m["controls_min"] <= m["controls_median"] <= m["controls_max"]
        assert set(row["verdict"]) == {"1_low_variance_in_input", "2_variance_appears_in_loop", "3_read_by_next_pass", "4_output_reads_much_less", "qualifies"}
        assert (row["persistence_after"] is None) == (row["k"] == 2)  # nothing is written after the last pass
    assert sum(g["sets"] for g in summary["groups"].values()) == len(tested)
    text = subspaces.local_tables(json.loads(json.dumps(phase3.to_jsonable(summary))))
    assert "## Jacobian directions where they were found" in text and "| j0 | S" in text and "nan" not in text.lower()

    # the folder as a whole: tables for the held-out prompts and for the directions, from what is on disk
    (tmp_path / "prompts").mkdir()
    record, _ = subspaces.test_prompt(model, prompts["j0"], None, fit, dict(TESTS, batched=True), passes=3)
    (tmp_path / "prompts" / "j0.json").write_text(json.dumps(phase3.to_jsonable(record)), encoding="utf-8")
    reports = {name: entry["report"] for name, entry in fit["subspaces"].items()}
    (tmp_path / "fit.json").write_text(json.dumps(phase3.to_jsonable({"subspaces": reports})), encoding="utf-8")
    subspaces.finish(tmp_path, {"scratch_much_less_ratio": 0.05, "jacobian_near_unit_circle": 0.05})
    written = (tmp_path / "tables.md").read_text(encoding="utf-8")
    assert "## The four conditions" in written and "## Jacobian directions where they were found" in written
    assert json.loads((tmp_path / "local_summary.json").read_text(encoding="utf-8"))["least"] == 0.95
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["prompts"] == 1


def test_direction_sets_are_collected_from_the_folders_of_jacobian_runs(model, tmp_path):
    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    (tmp_path / "prompts.jsonl").write_text(
        "\n".join(json.dumps({"id": name, "category": "test", "text": text}) for name, text in (("a-1", "5 9 2 7 1 3"), ("b-1", "7 3 11 4 9 2 6"))) + "\n", encoding="utf-8"
    )
    folders = []
    for run_id, ids in (("first", ["a-1", "b-1@5"]), ("second", ["a-1"])):
        folder = tmp_path / run_id
        (folder / "prompts").mkdir(parents=True)
        (folder / "raw").mkdir()
        config = tmp_path / f"{run_id}.yaml"
        config.write_text(json.dumps({"prompts": {"file": str(tmp_path / "prompts.jsonl"), "ids": ids, "per_category": 1, "seed": 0, "max_tokens": 6}}), encoding="utf-8")
        (folder / "manifest.json").write_text(json.dumps({"run_id": run_id, "config": str(config), "git_commit": "0" * 40}), encoding="utf-8")
        for name in ids:
            tokens = Numbers().encode({"a-1": "5 9 2 7 1 3", "b-1@5": "7 3 11 4 9"}[name])
            record, directions = jacobian_record(model, tokens, name=name)
            (folder / "prompts" / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
            np.savez_compressed(folder / "raw" / f"{name}.npz", **directions)
        folders.append(folder)
    sets, prompts = subspaces.collect_sets(folders, model, Numbers(), 3)
    assert list(prompts) == ["a-1", "b-1@5"] and prompts["b-1@5"]["input_ids"] == [7, 3, 11, 4, 9] and prompts["b-1@5"]["cut_from_tokens"] == 7
    assert {s["run"] for s in sets} == {"first"}  # the second run examined nothing the first had not
    assert {s["prompt"] for s in sets} == {"a-1", "b-1@5"} and len({s["name"] for s in sets}) == len(sets)
    assert subspaces.collect_sets([], model, Numbers(), 3) == ([], {})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_tests_on_a_gpu_agree_with_the_cpu(model, run, fitted):
    import copy

    _, prompts = run
    _, _, _, _, fit = fitted
    on_gpu = copy.deepcopy(model).to("cuda")
    cfg = dict(TESTS, batched=True)
    _, donor = subspaces.test_prompt(model, prompts[8], None, {"means": fit["means"], "subspaces": {}}, TESTS, passes=3)
    _, gpu_donor = subspaces.test_prompt(on_gpu, prompts[8], None, {"means": fit["means"], "subspaces": {}}, TESTS, passes=3)
    cpu, _ = subspaces.test_prompt(model, prompts[9], donor, fit, cfg, passes=3)
    gpu, own = subspaces.test_prompt(on_gpu, prompts[9], gpu_donor, fit, cfg, passes=3, check=True)
    assert own[1].device.type == "cuda"
    for name, entry in cpu["subspaces"].items():
        close(entry["candidate"], gpu["subspaces"][name]["candidate"], rel=5e-3, absolute=5e-6)
        for a, b in zip(entry["controls"], gpu["subspaces"][name]["controls"]):
            close(a, b, rel=5e-3, absolute=5e-6)
    one_at_a_time, _ = subspaces.test_prompt(on_gpu, prompts[9], gpu_donor, fit, TESTS, passes=3, positions=[2])
    assert one_at_a_time["positions_edited"] == [2]
    json.dumps(phase3.to_jsonable(gpu))


def test_held_out_prompts_are_chosen_in_rounds_by_category_within_the_token_limit():
    by_id = {f"{c}-{i}": {"category": c, "input_ids": [0] * (4 + 3 * i)} for c in ("a", "b", "c") for i in range(5)}
    ids = sorted(by_id)
    assert subspaces.choose_held_out(ids, by_id, None, None, seed=0) == ids
    chosen = subspaces.choose_held_out(ids, by_id, 5, 10, seed=0)
    assert len(chosen) == 5 and [by_id[i]["category"] for i in chosen] == ["a", "b", "c", "a", "b"]
    assert all(len(by_id[i]["input_ids"]) <= 10 for i in chosen) and chosen == subspaces.choose_held_out(ids, by_id, 5, 10, seed=0)
    assert len(subspaces.choose_held_out(ids, by_id, None, 10, seed=1)) == 9  # three per category fit the limit


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"))])
def test_the_whole_run_from_a_config(model, run, tmp_path, monkeypatch, device):
    """``main`` on the tiny model: a source run, a Jacobian run, the local tests, the held-out prompts, the tables.
    On a GPU too: the stored states and the candidates stay on the CPU and only the model's work is on the device."""
    import copy

    import yaml

    placed = model if device == "cpu" else copy.deepcopy(model).to(device)

    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    folder, prompts = run
    texts = [{"id": p["id"], "category": p["category"], "text": " ".join(map(str, p["input_ids"]))} for p in prompts]
    texts += [{"id": "home-1", "category": "home", "text": "5 9 2 7 1 3"}]
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps(row) for row in texts) + "\n", encoding="utf-8")
    listed = {"file": str(tmp_path / "prompts.jsonl"), "per_category": 100, "seed": 0, "max_tokens": 64}
    source_config = tmp_path / "source.yaml"
    source_config.write_text(yaml.safe_dump({"model": {"repo": "tiny"}, "capture": CAPTURE["capture"], "prompts": {**listed, "categories": ["even", "odd"]}}), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({"run_id": "source", "config": str(source_config), "git_commit": "0" * 40}), encoding="utf-8")
    jacobian = tmp_path / "jacobian"
    (jacobian / "prompts").mkdir(parents=True)
    (jacobian / "raw").mkdir()
    jacobian_config = tmp_path / "jacobian.yaml"
    jacobian_config.write_text(yaml.safe_dump({"prompts": {**listed, "ids": ["home-1"]}}), encoding="utf-8")
    (jacobian / "manifest.json").write_text(json.dumps({"run_id": "spectra", "config": str(jacobian_config), "git_commit": "1" * 40}), encoding="utf-8")
    record, directions = jacobian_record(model, [5, 9, 2, 7, 1, 3], name="home-1")
    (jacobian / "prompts" / "home-1.json").write_text(json.dumps(record), encoding="utf-8")
    np.savez_compressed(jacobian / "raw" / "home-1.npz", **directions)
    out = tmp_path / "out"
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "run_id": "tiny_subspaces", "source_run": str(folder), "output_dir": str(out), "split": {"test_share": 0.3, "seed": 0},
                "candidates": {"coordinates": [5], "readers": True, "gates": 3, "principal": 2, "input_principal": 2, "jacobian": {"runs": [str(jacobian)]}},
                "tests": {"ks": [1, 2], "swap": True, "batched": True, "prompts": 2, "max_tokens": 64, "seed": 0, "controls": 3},
                "local": True,
            }
        ),
        encoding="utf-8",
    )  # fmt: skip
    monkeypatch.setattr(subspaces, "load_model", lambda cfg: (placed, Numbers(), "tiny"))
    subspaces.main(str(config))
    fit = json.loads((out / "fit.json").read_text(encoding="utf-8"))
    assert len(fit["tested"]) == 2 and set(fit["tested"]) <= set(fit["test_prompts"]) and not set(fit["test_prompts"]) & set(fit["fit_prompts"])
    assert {"coordinate_5", "reader_weights", "gate_inputs", "principal_directions", "input_principal_directions"} <= set(fit["subspaces"])
    assert fit["direction_sets"] and all(s["prompt"] == "home-1" and s["run"] == "spectra" for s in fit["direction_sets"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["jacobian_runs"] == [{"folder": str(jacobian), "run_id": "spectra", "git_commit": "1" * 40}] and manifest["host"]["device"].startswith(device)
    assert manifest["controls_per_subspace"] == 3 and manifest["frozen"]["jacobian_near_unit_circle"] == 0.05
    assert sorted(p.stem for p in (out / "prompts").glob("*.json")) == sorted(fit["tested"]) and (out / "local" / "home-1.json").exists()
    first = json.loads((out / "prompts" / f"{fit['tested'][0]}.json").read_text(encoding="utf-8"))
    assert first["batched_against_one_at_a_time"]["largest_difference"] < 1e-4 and first["donor"] == fit["tested"][1]
    with np.load(out / "subspaces.npz") as arrays:
        assert "control/coordinate_5/2" in arrays.files and any(name.startswith("direction_set/home-1/") for name in arrays.files)
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "## The four conditions" in text and "## Jacobian directions where they were found" in text and "nan" not in text.lower()
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["prompts"] == 2
    # the numbers the predictions are scored on come out of the same folder
    from loopmem.runs import inkling_subspace_scores

    inkling_subspace_scores.main(str(out))
    scored = json.loads((out / "d77_scores.json").read_text(encoding="utf-8"))
    assert scored["sets"]["tested"] + scored["sets"]["not_tested"] == len(fit["direction_sets"]) and scored["held_out_prompts"] == 2
    assert scored["G6"]["checked"] >= 1 and scored["G6"]["largest_difference"] < 1e-4 and scored["G5"]["candidates"] == len(fit["subspaces"])
    assert scored["L3"]["sets"] == scored["sets"]["tested"] and set(scored["G3"]) == {"1_low_variance_in_input", "2_variance_appears_in_loop", "3_read_by_next_pass", "4_output_reads_much_less", "qualifies"}
    assert "## Against the predictions" in (out / "d77_scores.md").read_text(encoding="utf-8")
    assert set(scored["held_out_edit_size"]) == set(fit["subspaces"]) and "effect_last" in scored["held_out_effects"]["coordinate_5"]
    # the same run with every control's edit rescaled to the size of its candidate's
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings.update(run_id="tiny_matched", output_dir=str(tmp_path / "matched"))
    settings["tests"].update(match_edit_size=True, swap=False)
    second = tmp_path / "matched.yaml"
    second.write_text(yaml.safe_dump(settings), encoding="utf-8")
    subspaces.main(str(second))
    assert json.loads((tmp_path / "matched" / "manifest.json").read_text(encoding="utf-8"))["control_edits"].startswith("rescaled")
    assert manifest["control_edits"].startswith("mean ablation") and "**Controls of matched size.**" in (tmp_path / "matched" / "tables.md").read_text(encoding="utf-8")
    assert "**Controls of matched size.**" not in text
    inkling_subspace_scores.main(str(tmp_path / "matched"), "other_name")
    resized = json.loads((tmp_path / "matched" / "other_name.json").read_text(encoding="utf-8"))["held_out_edit_size"]
    assert all(e["median"] == pytest.approx(1.0, abs=0.06) for name, e in resized.items()) and not (tmp_path / "matched" / "d77_scores.json").exists()
    before = (out / "prompts" / f"{fit['tested'][0]}.json").stat().st_mtime_ns
    subspaces.main(str(config), only_finish=True)
    subspaces.main(str(config))  # nothing finished is run again
    assert (out / "prompts" / f"{fit['tested'][0]}.json").stat().st_mtime_ns == before
