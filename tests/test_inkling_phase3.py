"""Phase 3 forward-only runner pieces on a tiny randomly initialised model of Inkling's architecture."""

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.runs import inkling_phase3 as phase3  # noqa: E402

HIDDEN, CORE_LAYERS, TOP_K = 64, 4, 2
CFG = {"capture": {"passes": 3, "coordinates": [5, 17], "state_sample_rate": 0.5, "seed": 0}, "verify": True}
A = {"id": "a", "category": "test", "input_ids": [5, 9, 2, 7, 1, 3, 11, 40]}
B = {"id": "b", "category": "test", "input_ids": [8, 4, 6, 1, 2, 9, 30, 12, 44, 3]}


@pytest.fixture(scope="module")
def model():
    config = Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=HIDDEN, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=8, d_rel=4, rel_extent=16, max_position_embeddings=64,
        layer_types=["hybrid_sliding", "hybrid"] * 4, n_layers_per_attn_res_block=2,
        moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=TOP_K,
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


def test_pass_metrics_on_states_with_known_steps():
    first = torch.tensor([[3.0, 0.0, 0.0, 4.0]])  # one position, hidden 2: b2 = (3, 0), b3 = (0, 4)
    states = torch.stack([first, 2 * first, 2 * first + torch.tensor([[0.0, 6.0, 0.0, 0.0]])])
    m = phase3.pass_metrics(states, hidden=2)
    np.testing.assert_allclose(m["state_relative_step"][:, 0], [1.0, 0.6])  # doubling; then a step of 6 on a norm of 10
    np.testing.assert_allclose(m["state_angular_step"][0, 0], 0.0, atol=1e-12)  # doubling does not turn the state
    np.testing.assert_allclose(m["b3_relative_step"][:, 0], [1.0, 0.0])
    np.testing.assert_allclose(m["b2_angular_step"][1, 0], 1 - 6 / np.sqrt(72), atol=1e-12)
    np.testing.assert_allclose(m["state_update_cosine"][0, 0], 0.0, atol=1e-12)  # the second step is at right angles
    assert m["state_norm"].shape == (3, 1)


def test_sampled_positions_depend_only_on_the_prompt_and_the_seed():
    a = phase3.sample_positions("prose-0001", 200, 0.25, seed=0)
    assert np.array_equal(a, phase3.sample_positions("prose-0001", 200, 0.25, seed=0))
    assert not np.array_equal(a, phase3.sample_positions("prose-0002", 200, 0.25, seed=0))
    assert 20 < len(a) < 80
    assert len(phase3.sample_positions("x", 50, 0.0, seed=0)) == 0 and len(phase3.sample_positions("x", 50, 1.0, seed=0)) == 50


def test_a_shorter_donor_is_repeated_and_a_longer_one_cut():
    donor = torch.arange(3 * 1 * 4 * 2, dtype=torch.float32).reshape(3, 1, 4, 2)
    longer = phase3.fit_donor(donor, 6)
    assert longer.shape == (3, 1, 6, 2) and torch.equal(longer[:, :, 4], donor[:, :, 0]) and torch.equal(longer[:, :, :4], donor)
    assert torch.equal(phase3.fit_donor(donor, 3), donor[:, :, :3])


def test_mean_messages_are_the_mean_over_positions_of_what_the_readers_take(model):
    means = phase3.mean_messages_over(model, [A, B], passes=3)
    assert set(means) == {0, 1, 2} and means[1].shape == (CORE_LAYERS, 4, HIDDEN) and means[0].shape == (HIDDEN,)
    with torch.no_grad():
        total = 0
        for prompt in (A, B):
            loop = inkling_loop.bind(model, torch.tensor(prompt["input_ids"])[None])
            total = total + phase3.messages_from_state(loop, loop.run(3)[1])[:, 0, 1:].sum(1)  # read by pass 3
    torch.testing.assert_close(means[2], total / (len(A["input_ids"]) + len(B["input_ids"]) - 2), rtol=0, atol=1e-5)
    with torch.no_grad():  # key 0: the mean prelude output over the same positions
        prelude = torch.cat([inkling_loop.bind(model, torch.tensor(p["input_ids"])[None]).prelude_output[0, 1:] for p in (A, B)])
    torch.testing.assert_close(means[0], prelude.mean(0), rtol=0, atol=1e-5)


def test_analyse_prompt_records_states_channel_decode_and_necessity(model):
    means = phase3.mean_messages_over(model, [A, B], passes=3)
    _, _, donor = phase3.analyse_prompt(model, B, CFG, None, None, None)
    record, arrays, states = phase3.analyse_prompt(model, A, CFG, means, donor, answer_id=11)
    t = len(A["input_ids"])
    assert states.shape == (3, 1, t, 2 * HIDDEN)
    assert record["library_forward_max_abs_logit_difference"] < 1e-5  # the state of pass 3, read out, is the model
    assert arrays["metric/state_relative_step"].shape == (2, t) and arrays["metric/b2_norm"].shape == (3, t)
    assert arrays["decode/top1"].shape == (3, t) and arrays["decode/next_token_nll"].shape == (3, t - 1)
    assert arrays["experts"].shape == (3, CORE_LAYERS, t, TOP_K)
    assert arrays["channel/beta3"].shape == (2, CORE_LAYERS, 4, t) and arrays["channel/gain_at"].shape == (2, CORE_LAYERS, 4, t, 2)
    assert arrays["coordinate/b3"].shape == (3, t, 2) and arrays["coordinate/b1"].shape == (t, 2)
    assert arrays["routing/shared_with_previous_pass"].shape == (2, CORE_LAYERS, t)
    kept = arrays["sample/positions"]
    assert arrays["sample/states"].shape == (3, len(kept), 2 * HIDDEN) and arrays["sample/b1"].shape == (len(kept), HIDDEN)
    np.testing.assert_array_equal(arrays["sample/states"], states[:, 0, kept].numpy())
    assert len(record["answer_probability_by_pass_count"]) == 3

    # no message for pass k+1 is a restart: the output is the model with 3 - k passes
    np.testing.assert_allclose(arrays["necessity/no_message/read_by_pass2/kl"], arrays["decode/kl_to_last_pass_count"][1], atol=1e-12)
    np.testing.assert_allclose(arrays["necessity/no_message/read_by_pass3/kl"], arrays["decode/kl_to_last_pass_count"][0], atol=1e-12)
    for variant in ("mean_all", "mean_query", "mean_key", "mean_value", "mean_mlp", "other_prompt"):
        for k in (2, 3):
            kl = arrays[f"necessity/{variant}/read_by_pass{k}/kl"]
            assert kl.shape == (t,) and (kl > -1e-9).all()
    assert arrays["necessity/mean_all/read_by_pass3/kl"].max() > 1e-6  # the tiny model's channel carries something
    assert set(record["necessity"]) == {"no_message", "mean_all", "mean_query", "mean_key", "mean_value", "mean_mlp", "other_prompt"}


def test_routing_tests_report_forced_routing_and_what_the_message_does_to_routing(model):
    means = phase3.mean_messages_over(model, [A, B], passes=3)
    record, arrays, _ = phase3.analyse_prompt(model, A, CFG, means, None, None)
    t = len(A["input_ids"])
    assert arrays["experts_top1"].shape == (3, CORE_LAYERS, t)
    assert (arrays["experts_top1"][..., None] == arrays["experts"]).any(-1).all()
    for variant in ("pass1_experts", "own_experts_one_position_along"):
        kl = arrays[f"routing/forced/{variant}/kl"]
        assert kl.shape == (t,) and (kl > -1e-9).all() and kl.max() > 1e-8
        assert arrays[f"routing/forced/{variant}/top1_same"].shape == (t,)
    experts = arrays["experts"]
    for k in (2, 3):
        clean = arrays[f"routing/message/clean/read_by_pass{k}/shared_with_pass1"]
        expected = (experts[k - 1][..., :, None] == experts[0][..., None, :]).any(-1).mean(-1)
        np.testing.assert_allclose(clean, expected, atol=1e-7)
        for variant in ("mean_mlp", "mean_all"):
            for key in ("shared_with_clean", "shared_with_pass1"):
                shared = arrays[f"routing/message/{variant}/read_by_pass{k}/{key}"]
                assert shared.shape == (CORE_LAYERS, t) and shared.min() >= 0 and shared.max() <= 1
    assert arrays["routing/message/mean_all/read_by_pass3/shared_with_clean"].min() < 1.0  # the message moves some routing
    assert set(record["routing"]) == {"forced", "message"}
    assert set(record["routing"]["message"]) == {"clean", "mean_mlp", "mean_all"}
    assert "routing" not in phase3.analyse_prompt(model, A, CFG, None, None, None)[0]  # only with the necessity test


def test_a_prompt_given_its_own_messages_as_the_other_prompt_is_unchanged(model):
    _, _, own = phase3.analyse_prompt(model, A, CFG, None, None, None)
    record, arrays, _ = phase3.analyse_prompt(model, A, CFG, None, own, None)
    for k in (2, 3):
        np.testing.assert_allclose(arrays[f"necessity/other_prompt/read_by_pass{k}/kl"], 0.0, atol=1e-9)
        assert arrays[f"necessity/other_prompt/read_by_pass{k}/top1_same"].all()
    assert "mean_all" not in record["necessity"]  # no mean messages were given


def test_records_can_be_written_as_json(model):
    import json

    record, _, _ = phase3.analyse_prompt(model, A, CFG, phase3.mean_messages_over(model, [A], passes=3), None, None)
    json.dumps(phase3.to_jsonable(record))


def test_prompts_are_selected_in_rounds_within_the_token_limit_and_the_categories_asked_for(tmp_path):
    import json

    class WordTokenizer:
        def encode(self, text, add_special_tokens=True):
            return [0] + [len(word) for word in text.split()]

    rows = [{"id": f"{category}-{i}", "category": category, "text": " ".join(["w"] * (2 + i))} for category in ("a", "b", "c") for i in range(6)]
    path = tmp_path / "prompts.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cfg = {"prompts": {"file": str(path), "per_category": 2, "seed": 0, "max_tokens": 6}}
    chosen = phase3.select_prompts(cfg, WordTokenizer())
    assert [p["category"] for p in chosen] == ["a", "b", "c", "a", "b", "c"]  # one per category, then the next round
    assert all(len(p["input_ids"]) <= 6 for p in chosen) and len({p["id"] for p in chosen}) == 6
    assert chosen == phase3.select_prompts(cfg, WordTokenizer())
    cfg["prompts"]["categories"] = ["c", "a"]
    assert {p["category"] for p in phase3.select_prompts(cfg, WordTokenizer())} == {"a", "c"}
    cfg["prompts"]["per_category"] = 100
    assert len(phase3.select_prompts(cfg, WordTokenizer())) == 2 * 4  # four prompts per category fit the limit
    # named prompts: in the order given, nothing drawn; ``@n`` cuts a prompt to its first n tokens
    del cfg["prompts"]["categories"]
    cfg["prompts"]["ids"] = ["c-1", "a-0", "b-5@4"]
    named = phase3.select_prompts(cfg, WordTokenizer())
    assert [p["id"] for p in named] == ["c-1", "a-0", "b-5@4"] and [len(p["input_ids"]) for p in named] == [4, 3, 4]
    assert named[2]["cut_from_tokens"] == 8 and "cut_from_tokens" not in named[0] and named[2]["input_ids"] == [0, 1, 1, 1]
    cfg["prompts"]["ids"] = ["a-0", "b-5"]  # eight tokens: over the limit when not cut
    with pytest.raises(ValueError, match="b-5"):
        phase3.select_prompts(cfg, WordTokenizer())


def test_low_information_positions_are_found_from_the_tokens():
    ids = [1, 7, 7, 9, 4, 4, 4, 12, 9]
    pieces = ["<s>", " the", " the", ",", " a", " a", " a", " .", ","]
    classes = phase3.position_classes(ids, pieces)
    assert classes == {"first": [0], "punctuation": [3, 7, 8], "repeat": [2, 5, 6]}
    assert phase3.position_classes([1, 5, 6], ["<s>", " x", " y"]) == {"first": [0], "punctuation": [], "repeat": []}


def test_ablating_the_message_at_some_positions_leaves_earlier_outputs_alone(model):
    means = phase3.mean_messages_over(model, [A, B], passes=3)
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(A["input_ids"])[None])
        states = loop.run(3)
        clean = torch.log_softmax(loop.readout(states[-1])[0].double(), dim=-1)
        t = states.shape[2]
        for k in (1, 2):
            edited = phase3.ablate_at(loop, states, means[k], k, [4, 6])
            torch.testing.assert_close(edited[:4], clean[:4], rtol=0, atol=1e-5)  # the model is causal (float32 rounding only)
            assert (edited[4:] - clean[4:]).abs().max() > 1e-3
            # at every position it is the necessity test with all four readers given the mean message
            everywhere = phase3.ablate_at(loop, states, means[k], k, list(range(t)))
            _, arrays, _ = phase3.analyse_prompt(model, A, CFG, means, None, None)
            kl = (clean.exp() * (clean - everywhere)).sum(-1).numpy()
            np.testing.assert_allclose(kl, arrays[f"necessity/mean_all/read_by_pass{k + 1}/kl"], atol=1e-9)


def test_position_tests_set_each_class_next_to_random_positions(model):
    means = phase3.mean_messages_over(model, [A, B], passes=3)
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(B["input_ids"])[None])  # ten positions
        states = loop.run(3)
        log_probs = [torch.log_softmax(loop.readout(s)[0].double(), dim=-1) for s in states]
        classes = {"first": [0], "punctuation": [3, 5], "repeat": [], "crowded": list(range(1, 9))}
        out = phase3.position_tests(loop, states, log_probs, means, classes, n_controls=4, seed=0)
    assert set(out) == {"first", "punctuation", "crowded"}  # an empty class is left out
    for k in ("read_by_pass2", "read_by_pass3"):
        entry = out["punctuation"][k]
        assert entry["candidate"]["positions"] == [3, 5] and entry["candidate"]["scored_positions"] == 5  # 4, 6, 7, 8, 9
        assert entry["candidate"]["kl_mean"] > 0
        assert len(entry["controls"]) == 4
        for control in entry["controls"]:
            assert len(control["positions"]) == 2 and not set(control["positions"]) & {0, 3, 5, 9}  # never the first or the last
            assert control["kl_mean"] >= 0 and control["scored_positions"] >= 1
        assert out["first"][k]["candidate"]["scored_positions"] == 9 and len(out["first"][k]["controls"]) == 4
        assert out["crowded"][k]["controls"] == []  # too few other positions to draw eight from
    again = phase3.position_tests(loop, states, log_probs, means, classes, n_controls=4, seed=0)
    assert again["punctuation"]["read_by_pass3"]["controls"] == out["punctuation"]["read_by_pass3"]["controls"]
    json_ready = phase3.to_jsonable(out)
    import json

    json.dumps(json_ready)


def test_analyse_prompt_runs_the_position_tests_when_given_classes(model):
    means = phase3.mean_messages_over(model, [A, B], passes=3)
    cfg = dict(CFG, positions={"controls": 2, "seed": 0})
    prompt = dict(B, position_classes={"first": [0], "punctuation": [4], "repeat": []})
    record, _, _ = phase3.analyse_prompt(model, prompt, cfg, means, None, None)
    assert set(record["positions"]) == {"first", "punctuation"} and "positions" in record["seconds"]
    assert len(record["positions"]["punctuation"]["read_by_pass3"]["controls"]) == 2
    assert "positions" not in phase3.analyse_prompt(model, prompt, CFG, means, None, None)[0]  # only when the config asks
    assert "positions" not in phase3.analyse_prompt(model, B, cfg, means, None, None)[0]  # and the prompt carries classes
    skipped = phase3.analyse_prompt(model, prompt, cfg, means, None, None, positions_test=False)[0]  # and the caller wants it
    assert "positions" not in skipped and "necessity" in skipped


def test_a_pass_can_be_given_another_prelude_output(model):
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(A["input_ids"])[None])
        states = loop.run(3)
        with loop.reading_prelude(loop.prelude_output.clone()):  # its own: nothing changes
            torch.testing.assert_close(loop.first_pass_state(), states[0], rtol=0, atol=0)
            torch.testing.assert_close(loop.step(states[0]), states[1], rtol=0, atol=0)
        other = inkling_loop.bind(model, torch.tensor(B["input_ids"][: len(A["input_ids"])])[None])
        with loop.reading_prelude(other.prelude_output):
            changed = loop.first_pass_state()
        assert (changed - states[0]).abs().max() > 1e-4
        torch.testing.assert_close(loop.first_pass_state(), states[0], rtol=0, atol=0)  # and it is undone afterwards
        torch.testing.assert_close(loop.run(3), states, rtol=0, atol=0)


def test_depth_reference_replaces_what_one_pass_reads_from_the_prelude(model):
    means = phase3.mean_messages_over(model, [A, B], passes=3)
    with torch.no_grad():
        loop = inkling_loop.bind(model, torch.tensor(A["input_ids"])[None])
        states = loop.run(3)
        log_probs = [torch.log_softmax(loop.readout(s)[0].double(), dim=-1) for s in states]
        out = phase3.depth_reference(loop, states, log_probs, means[0])
        assert set(out) == {1, 2, 3}
        replaced = loop.prelude_output.clone()
        replaced[:, 1:] = means[0]
        # read by the last pass: that pass alone runs from the mean, on the real state of the pass before
        with loop.reading_prelude(replaced):
            last = loop.step(states[1])
        direct = torch.log_softmax(loop.readout(last)[0].double(), dim=-1)
        np.testing.assert_allclose(out[3]["kl"], (log_probs[-1].exp() * (log_probs[-1] - direct)).sum(-1).numpy(), atol=1e-9)
        # read by pass 1: passes 2 and 3 then run with the real prelude output on what pass 1 made of the mean
        with loop.reading_prelude(replaced):
            first = loop.first_pass_state()
        direct = torch.log_softmax(loop.readout(loop.step(loop.step(first)))[0].double(), dim=-1)
        np.testing.assert_allclose(out[1]["kl"], (log_probs[-1].exp() * (log_probs[-1] - direct)).sum(-1).numpy(), atol=1e-9)
    for k in (1, 2, 3):
        assert out[k]["kl"][1:].mean() > 1e-4 and out[k]["kl"].shape == (len(A["input_ids"]),)
    torch.testing.assert_close(loop.run(3), states, rtol=0, atol=0)  # the loop is left as it was


def test_analyse_prompt_runs_the_depth_reference_when_the_config_asks(model):
    means = phase3.mean_messages_over(model, [A, B], passes=3)
    record, arrays, _ = phase3.analyse_prompt(model, A, dict(CFG, depth_reference=True), means, None, None)
    assert set(record["depth_reference"]) == {"read_by_pass1", "read_by_pass2", "read_by_pass3"} and "depth_reference" in record["seconds"]
    assert arrays["depth/mean/read_by_pass2/kl"].shape == (len(A["input_ids"]),)
    assert record["depth_reference"]["read_by_pass2"]["kl_mean"] == pytest.approx(float(arrays["depth/mean/read_by_pass2/kl"][1:].mean()), rel=1e-5)
    assert "depth_reference" not in phase3.analyse_prompt(model, A, CFG, means, None, None)[0]
    without = {k: v for k, v in means.items() if k != 0}  # means written before the prelude mean was kept
    assert "depth_reference" not in phase3.analyse_prompt(model, A, dict(CFG, depth_reference=True), without, None, None)[0]


def test_the_stock_loader_gives_the_model_class_the_hooks_are_written_for(model, tmp_path, monkeypatch):
    import transformers

    from loopmem.hooks import inkling

    model.save_pretrained(tmp_path / "snapshot")
    monkeypatch.setattr(inkling, "snapshot_dir", lambda repo, revision: tmp_path / "snapshot")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path: f"tokenizer of {Path(path).name}")
    cfg = {"model": {"repo": "x/y", "revision": "abc", "loader": "stock", "dtype": "float32", "device": "cpu"}}
    loaded, tokenizer, described = phase3.load_model(cfg)
    assert type(loaded) is Inkling2LoopForCausalLM and tokenizer == "tokenizer of snapshot" and described == "stock transformers, weights cast to float32"
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    ids = torch.tensor([A["input_ids"]])
    with torch.no_grad():
        assert torch.equal(loaded(input_ids=ids, use_cache=False).logits, model(input_ids=ids, use_cache=False).logits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_prompt_analysed_on_a_gpu_gives_what_the_cpu_gives(model):
    """Every array and every summary of one prompt, with all the tests switched on, from the model on a GPU and
    from the same model on the CPU. Float32 on two devices agrees to rounding, not to the bit."""
    import copy

    cfg = dict(CFG, depth_reference=True, positions={"controls": 2, "seed": 0})
    prompt = dict(B, position_classes={"first": [0], "punctuation": [4], "repeat": []})
    on_gpu = copy.deepcopy(model).to("cuda")
    assert phase3.device_of(on_gpu).type == "cuda" and phase3.device_of(model).type == "cpu"
    results = {}
    for name, m in (("cpu", model), ("gpu", on_gpu)):
        means = phase3.mean_messages_over(m, [A, B], passes=3)
        assert all(v.device.type == "cpu" for v in means.values())  # kept on the CPU, moved where they are used
        _, _, donor = phase3.analyse_prompt(m, A, cfg, None, None, None)
        assert donor.device.type == phase3.device_of(m).type
        results[name] = (means, *phase3.analyse_prompt(m, prompt, cfg, means, donor, answer_id=11))
    (means_c, record_c, arrays_c, _), (means_g, record_g, arrays_g, states_g) = results["cpu"], results["gpu"]
    assert states_g.device.type == "cuda"
    for k in means_c:
        torch.testing.assert_close(means_g[k], means_c[k], rtol=0, atol=1e-5)
    assert set(arrays_g) == set(arrays_c) and any(k.startswith("necessity/other_prompt") for k in arrays_g)
    for key, expected in arrays_c.items():
        got = arrays_g[key]
        assert isinstance(got, np.ndarray) and got.shape == expected.shape and got.dtype == expected.dtype, key
        if expected.dtype.kind in "iub":  # token ids, experts, top-1 agreement: the same choices
            np.testing.assert_array_equal(got, expected, err_msg=key)
        else:
            np.testing.assert_allclose(got, expected, rtol=1e-3, atol=2e-5, err_msg=key)
    assert record_g["library_forward_max_abs_logit_difference"] < 1e-5
    assert set(record_g) == set(record_c) and set(record_g["positions"]) == {"first", "punctuation"}
    for name in ("first", "punctuation"):  # the same random control positions on both devices
        for k in ("read_by_pass2", "read_by_pass3"):
            c, g = record_c["positions"][name][k], record_g["positions"][name][k]
            assert [x["positions"] for x in g["controls"]] == [x["positions"] for x in c["controls"]]
            assert g["candidate"]["kl_mean"] == pytest.approx(c["candidate"]["kl_mean"], rel=1e-3, abs=1e-7)
    import json

    json.dumps(phase3.to_jsonable(record_g))


def test_decode_metrics_one_pass_count_at_a_time_are_the_stacked_formulas():
    from loopmem.metrics.trajectory import kl_consecutive

    torch.manual_seed(0)
    log_probs = [torch.log_softmax(torch.randn(5, 11, dtype=torch.float64), dim=-1) for _ in range(3)]
    ids = torch.tensor([3, 1, 4, 1, 5])
    m = phase3.decode_metrics(log_probs, ids, answer_id=7)
    stacked = torch.stack(log_probs)
    np.testing.assert_array_equal(m["kl_from_previous_pass_count"], kl_consecutive(stacked).numpy())
    np.testing.assert_array_equal(m["kl_to_last_pass_count"], (stacked[-1].exp() * (stacked[-1] - stacked[:-1])).sum(-1).numpy())
    np.testing.assert_array_equal(m["top1"], stacked.argmax(-1).numpy())
    np.testing.assert_array_equal(m["entropy"], -(stacked.exp() * stacked).sum(-1).numpy())
    np.testing.assert_array_equal(m["next_token_nll"], -stacked[:, :-1].gather(-1, ids[1:][None, :, None].expand(3, -1, 1))[..., 0].numpy())
    np.testing.assert_array_equal(m["answer_probability"], stacked[:, -1, 7].exp().numpy())
    np.testing.assert_array_equal(m["answer_is_top1"], (stacked[:, -1].argmax(-1) == 7).numpy())
    assert m["top1"].shape == (3, 5) and m["next_token_nll"].shape == (3, 4) and m["answer_is_top1"].dtype == bool
    assert "answer_probability" not in phase3.decode_metrics(log_probs, ids, None)


@pytest.mark.parametrize("n", [4, 6])
def test_a_run_at_another_pass_count_records_every_pass_and_matches_the_library_at_that_count(model, n):
    """More passes than the model is configured for (three): a state and a reading pass for each, and the driver
    still gives the library's forward when the library is told to run that many."""
    cfg = {"capture": dict(CFG["capture"], passes=n), "verify": True}
    record, arrays, states = phase3.analyse_prompt(model, A, cfg, None, None, None)
    t = len(A["input_ids"])
    assert states.shape == (n, 1, t, 2 * HIDDEN) and record["passes"] == n
    assert record["library_forward_max_abs_logit_difference"] < 1e-5 and model.config.loop_num_passes == 3  # set back
    assert arrays["metric/state_relative_step"].shape == (n - 1, t) and arrays["decode/top1"].shape == (n, t)
    assert arrays["channel/beta3"].shape == (n - 1, CORE_LAYERS, 4, t) and arrays["coordinate/b3"].shape == (n, t, 2)
    assert arrays["experts"].shape == (n, CORE_LAYERS, t, TOP_K) and arrays["routing/shared_with_previous_pass"].shape == (n - 1, CORE_LAYERS, t)
    assert arrays["sample/states"].shape[0] == n and arrays["decode/next_token_nll"].shape == (n, t - 1)
    three, _, _ = phase3.analyse_prompt(model, A, CFG, None, None, None)
    assert record["last_position_top1_by_pass_count"][:3] == three["last_position_top1_by_pass_count"]  # the first three are the same run
