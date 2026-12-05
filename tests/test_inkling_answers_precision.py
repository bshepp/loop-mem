"""Answer scoring by greedy decoding, and the comparison of two numeric precisions, on a tiny random model."""

import copy
import json

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.runs import inkling_answers as answers  # noqa: E402
from loopmem.runs import inkling_precision as precision  # noqa: E402


@pytest.fixture(scope="module")
def model():
    config = Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=64, num_hidden_layers=8,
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


class Numbers:
    def encode(self, text, add_special_tokens=True):
        return [int(word) for word in text.split()]

    def decode(self, tokens):
        return " " + " ".join(str(t) for t in tokens)


def test_what_counts_as_a_right_answer():
    assert answers.is_right(" 77571", " 77571") and answers.is_right(" 77571.\n", " 77571") and answers.is_right("Paris, which", " Paris") and answers.is_right(" EURO", " euro")
    assert not answers.is_right(" 775712", " 77571") and not answers.is_right(" Parisian", " Paris") and not answers.is_right(" the 77571", " 77571") and not answers.is_right("", " F")


def test_what_counts_as_a_right_answer_in_the_chat_format():
    assert answers.reply_text("77571<|end_message|><|content_model_end_sampling|>junk") == "77571" and answers.reply_text("no specials") == "no specials"
    assert answers.gives("77,571", "77571") and answers.gives("The answer is 77571.", "77571") and not answers.gives("775712", "77571") and not answers.gives("177571", "77571")
    assert answers.gives("Brasilia", "Brasília") and answers.gives("Mexican peso", "peso") and answers.gives("EURO", "euro") and not answers.gives("pesos", "peso") and not answers.gives("", "peso")
    assert answers.gives("F", "F", True) and answers.gives("You arrive at F.", "F", True) and not answers.gives("E->B, so F", "F", True) and not answers.gives("f", "F", True) and not answers.gives("", "F", True)
    assert answers.plain("  Brasília, 1,234 ") == "  brasilia, 1234 "


class Chat(Numbers):
    """Numbers as tokens; the chat template puts 100 and 101 around the question, and the two reply-start tokens are 102 and 103."""

    def encode(self, text, add_special_tokens=True):
        return {"<|message_model|>": [102], "<|content_text|>": [103]}.get(text) or super().encode(text, add_special_tokens)

    def apply_chat_template(self, messages, tokenize=True, reasoning_effort=None):
        assert reasoning_effort == "none" and tokenize and len(messages) == 1 and messages[0]["role"] == "user"
        return {"input_ids": [100, *super().encode(messages[0]["content"]), 101]}

    def decode(self, tokens):
        return " ".join(str(t) for t in tokens[:1]) + "<|end_message|>" + " ".join(str(t) for t in tokens[1:])


def test_the_answer_run_in_the_chat_format(model, tmp_path, monkeypatch):
    import yaml

    rows = [{"id": f"q{i}", "category": ["arithmetic", "pointer-1", "pointer-2"][i % 3], "question": " ".join(str(5 + i + j) for j in range(6 + i)), "answer": str(20 + i)} for i in range(6)]
    (tmp_path / "questions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    prompts = answers.chat_prompts(str(tmp_path / "questions.jsonl"), Chat())
    assert prompts[0]["input_ids"] == [100, 5, 6, 7, 8, 9, 10, 101, 102, 103] and prompts[0]["answer_ids"] == [20]
    out = tmp_path / "out"
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3},
        "answers": {"format": "chat", "questions_file": str(tmp_path / "questions.jsonl"), "passes": [1, 3], "new_tokens": 3, "batch_size": 4},
    }), encoding="utf-8")  # fmt: skip
    monkeypatch.setattr(answers, "load_model", lambda cfg: (model, Chat(), "tiny"))
    answers.main(str(tmp_path / "run.yaml"))
    lines = [json.loads(x) for x in (out / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 6 and all("<|" not in line["by_passes"]["3"]["written"] for line in lines) and isinstance(lines[0]["by_passes"]["3"]["exact"], bool)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["by_category"]) == {"arithmetic", "pointer-1", "pointer-2", "pointer", "all"} and summary["by_category"]["pointer"]["prompts"] == 4 and "share_exact" in summary["by_category"]["all"]
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "Chat format" in text and "nothing else" in text and "nan" not in text.lower()
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["tokens_per_prompt"] == [10, 15]


def test_cached_decoding_is_the_uncached_one_and_the_run_with_room_to_write(model, tmp_path, monkeypatch):
    import yaml

    batch = [[5, 17, 99, 3, 42, 8, 61, 23, 77, 31, 12, 9], [8, 61, 23, 77, 31, 12, 9, 40, 2, 3, 4, 6], [7, 7, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]]
    for passes in (1, 3, 5):
        assert answers.write_cached(model, batch, passes, 12) == answers.write(model, batch, passes, 12)
    assert answers.reply_length([20, 21, 22], Chat()) == (0, True)  # the fake tokenizer writes its end-of-message with the first token

    class Plain(Chat):
        def decode(self, tokens):
            return " ".join(str(t) for t in tokens)

    assert answers.reply_length([20, 21, 22], Plain()) == (3, False)
    rows = [{"id": f"q{i}", "category": ["arithmetic", "pointer-1", "two_hop-capital"][i % 3], "question": " ".join(str(5 + i + j) for j in range(6 + i % 2)), "answer": str(20 + i),
             "meta": {"bridge": "33"} if i % 3 == 2 else {}} for i in range(6)]  # fmt: skip
    (tmp_path / "questions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3},
        "answers": {"format": "chat", "questions_file": str(tmp_path / "questions.jsonl"), "passes": [1, 3], "new_tokens": 6, "first_tokens": 2, "cache": True, "batch_size": 4},
    }), encoding="utf-8")  # fmt: skip
    monkeypatch.setattr(answers, "load_model", lambda cfg: (model, Plain(), "tiny"))
    answers.main(str(tmp_path / "run.yaml"))
    lines = {x["id"]: x for x in map(json.loads, (out / "answers.jsonl").read_text(encoding="utf-8").splitlines())}
    entry = lines["q2"]["by_passes"]["3"]
    assert set(entry) == {"written", "right", "exact", "reply_tokens", "ended", "in_the_end", "names_bridge", "answer_loss"} and entry["reply_tokens"] == 6 and not entry["ended"]
    assert "in_the_end" not in lines["q1"]["by_passes"]["3"] and "names_bridge" not in lines["q0"]["by_passes"]["3"]  # a pointer chain; no bridge
    ids = answers.chat_prompts(str(tmp_path / "questions.jsonl"), Plain())[2]["input_ids"]
    assert entry["written"] == " ".join(str(x) for x in answers.write(model, [ids], 3, 6)[0])  # the run wrote what the uncached decoder writes
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))["by_category"]
    assert "share_in_the_end" in summary["all"] and "share_names_bridge" in summary["two_hop"] and "share_names_bridge" not in summary["arithmetic"] and summary["all"]["mean_reply_tokens"]["3"] == 6
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "name the bridge country" in text and "contain the answer anywhere" in text and "nan" not in text.lower()


def test_decoding_a_batch_is_decoding_each_prompt_and_the_answer_loss_is_the_library_one(model):
    batch = [[5, 17, 99, 3, 42], [8, 61, 23, 77, 31, 12, 9, 40], [7, 7, 30]]
    together = answers.write(model, batch, passes=2, new_tokens=3)
    for prompt, written in zip(batch, together):
        ids = list(prompt)
        model.config.loop_num_passes = 2
        with torch.no_grad():
            for _ in range(3):
                ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
        assert written == ids[len(prompt) :]
    wanted = [[11, 12], [13], [14, 15, 16]]
    losses = answers.answer_loss(model, batch, wanted, passes=2)
    with torch.no_grad():
        log_p = torch.log_softmax(model(input_ids=torch.tensor([batch[2] + wanted[2]])).logits[0].double(), dim=-1)
    assert losses[2] == pytest.approx(float(-(log_p[2, 14] + log_p[3, 15] + log_p[4, 16])), rel=1e-6)
    model.config.loop_num_passes = 3


def test_the_answer_run_from_a_config(model, tmp_path, monkeypatch):
    import yaml

    rows = [{"id": f"q{i}", "category": "sum" if i % 2 else "hop", "text": " ".join(str(5 + i + j) for j in range(6 + i)), "answer": f" {20 + i}"} for i in range(5)]
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "ids.json").write_text(json.dumps([r["id"] for r in rows]), encoding="utf-8")
    out = tmp_path / "out"
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3}, "prompts": {"file": str(tmp_path / "prompts.jsonl")},
        "answers": {"ids_file": str(tmp_path / "ids.json"), "max_tokens": 64, "passes": [1, 3, 4], "new_tokens": 2, "batch_size": 2},
    }), encoding="utf-8")  # fmt: skip
    monkeypatch.setattr(answers, "load_model", lambda cfg: (model, Numbers(), "tiny"))
    answers.main(str(tmp_path / "run.yaml"))
    lines = [json.loads(x) for x in (out / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 5 and set(lines[0]["by_passes"]) == {"1", "3", "4"} and isinstance(lines[0]["by_passes"]["3"]["right"], bool) and lines[0]["by_passes"]["3"]["answer_loss"] > 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["prompts"] == 5 and set(summary["by_category"]) == {"hop", "sum", "all"} and summary["by_category"]["all"]["prompts"] == 5
    assert all(0 <= v <= 1 for v in summary["by_category"]["all"]["share_right"].values()) and model.config.loop_num_passes == 3
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "EXTRAPOLATION" in text and "## Share of answers right, %" in text and "nan" not in text.lower()


def test_two_precisions_compared(model, tmp_path, monkeypatch):
    import yaml

    prompt = {"id": "p", "category": "c", "input_ids": [5, 17, 99, 3, 42, 8, 61, 23, 77]}
    a = precision.run_prompt(model, prompt, 4, 3)
    same = precision.compare(a, a, prompt["input_ids"], 0.01)
    assert same["positions"] == 8 and sum(same["flips_by_pass"]) == 0 and same["kl_sum"] == 0 and same["top_token_same"] == 8 and same["loss_sum"] == same["loss_sum_reference"]
    assert a["library_difference"] < 1e-4 and a["log_p"].shape == (9, 120) and a["states"].shape == (4, 9, 128)
    other = copy.deepcopy(model)
    with torch.no_grad():
        for param in other.parameters():
            param.add_(0.02 * torch.randn(param.shape, generator=torch.Generator().manual_seed(1)) * param.abs().mean())
    found = precision.compare(precision.run_prompt(other, prompt, 4, 3), a, prompt["input_ids"], 0.01)
    assert found["kl_sum"] > 0 and max(found["apart_by_pass"]) > 0 and found["flipped_by_then"] == sorted(found["flipped_by_then"]) and len(found["flips_by_pass"]) == 4
    rows = [{"id": f"p{i}", "category": "c", "text": " ".join(str(5 + i + j) for j in range(7 + i))} for i in range(3)]
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3, "dtype": "float32"},
        "prompts": {"file": str(tmp_path / "prompts.jsonl"), "per_category": 100, "seed": 0, "max_tokens": 64}, "precision": {"other": "bfloat16", "reference": "float32", "passes": 4, "far": 0.01},
    }), encoding="utf-8")  # fmt: skip
    asked = []
    # bfloat16 on a GPU where there is one; elsewhere a model with slightly different weights stands in for it
    if torch.cuda.is_available():  # loaded by the library, which keeps in float32 the modules that must stay there (the routers among them)
        model.save_pretrained(tmp_path / "tiny")
        low = Inkling2LoopForCausalLM.from_pretrained(tmp_path / "tiny", dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    else:
        low = other
    monkeypatch.setattr(precision, "load_model", lambda cfg: (asked.append(cfg["model"]["dtype"]) or (low if cfg["model"]["dtype"] == "bfloat16" else model), Numbers(), "tiny"))
    precision.main(str(tmp_path / "run.yaml"))
    assert asked == ["bfloat16", "float32"]  # the other precision runs first
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["prompts"] == 3 and len(summary["median_distance_by_pass"]) == 4 and summary["median_distance_by_pass"][0] > 0
    assert 0 <= summary["output_at_the_shipped_count"]["top_token_same"] <= 1 and summary["prompts_with_a_different_expert_choice_within_the_shipped_passes"] <= 3
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["by_precision"]) == {"bfloat16", "float32"} and manifest["by_precision"]["float32"]["largest_difference_between_driver_and_library"] < 1e-4
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "bfloat16" in text and "EXTRAPOLATION" in text and "nan" not in text.lower()
    print("bf16 driver against the library:", manifest["by_precision"]["bfloat16"])
