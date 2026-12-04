"""Fine-tuning the loop block of a tiny random model of Inkling's architecture: what is trained, that padding is
harmless, and the run from a config."""

import copy
import json

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_lora  # noqa: E402
from loopmem.runs import inkling_finetune as ft  # noqa: E402


@pytest.fixture(scope="module")
def base():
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


def prompts(n: int, seed: int = 1) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    return [{"id": f"p{i:02d}", "category": "c", "input_ids": torch.randint(2, 120, (int(torch.randint(6, 15, (1,), generator=g)),), generator=g).tolist()} for i in range(n)]


def test_only_the_loop_block_is_trainable_and_the_model_starts_unchanged(base):
    model = copy.deepcopy(base)
    ids = torch.tensor([prompts(1)[0]["input_ids"]])
    with torch.no_grad():
        before = model(input_ids=ids).logits
    names = inkling_lora.attach(model, rank=4, alpha=8.0)
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, before)  # the low-rank update is zero at the start
    layers = {int(name.split(".")[2]) for name in names if name.startswith("model.layers.")}
    assert layers == {2, 3, 4, 5}  # the core layers and no other
    kinds = {name.split(".")[3] for name in names if name.startswith("model.layers.")}
    assert kinds == {"self_attn", "q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"}
    assert "model.message_input.query" in names and not any("mlp.experts" in n or "mlp.gate" in n or "lm_head" in n or "embed" in n for n in names)
    assert sum("lora_a" in n for n in names) == 4 * 4 and len(inkling_lora.trainable(model)) == len(names)
    with pytest.raises(ValueError, match="already has adapters"):
        inkling_lora.attach(model, rank=4, alpha=8.0)


def test_padding_on_the_right_changes_nothing_before_it(base):
    batch = prompts(3)
    ids, targets = ft.collate(batch, torch.device("cpu"))
    with torch.no_grad():
        together = base(input_ids=ids).logits
        for row, prompt in enumerate(batch):
            alone = base(input_ids=torch.tensor([prompt["input_ids"]])).logits[0]
            assert torch.allclose(together[row, : len(prompt["input_ids"])], alone, atol=1e-5)
            assert targets[row, : len(prompt["input_ids"]) - 1].tolist() == prompt["input_ids"][1:] and (targets[row, len(prompt["input_ids"]) - 1 :] == ft.IGNORE).all()
    groups = ft.make_batches(prompts(12), tokens_per_batch=40)
    assert sum(len(g) for g in groups) == 12 and all(len(g) * max(len(p["input_ids"]) for p in g) <= 40 for g in groups)
    assert ft.learning_rate(0, 100, 1.0, 10) == pytest.approx(0.1) and ft.learning_rate(99, 100, 1.0, 10) == pytest.approx(0.1, abs=0.01) and ft.learning_rate(10, 100, 1.0, 10) == pytest.approx(1.0)


def test_training_moves_the_adapter_and_a_saved_adapter_gives_the_same_model(base, tmp_path):
    model = copy.deepcopy(base)
    names = inkling_lora.attach(model, rank=4, alpha=8.0, seed=3)
    start = inkling_lora.adapter_state(model)
    c = {"steps": 6, "lr": 3e-3, "warmup": 2, "grad_clip": 1.0, "seed": 0, "passes_min": 1, "passes_max": 4, "rank": 4, "alpha": 8.0, "log_every": 100}
    timings = ft.train(model, ft.make_batches(prompts(10), 60), c, tmp_path)
    log = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(log) == 6 and {row["passes"] for row in log} <= {1, 2, 3, 4} and len({row["passes"] for row in log}) > 1
    assert timings["steps"] == 6 and timings["seconds_per_step_median"] > 0 and model.config.loop_num_passes == 3  # the shipped count is put back
    end = inkling_lora.adapter_state(model)
    assert set(end) == set(names) and sum(not torch.equal(start[n], end[n]) for n in names) > len(names) // 2
    frozen = dict(base.named_parameters())
    for name, param in model.named_parameters():
        if name not in end and name in frozen:
            assert torch.equal(param, frozen[name]), name  # nothing outside the adapter has moved
    inkling_lora.save_adapter(tmp_path / "adapter.pt", model, {"rank": 4, "alpha": 8.0, "steps_done": 6})
    fresh = copy.deepcopy(base)
    meta = inkling_lora.load_adapter(fresh, tmp_path / "adapter.pt")
    ids = torch.tensor([prompts(1, seed=5)[0]["input_ids"]])
    with torch.no_grad():
        assert meta["steps_done"] == 6 and torch.allclose(fresh(input_ids=ids).logits, model(input_ids=ids).logits, atol=1e-6)
        assert not torch.allclose(fresh(input_ids=ids).logits, base(input_ids=ids).logits, atol=1e-4)  # and it is not the base model
    assert not any(p.requires_grad for p in fresh.parameters())
    inkling_lora.save_adapter(tmp_path / "other.pt", model, {"rank": 2, "alpha": 8.0})
    with pytest.raises(ValueError, match="does not fit"):
        torch.save({"meta": {"rank": 4, "alpha": 8.0}, "state": {"nothing": torch.zeros(1)}}, tmp_path / "bad.pt")
        inkling_lora.load_adapter(copy.deepcopy(base), tmp_path / "bad.pt")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"))])
def test_the_whole_run_from_a_config(base, tmp_path, monkeypatch, device):
    import yaml

    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    rows = prompts(14)
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps({"id": p["id"], "category": p["category"], "text": " ".join(map(str, p["input_ids"]))}) for p in rows) + "\n", encoding="utf-8")
    (tmp_path / "train.json").write_text(json.dumps([p["id"] for p in rows[:10]]), encoding="utf-8")
    (tmp_path / "eval.json").write_text(json.dumps([p["id"] for p in rows[10:]]), encoding="utf-8")
    out = tmp_path / "out"
    cfg = {
        "run_id": "tiny_ft", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3}, "prompts": {"file": str(tmp_path / "prompts.jsonl")},
        "train": {"ids_file": str(tmp_path / "train.json"), "max_tokens": 10, "tokens_per_batch": 40, "steps": 5, "lr": 1e-3, "warmup": 2, "grad_clip": 1.0, "seed": 0,
                  "passes_min": 1, "passes_max": 4, "rank": 4, "alpha": 8.0, "save_every": 2},
        "eval": {"ids_file": str(tmp_path / "eval.json"), "max_tokens": 12, "passes": 5, "coordinate": 7, "prompts": 3, "curve_at": [0, 2, 4], "curve_prompts": 2},
    }  # fmt: skip
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    placed = copy.deepcopy(base).to(device)
    monkeypatch.setattr(ft, "load_model", lambda cfg: (placed, Numbers(), "tiny"))
    ft.main(str(tmp_path / "run.yaml"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["train_prompts"] == 10 and manifest["host"]["device"].startswith(device) and "induced" in manifest["extrapolation"]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["passes"] == [1, 2, 3, 4, 5] and len(summary["next_token_loss_before"]) == 5 and len(summary["marker_coordinate_after"]) == 5
    assert summary["next_token_loss_before"] != summary["next_token_loss_after"] and summary["trainable_parameters"]["adapters"] > 0
    assert summary["training"]["steps"] == 5 and (out / "adapter.pt").exists() and len((out / "train_log.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    before = json.loads((out / "eval_before.json").read_text(encoding="utf-8"))
    assert before["prompts"] == 3 and before["positions"] > 0
    curve = json.loads((out / "eval_curve.json").read_text(encoding="utf-8"))
    assert [point["steps"] for point in curve] == [0, 2, 4] and all(point["prompts"] == 2 and len(point["next_token_loss_by_pass_count"]) == 5 for point in curve)
    assert curve[0]["next_token_loss_by_pass_count"] != curve[2]["next_token_loss_by_pass_count"]
    # the evaluation's loss at the shipped count is the library's own
    with torch.no_grad():
        clean = copy.deepcopy(base)
        total = count = 0
        for p in rows[10:13]:
            ids = torch.tensor(p["input_ids"][:12])
            log_p = torch.log_softmax(clean(input_ids=ids[None]).logits[0].double(), dim=-1)
            total += float(-log_p[1:-1].gather(-1, ids[2:, None]).sum())
            count += len(ids) - 2
    assert before["next_token_loss_by_pass_count"][2] == pytest.approx(total / count, rel=1e-5)
    with pytest.raises(ValueError, match="both the training and the evaluation"):
        (tmp_path / "eval.json").write_text(json.dumps([rows[0]["id"]]), encoding="utf-8")
        ft.main(str(tmp_path / "run.yaml"))


def test_gradient_checkpointing_gives_the_same_gradients(base, tmp_path):
    batch = prompts(4, seed=9)
    ids, targets = ft.collate(batch, torch.device("cpu"))

    def gradients(checkpointing: bool) -> dict:
        model = copy.deepcopy(base)
        inkling_lora.attach(model, rank=4, alpha=8.0, seed=1)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, inkling_lora.LoRALinear):
                    module.lora_b.normal_(std=0.05, generator=torch.Generator().manual_seed(2))  # so that both factors get a gradient
        if checkpointing:
            model.gradient_checkpointing_enable()
            model.train()
        model.config.loop_num_passes = 4
        logits = model(input_ids=ids).logits
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=ft.IGNORE).backward()
        return {name: param.grad.clone() for name, param in model.named_parameters() if param.requires_grad}, logits.detach()

    (plain, plain_logits), (saved, saved_logits) = gradients(False), gradients(True)
    assert torch.allclose(plain_logits, saved_logits, atol=1e-6)  # training mode is the same function: no dropout
    assert set(plain) == set(saved) and all(g.abs().max() > 0 for g in plain.values())
    for name in plain:
        assert torch.allclose(plain[name], saved[name], atol=1e-6, rtol=1e-4), name
    # and the training loop with it switched on leaves the model in evaluation mode
    model = copy.deepcopy(base)
    inkling_lora.attach(model, rank=4, alpha=8.0)
    c = {"steps": 3, "lr": 1e-3, "warmup": 1, "grad_clip": 1.0, "seed": 0, "passes_min": 2, "passes_max": 4, "rank": 4, "alpha": 8.0, "log_every": 100, "gradient_checkpointing": True}
    timings = ft.train(model, ft.make_batches(batch, 60), c, tmp_path)
    assert timings["steps_skipped_for_memory"] == 0 and not model.training and not model.model.gradient_checkpointing


def test_the_two_parts_of_the_adapter_can_be_trained_apart(base, tmp_path):
    ids = torch.tensor([prompts(1, seed=4)[0]["input_ids"]])
    for parts, has_lora, has_gates in ((("adapters",), True, False), (("gates",), False, True)):
        model = copy.deepcopy(base)
        names = inkling_lora.attach(model, rank=4, alpha=8.0, parts=parts)
        assert any("lora_" in n for n in names) == has_lora and any("message_gate" in n for n in names) == has_gates
        assert ("model.message_input.query" in names) == has_gates
        ft.train(model, ft.make_batches(prompts(6), 60), {"steps": 3, "lr": 3e-3, "warmup": 1, "grad_clip": 1.0, "seed": 0, "passes_min": 2, "passes_max": 4, "rank": 4, "alpha": 8.0, "log_every": 100, "parts": list(parts)}, tmp_path)
        inkling_lora.save_adapter(tmp_path / "part.pt", model, {"rank": 4, "alpha": 8.0, "parts": list(parts)})
        fresh = copy.deepcopy(base)
        inkling_lora.load_adapter(fresh, tmp_path / "part.pt")
        with torch.no_grad():
            assert torch.allclose(fresh(input_ids=ids).logits, model(input_ids=ids).logits, atol=1e-6)
    with pytest.raises(ValueError, match="parts must be taken from"):
        inkling_lora.attach(copy.deepcopy(base), rank=4, alpha=8.0, parts=("experts",))
