"""A protected register and an explicit carry on a tiny random model of Inkling's architecture."""

import copy
import json

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_induce, inkling_lora  # noqa: E402
from loopmem.runs import inkling_finetune as ft  # noqa: E402

HIDDEN = 64


@pytest.fixture(scope="module")
def base():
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


def prompts(n: int, seed: int = 1) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    return [{"id": f"p{i:02d}", "category": "c", "input_ids": torch.randint(2, 120, (int(torch.randint(6, 15, (1,), generator=g)),), generator=g).tolist()} for i in range(n)]


def test_the_plain_variant_is_the_library_and_only_the_loop_uses_the_register(base):
    ids = torch.tensor([prompts(1)[0]["input_ids"]])
    r = 4
    with torch.no_grad():
        loop = inkling_induce.bind(base, ids)
        states = inkling_induce.run(loop, 3)
        assert torch.allclose(inkling_induce.readout(loop, states[-1]), base(input_ids=ids).logits, atol=1e-5)  # no register, no carry: the model
        hooked = inkling_induce.bind(base, ids, register=r)
        assert hooked.prelude_output[..., HIDDEN - r :].abs().max() == 0 and hooked.blocks_before_core[..., HIDDEN - r :].abs().max() == 0
        states = inkling_induce.run(hooked, 3)
        basis = inkling_induce.register_basis(HIDDEN, r)
        assert basis.shape == (2 * r, 2 * HIDDEN) and torch.allclose(basis @ basis.T, torch.eye(2 * r))
        assert (states[1] @ basis.T).abs().max() > 1e-4  # the loop writes it
        moved = states[1] + torch.randn(states[1].shape[:-1] + (2 * r,), generator=torch.Generator().manual_seed(2)) @ basis
        assert torch.equal(inkling_induce.readout(hooked, moved, r), inkling_induce.readout(hooked, states[1], r))  # the output layers do not read it
        assert (hooked.step(moved) - hooked.step(states[1])).abs().max() > 1e-5  # the next pass does
        assert not torch.allclose(inkling_induce.readout(hooked, states[2], r), base(input_ids=ids).logits, atol=1e-4)  # and it is not the plain model
    with pytest.raises(ValueError, match="register"):
        inkling_induce.visible(HIDDEN, HIDDEN, torch.zeros(1))


def test_training_through_the_driver_gives_the_library_gradients_and_a_closed_carry_changes_nothing(base):
    batch = prompts(3, seed=6)
    ids, targets = ft.collate(batch, torch.device("cpu"))

    def gradients(through_driver: bool, carry: bool = False):
        model = copy.deepcopy(base)
        inkling_lora.attach(model, rank=4, alpha=8.0, seed=1)
        gate = inkling_induce.attach_carry(model) if carry else None
        if gate is not None:
            with torch.no_grad():
                gate.up.bias.fill_(-60.0)  # closed
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, inkling_lora.LoRALinear):
                    module.lora_b.normal_(std=0.05, generator=torch.Generator().manual_seed(2))
        if through_driver:
            loop = inkling_induce.bind(model, ids)
            logits = inkling_induce.readout(loop, inkling_induce.run(loop, 3, gate)[-1])
        else:
            logits = model(input_ids=ids).logits
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=ft.IGNORE).backward()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and not n.startswith("carry_gate.")}, logits.detach()

    (library, a), (driver, b), (closed, c) = gradients(False), gradients(True), gradients(True, carry=True)
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(a, c, atol=1e-5)
    assert set(library) == set(driver) == set(closed)
    for name in library:
        assert torch.allclose(library[name], driver[name], atol=1e-6, rtol=1e-3), name
        assert torch.allclose(library[name], closed[name], atol=1e-6, rtol=1e-3), name


@pytest.mark.parametrize("variant", ["register", "carry"])
def test_a_run_with_a_register_or_a_carry_from_a_config(base, tmp_path, monkeypatch, variant):
    import yaml

    class Numbers:
        def encode(self, text, add_special_tokens=True):
            return [int(word) for word in text.split()]

    rows = prompts(14)
    (tmp_path / "prompts.jsonl").write_text("\n".join(json.dumps({"id": p["id"], "category": p["category"], "text": " ".join(map(str, p["input_ids"]))}) for p in rows) + "\n", encoding="utf-8")
    (tmp_path / "train.json").write_text(json.dumps([p["id"] for p in rows[:10]]), encoding="utf-8")
    (tmp_path / "eval.json").write_text(json.dumps([p["id"] for p in rows[10:]]), encoding="utf-8")
    out = tmp_path / "out"
    extra = {"register": 4} if variant == "register" else {"carry": True}
    cfg = {
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3}, "prompts": {"file": str(tmp_path / "prompts.jsonl")},
        "train": {"ids_file": str(tmp_path / "train.json"), "max_tokens": 10, "tokens_per_batch": 40, "steps": 4, "lr": 1e-3, "warmup": 2, "grad_clip": 1.0, "seed": 0,
                  "passes_min": 1, "passes_max": 4, "rank": 4, "alpha": 8.0, "gradient_checkpointing": True, **extra},
        "eval": {"ids_file": str(tmp_path / "eval.json"), "max_tokens": 12, "passes": 5, "coordinate": 7, "curve_at": [0, 2], "curve_prompts": 3, "register_controls": 3},
    }  # fmt: skip
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    placed = copy.deepcopy(base)
    monkeypatch.setattr(ft, "load_model", lambda cfg: (placed, Numbers(), "tiny"))
    ft.main(str(tmp_path / "run.yaml"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["training"]["steps_skipped_for_memory"] == 0 and len(summary["next_token_loss_after"]) == 5
    fresh = copy.deepcopy(base)
    meta = inkling_lora.load_adapter(fresh, out / "adapter.pt")
    ids = torch.tensor([rows[11]["input_ids"][:12]])
    if variant == "register":
        assert summary["register"] == 4 and not summary["carry"] and meta["register"] == 4 and (out / "eval_before_with_register.json").exists()
        report = json.loads((out / "register.json").read_text(encoding="utf-8"))
        assert report["register"] == 4 and report["passes"] == 3 and len(report["variance_share_by_pass"]) == 3 and report["equal_share"] == pytest.approx(8 / 128)
        assert set(report["clearing"]) == {"1", "2"} and report["effect_of_clearing_after_the_last_pass"] == 0.0  # by construction
        for found in report["clearing"].values():
            assert found["register"] > 0 and found["controls"]["min"] <= found["controls"]["median"] <= found["controls"]["max"] and found["edit_size_over_median_control"] > 0
        block = report["jacobian_block_leading_modulus"]
        assert "error" not in block, block
        assert block["points"] == 2 and all(v > 0 for v in block["register"]) and len(block["controls"][0]) == 2
        assert summary["next_token_loss_before_with_register"] != summary["next_token_loss_before"]
        gate = None
    else:
        assert summary["carry"] and meta["carry"] and summary["trainable_parameters"]["carry_gate"] > 0 and set(summary["carry_gate_by_pass"]) == {"2", "3", "4", "5"}
        gate = fresh.carry_gate
    # the saved adapter, run the way it was trained, is the model that was evaluated
    with torch.no_grad():
        a = inkling_induce.bind(fresh, ids, meta["register"])
        b = inkling_induce.bind(placed, ids, meta["register"])
        mine = inkling_induce.readout(a, inkling_induce.run(a, 4, gate)[-1], meta["register"])
        theirs = inkling_induce.readout(b, inkling_induce.run(b, 4, getattr(placed, "carry_gate", None))[-1], meta["register"])
    assert torch.allclose(mine, theirs, atol=1e-5)
