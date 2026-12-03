"""The Phase 5 mechanisms in the toy models: the protected register, the explicit carry, and fine-tuning the loop."""

import dataclasses

import pytest
import torch

from loopmem.toy.loops import bind
from loopmem.toy.models import CarryGate, ToyConfig, build_model, loop_parameters, register_basis
from loopmem.toy.train import TrainSpec, load_checkpoint, save_checkpoint, start_from, train, trainable_parameters

BASE = dict(field_sizes=(6, 6, 6, 3), n_classes=5, seq_len=7, d_model=16, n_heads=2, core_attention="last")
ARGS = {"n_nodes": 5, "max_hops": 2, "n_queries": 2}


def model_of(arch: str, seed: int = 0, **extra):
    torch.manual_seed(seed)
    model = build_model(ToyConfig(arch=arch, **BASE, **extra)).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "readers" in name or "gates" in name:
                param.mul_(3.0)  # so that the message matters in an untrained model
    return model


def fields(batch: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.stack([torch.randint(0, size, (batch, BASE["seq_len"]), generator=g) for size in BASE["field_sizes"]], dim=-1)


@pytest.mark.parametrize("arch", ["msg", "iter"])
def test_only_the_loop_writes_and_reads_the_register(arch):
    r, d = 4, BASE["d_model"]
    model, plain = model_of(arch, register=r), model_of(arch)
    assert plain.visible.min() == 1 and model.visible[: d - r].min() == 1 and model.visible[d - r :].abs().max() == 0
    x = fields()
    with torch.no_grad():
        assert model.encode(x)[..., d - r :].abs().max() == 0  # the input layers leave it empty
        loop = bind(model, x)
        state = loop.run(3)[-1]
        basis = register_basis(model.cfg)
        assert basis.shape == ((2 * r, 2 * d) if arch == "msg" else (r, d)) and torch.allclose(basis @ basis.T, torch.eye(len(basis)))
        assert (state @ basis.T).abs().max() > 1e-3  # the loop has written it
        moved = state + torch.randn(state.shape[:-1] + (len(basis),), generator=torch.Generator().manual_seed(2)) @ basis
        assert torch.equal(loop.readout(moved), loop.readout(state))  # the output layers do not read it
        assert (loop.step(moved) - loop.step(state)).abs().max() > 1e-4  # the next pass does
        other = state + torch.randn(state.shape, generator=torch.Generator().manual_seed(3)) * (1 - basis.sum(0))
        assert (loop.readout(other) - loop.readout(state)).abs().max() > 1e-4  # the rest of the state is read
    assert register_basis(plain.cfg).shape[0] == 0
    with pytest.raises(ValueError, match="register"):
        build_model(ToyConfig(arch=arch, **BASE, register=d))
    with pytest.raises(ValueError, match="untied"):
        build_model(ToyConfig(arch="untied", **BASE, register=2))


@pytest.mark.parametrize("arch", ["msg", "iter"])
def test_the_carry_gate_merges_the_state_before_with_the_new_one(arch):
    carried, plain = model_of(arch, carry=True), model_of(arch)
    assert plain.carry_gate is None and isinstance(carried.carry_gate, CarryGate)
    start_from_plain = {k: v for k, v in plain.state_dict().items()}
    carried.load_state_dict(start_from_plain, strict=False)  # the same weights, plus a gate
    x = fields()
    with torch.no_grad():
        a, b = bind(carried, x), bind(plain, x)
        old = b.start
        new = plain._pass(b.context, old)[0] if arch == "msg" else plain._run(plain.core, plain.adapter(torch.cat([old, b.context], dim=-1)))
        g = torch.sigmoid(torch.tensor(-2.0))
        merged = g * old + (1 - g) * new  # at the start the gate is the same everywhere
        expected = merged if arch == "msg" else merged * torch.rsqrt(merged.pow(2).mean(-1, keepdim=True) + 1e-6)
        assert torch.allclose(a.step(a.start if arch == "msg" else old), expected, atol=1e-5)
        if arch == "msg":
            assert torch.equal(a.start, b.start)  # the first pass has nothing to carry
            _, info = carried.step(old, b.context, return_info=True)
            assert info["carry"].shape == old.shape and torch.allclose(info["carry"], g.expand_as(old))
        carried.carry_gate.up.bias.fill_(-60.0)  # closed: the model without a carry
        assert torch.allclose(carried.step(old, b.context), plain.step(old, b.context), atol=1e-6)


def test_fine_tuning_starts_from_a_checkpoint_and_can_update_the_loop_alone(tmp_path):
    spec = TrainSpec(id="ptr-msg-fixed-s0", task="ptr", arch="msg", variant="fixed", seed=0, task_args=ARGS, model_args={"d_model": 16, "n_heads": 2, "core_attention": "last"}, n_fixed=2, n_min=1, n_max=3, steps=3, batch_size=8, warmup=1)
    model, history = train(spec, log=lambda _: None)
    save_checkpoint(tmp_path / "base.pt", model, spec, history)
    tuned_spec = dataclasses.replace(spec, id="tuned", variant="sampled", steps=4, init_from=str(tmp_path / "base.pt"), trainable="loop", model_args={**spec.model_args, "register": 4, "carry": True})
    tuned, _ = train(tuned_spec, log=lambda _: None)
    before, after = model.state_dict(), tuned.state_dict()
    loop = set(loop_parameters(tuned))
    assert {name.split(".")[0] for name in loop} == {"core", "readers", "gates", "carry_gate"}
    moved = {name for name, value in before.items() if not torch.equal(value, after[name])}
    assert moved <= loop and {"core.1.attn.qkv.weight", "core.0.mlp.0.weight", "readers", "gates.0.project.weight"} <= moved  # nothing outside the loop has moved
    assert any(name.startswith("carry_gate.") for name in after) and tuned.cfg.register == 4
    save_checkpoint(tmp_path / "tuned.pt", tuned, tuned_spec, [])
    again, read = load_checkpoint(tmp_path / "tuned.pt")
    assert read.init_from.endswith("base.pt") and read.trainable == "loop" and again.cfg.carry and again.cfg.register == 4
    # an old checkpoint must fit: a model with a gate cannot be loaded into one without
    with pytest.raises(ValueError, match="does not fit"):
        start_from(build_model(spec.model_config()), tmp_path / "tuned.pt")
    with pytest.raises(ValueError, match="unknown trainable"):
        trainable_parameters(model, "coda")
    assert len(trainable_parameters(build_model(spec.model_config()), "all")) == len(list(model.parameters()))
    assert set(loop_parameters(model_of("iter", carry=True))) >= {"adapter.weight", "carry_gate.up.bias"}
