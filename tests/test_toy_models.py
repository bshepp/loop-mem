"""Toy looped architectures (Phase 1): the loop each one implements is checked against a hand-written driver."""

import pytest
import torch

from loopmem.toy.models import ToyConfig, build_model
from loopmem.toy.tasks import ParityTask, PointerTask


def config(arch: str, task=None, **overrides) -> ToyConfig:
    task = task or PointerTask(n_nodes=6, max_hops=3, n_queries=2)
    values = dict(
        arch=arch,
        field_sizes=task.field_sizes,
        n_classes=task.n_classes,
        seq_len=task.seq_len,
        local_attention=task.local_attention,
        d_model=32,
        n_heads=2,
    )
    values.update(overrides)
    return ToyConfig(**values)


def fields_for(task=None, batch: int = 3, seed: int = 0) -> torch.Tensor:
    task = task or PointerTask(n_nodes=6, max_hops=3, n_queries=2)
    return task.sample(batch, torch.Generator().manual_seed(seed)).fields


def model_for(arch: str, task=None, **overrides):
    torch.manual_seed(0)
    return build_model(config(arch, task, **overrides)).double().eval()


# --- T-iter: state iterated through a tied core with the prelude output re-injected ------------------------------


def test_iter_forward_is_the_documented_loop():
    model, fields = model_for("iter"), fields_for()
    out = model(fields, n_passes=5, seed=3)
    e = model.encode(fields)
    x = model.initial_state(e, seed=3)
    states = [x]
    for _ in range(5):
        x = model.step(x, e)
        states.append(x)
    assert torch.equal(out.logits, model.readout(x, e))
    assert out.states.shape == (6, 3, 8, 32)
    assert torch.equal(out.states, torch.stack(states))


def test_iter_initial_state_is_seeded_noise():
    model, fields = model_for("iter"), fields_for()
    a, b, c = (model(fields, n_passes=2, seed=s).logits for s in (0, 0, 1))
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)


def test_iter_states_after_a_pass_have_unit_rms():
    model, fields = model_for("iter"), fields_for()
    states = model(fields, n_passes=3, seed=0).states
    rms = states[1:].pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-6)


# --- T-msg: every pass restarts from the prelude output and reads a message from the previous pass ----------------


def test_msg_forward_is_the_documented_loop():
    model, fields = model_for("msg"), fields_for()
    out = model(fields, n_passes=4)
    b1 = model.encode(fields)
    s = model.first_pass(b1)
    states = [s]
    for _ in range(3):
        s = model.step(s, b1)
        states.append(s)
    assert torch.equal(out.logits, model.readout(s, b1))
    assert out.states.shape == (4, 3, 8, 64)  # the state is the pair of block sums, side by side
    assert torch.equal(out.states, torch.stack(states))


def test_msg_first_pass_uses_no_message_and_no_gate():
    model, fields = model_for("msg"), fields_for()
    one, two = model(fields, n_passes=1).logits, model(fields, n_passes=2).logits
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(("readers", "gates")):
                p.add_(torch.randn_like(p))
    assert torch.equal(model(fields, n_passes=1).logits, one)
    assert not torch.allclose(model(fields, n_passes=2).logits, two)


def test_msg_state_is_the_two_block_sums_and_the_coda_reads_only_the_last_pass():
    model, fields = model_for("msg"), fields_for()
    b1 = model.encode(fields)
    states = model(fields, n_passes=3).states
    # decoding the state of pass k is exactly running the model with k passes
    for k in (1, 2, 3):
        assert torch.equal(model.readout(states[k - 1], b1), model(fields, n_passes=k).logits)
    # a later pass sees an earlier one only through its state: feeding pass 3 the state of pass 1 repeats pass 2
    assert torch.equal(model.step(states[0], b1), states[1])


def test_msg_reader_weights_are_exposed_and_sum_to_one():
    model, fields = model_for("msg"), fields_for()
    b1 = model.encode(fields)
    s1 = model.first_pass(b1)
    _, info = model.step(s1, b1, return_info=True)
    beta = info["beta"]  # [core layers, batch, positions, 2]: weight each layer's reader puts on block 2 and block 3
    assert beta.shape == (2, 3, 8, 2)
    assert torch.allclose(beta.sum(-1), torch.ones(2, 3, 8, dtype=beta.dtype))


# --- untied baseline ---------------------------------------------------------------------------------------------


def test_untied_has_distinct_layers_and_reports_pseudo_pass_states():
    model, fields = model_for("untied", untied_passes=3), fields_for()
    out = model(fields)
    assert out.logits.shape == (3, 8, 6)
    assert out.states.shape == (4, 3, 8, 32)  # after the prelude and after each group of core-sized layers
    assert len(model.layers) == 1 + 3 * 2 + 1
    assert len({id(layer) for layer in model.layers}) == len(model.layers)


def test_tied_models_have_fewer_parameters_than_the_untied_baseline():
    counts = {arch: sum(p.numel() for p in model_for(arch, untied_passes=6).parameters()) for arch in ("iter", "msg", "untied")}
    assert counts["iter"] < counts["untied"] and counts["msg"] < counts["untied"]


# --- attention structure, for every architecture ------------------------------------------------------------------


def run_kwargs(arch: str, n_passes: int) -> dict:
    """Arguments that make two forwards comparable: a pass count, and for ``iter`` the same initial noise."""
    return {"untied": {}, "msg": {"n_passes": n_passes}, "iter": {"n_passes": n_passes, "seed": 0}}[arch]


@pytest.mark.parametrize("arch", ["iter", "msg", "untied"])
def test_no_position_sees_a_later_position(arch):
    model, fields = model_for(arch, untied_passes=3), fields_for()
    kwargs = run_kwargs(arch, 3)
    base = model(fields, **kwargs).logits
    changed = fields.clone()
    changed[:, 5] = fields.roll(1, dims=0)[:, 5]  # replace position 5 with another prompt's
    assert not torch.equal(changed, fields)
    out = model(changed, **kwargs).logits
    assert torch.equal(out[:, :5], base[:, :5])
    assert not torch.allclose(out[:, 5:], base[:, 5:])


@pytest.mark.parametrize("arch", ["iter", "msg", "untied"])
def test_local_attention_moves_information_one_position_per_attention_layer(arch):
    task = ParityTask(n_bits=12)
    model = model_for(arch, task, untied_passes=2)
    kwargs = run_kwargs(arch, 2)
    bits = torch.zeros(1, 12, dtype=torch.long)
    flipped = bits.clone()
    flipped[0, 0] = 1
    base = model(task.from_bits(bits).fields, **kwargs).logits
    out = model(task.from_bits(flipped).fields, **kwargs).logits
    reach = 1 + 2 * 2 + 1  # prelude + two passes of a two-layer core + coda: six attention layers
    assert not torch.allclose(out[0, : reach + 1], base[0, : reach + 1])
    assert torch.equal(out[0, reach + 1 :], base[0, reach + 1 :])


def test_models_run_in_float32_and_float64():
    fields = fields_for()
    for arch in ("iter", "msg"):
        torch.manual_seed(0)
        model = build_model(config(arch))
        assert model(fields, n_passes=2).logits.dtype == torch.float32
        assert model.double()(fields, n_passes=2).logits.dtype == torch.float64


@pytest.mark.parametrize("arch", ["iter", "msg", "untied"])
def test_without_outer_attention_only_the_core_moves_information_between_positions(arch):
    task = ParityTask(n_bits=12)
    model = model_for(arch, task, untied_passes=2, outer_attention=False)
    kwargs = run_kwargs(arch, 2)
    bits = torch.zeros(1, 12, dtype=torch.long)
    flipped = bits.clone()
    flipped[0, 0] = 1
    base = model(task.from_bits(bits).fields, **kwargs).logits
    out = model(task.from_bits(flipped).fields, **kwargs).logits
    reach = 2 * 2  # two passes of a two-layer core; prelude and coda have no attention
    assert not torch.allclose(out[0, : reach + 1], base[0, : reach + 1])
    assert torch.equal(out[0, reach + 1 :], base[0, reach + 1 :])


@pytest.mark.parametrize("arch", ["iter", "msg", "untied"])
def test_core_attention_can_be_limited_to_the_last_layer_of_each_pass(arch):
    task = ParityTask(n_bits=12)
    model = model_for(arch, task, untied_passes=3, outer_attention=False, core_attention="last")
    kwargs = run_kwargs(arch, 3)
    bits = torch.zeros(1, 12, dtype=torch.long)
    flipped = bits.clone()
    flipped[0, 0] = 1
    base = model(task.from_bits(bits).fields, **kwargs).logits
    out = model(task.from_bits(flipped).fields, **kwargs).logits
    reach = 3  # three passes, one attention layer each
    assert not torch.allclose(out[0, : reach + 1], base[0, : reach + 1])
    assert torch.equal(out[0, reach + 1 :], base[0, reach + 1 :])
