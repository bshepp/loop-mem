"""The common loop interface over both toy architectures: trajectories, edits between passes, per-position maps."""

import pytest
import torch

from loopmem.toy.loops import bind
from loopmem.toy.models import ToyConfig, build_model
from loopmem.toy.tasks import PointerTask

TASK = PointerTask(n_nodes=6, max_hops=3, n_queries=2)


def model_for(arch: str):
    torch.manual_seed(0)
    cfg = ToyConfig(arch=arch, field_sizes=TASK.field_sizes, n_classes=TASK.n_classes, seq_len=TASK.seq_len, d_model=32, n_heads=2)
    return build_model(cfg).double().eval()


def fields(seed: int = 0, batch: int = 3) -> torch.Tensor:
    return TASK.sample(batch, torch.Generator().manual_seed(seed)).fields


@pytest.mark.parametrize("arch", ["iter", "msg"])
def test_run_returns_the_models_own_states_indexed_by_pass(arch):
    model, f = model_for(arch), fields()
    loop = bind(model, f, seed=5)
    out = model(f, n_passes=4, seed=5) if arch == "iter" else model(f, n_passes=4)
    states = loop.run(4)
    assert torch.equal(states, out.states)
    assert loop.first_pass == (0 if arch == "iter" else 1)  # iter has a state before pass 1; msg does not
    assert states.shape[0] == 4 - loop.first_pass + 1
    assert torch.equal(loop.state_after(states, 4), states[-1])
    assert torch.equal(loop.readout(states[-1]), out.logits)


@pytest.mark.parametrize("arch", ["iter", "msg"])
def test_an_edit_changes_what_the_next_pass_reads_not_the_recorded_state(arch):
    model, f = model_for(arch), fields()
    loop = bind(model, f, seed=5)
    clean = loop.run(4)
    edited = loop.run(4, edits={2: lambda s: torch.zeros_like(s)})
    k = 2 - loop.first_pass
    assert torch.equal(edited[: k + 1], clean[: k + 1])  # passes up to 2 untouched, including the recorded state 2
    assert not torch.allclose(edited[k + 1], clean[k + 1])
    assert torch.equal(edited[k + 1], loop.step(torch.zeros_like(clean[k])))


@pytest.mark.parametrize("arch", ["iter", "msg"])
def test_an_identity_edit_changes_nothing(arch):
    loop = bind(model_for(arch), fields(), seed=5)
    assert torch.equal(loop.run(3, edits={1: lambda s: s, 2: lambda s: s.clone()}), loop.run(3))


@pytest.mark.parametrize("arch", ["iter", "msg"])
def test_position_map_moves_one_position_and_freezes_the_rest(arch):
    model, f = model_for(arch), fields(batch=1)
    loop = bind(model, f, seed=5)
    state = loop.run(2)[-1]
    f_pos = loop.position_map(state, position=6)
    here = state[0, 6]
    assert torch.allclose(f_pos(here), loop.step(state)[0, 6], atol=1e-12)
    moved = here + 0.1 * torch.ones_like(here)
    full = state.clone()
    full[0, 6] = moved
    assert torch.allclose(f_pos(moved), loop.step(full)[0, 6], atol=1e-12)
    assert f_pos(here).shape == here.shape


def test_binding_follows_the_models_dtype_and_takes_an_explicit_start():
    model, f = model_for("iter"), fields()
    loop = bind(model, f, seed=1)
    other = bind(model, f, start=loop.start + 1e-3)
    assert not torch.equal(other.run(2), loop.run(2))
    assert loop.start.dtype == torch.float64
