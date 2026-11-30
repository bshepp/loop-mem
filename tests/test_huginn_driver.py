"""Step-by-step driver for Huginn's recurrence, checked against the model's own forward pass.

These tests run the *reviewed* Huginn model code (from the pinned snapshot in the local Hugging Face cache) on a tiny
randomly initialised instance, so they exercise the real code paths without needing the 14 GB of weights. They are
skipped when the snapshot is not present.
"""

import shutil

import pytest
import torch

from loopmem.hooks import huginn

pytestmark = pytest.mark.needs_huginn_code

import transformers  # noqa: E402

if int(transformers.__version__.split(".")[0]) != 4:
    pytest.skip("Huginn's model code targets transformers 4.x (the huginn environment)", allow_module_level=True)

if not (huginn.snapshot_dir() / "raven_modeling_minimal.py").exists():
    pytest.skip("Huginn code snapshot not in the local Hugging Face cache", allow_module_level=True)


@pytest.fixture(scope="module")
def tiny_model():
    config_cls, model_cls = huginn.load_code_classes(huginn.snapshot_dir())
    config = config_cls(
        n_embd=64,
        n_heads=4,
        n_layers=8,
        block_size=32,
        vocab_size=128,
        intermediate_size=96,
        mean_recurrence=4,
        n_layers_in_prelude=2,
        n_layers_in_recurrent_block=4,
        n_layers_in_coda=2,
    )
    torch.manual_seed(1234)
    model = model_cls(config).eval()
    # A freshly initialised model has unit norm gains, which makes several distinct code paths coincide
    # (for example ln_f of an already-normalised state is the identity). Trained weights do not; mimic that.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("weight") and param.ndim == 1:
                param.uniform_(0.5, 1.5)
    return model


@pytest.fixture()
def ids():
    return torch.tensor([[5, 9, 2, 7, 1, 3]])


def test_loading_refuses_code_that_differs_from_the_reviewed_files(tmp_path):
    tampered = tmp_path / "snapshot"
    shutil.copytree(huginn.snapshot_dir(), tampered, ignore=shutil.ignore_patterns("*.safetensors", "*.gif", "*.jpeg"))
    with open(tampered / "raven_modeling_minimal.py", "a", encoding="utf-8") as fh:
        fh.write("\n# one extra line\n")
    with pytest.raises(RuntimeError, match="does not match the reviewed"):
        huginn.load_code_classes(tampered)


def test_stepwise_driver_reproduces_the_models_own_forward_logits(tiny_model, ids):
    traj = huginn.run_trajectory(tiny_model, ids, num_steps=5, seed=0)
    with torch.no_grad():
        reference = tiny_model(ids, num_steps=5, input_states=traj.states[0]).logits
    torch.testing.assert_close(huginn.coda_logits(tiny_model, traj.states[-1]), reference, rtol=0, atol=1e-5)


def test_trajectory_holds_the_initial_state_and_one_state_per_step(tiny_model, ids):
    traj = huginn.run_trajectory(tiny_model, ids, num_steps=3, seed=0)
    assert traj.states.shape == (4, 1, 6, 64)
    assert torch.equal(traj.states[0], huginn.initial_state(tiny_model, traj.injected, seed=0))


def test_initial_state_is_seeded_truncated_noise_at_the_models_scale(tiny_model, ids):
    injected = huginn.embed(tiny_model, ids)
    a = huginn.initial_state(tiny_model, injected, seed=0)
    b = huginn.initial_state(tiny_model, injected, seed=0)
    c = huginn.initial_state(tiny_model, injected, seed=1)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    # std sqrt(2/5) = 0.6325 before truncation at 3 sigma = 1.897
    assert a.abs().max().item() <= 1.8975
    assert 0.5 < a.std().item() < 0.75


def test_core_step_propagates_tangents(tiny_model, ids):
    # Guards against the no_grad trap: a Jacobian through the recurrence must not be identically zero.
    injected = huginn.embed(tiny_model, ids)
    x = huginn.initial_state(tiny_model, injected, seed=0)
    v = torch.ones_like(x)
    _, tangent = torch.func.jvp(lambda s: huginn.core_step(tiny_model, s, injected, forward_ad=True), (x,), (v,))
    assert torch.linalg.vector_norm(tangent).item() > 1e-3


def test_forward_ad_step_computes_the_same_function_as_the_default_step(tiny_model, ids):
    # forward_ad swaps the attention kernel for one that supports forward-mode derivatives; the map must not change.
    injected = huginn.embed(tiny_model, ids)
    x = huginn.initial_state(tiny_model, injected, seed=0)
    with torch.no_grad():
        default = huginn.core_step(tiny_model, x, injected)
        differentiable = huginn.core_step(tiny_model, x, injected, forward_ad=True)
    torch.testing.assert_close(differentiable, default, rtol=0, atol=1e-5)


def test_forward_ad_tangent_matches_a_finite_difference(tiny_model, ids):
    injected = huginn.embed(tiny_model, ids)
    x = huginn.initial_state(tiny_model, injected, seed=0)
    v = torch.randn(x.shape, generator=torch.Generator().manual_seed(3))

    def step(state):
        return huginn.core_step(tiny_model, state, injected, forward_ad=True)

    _, tangent = torch.func.jvp(step, (x,), (v,))
    eps = 1e-2
    with torch.no_grad():
        finite_difference = (step(x + eps * v) - step(x - eps * v)) / (2 * eps)
    # float32 central difference: agreement to a few parts in a thousand of the tangent's size
    scale = torch.linalg.vector_norm(tangent).item()
    assert torch.linalg.vector_norm(tangent - finite_difference).item() < 2e-2 * scale


def test_models_latent_states_output_is_the_normalised_final_state_not_the_raw_one(tiny_model, ids):
    traj = huginn.run_trajectory(tiny_model, ids, num_steps=4, seed=0)
    with torch.no_grad():
        out = tiny_model(ids, num_steps=4, input_states=traj.states[0])
        normalised = tiny_model.transformer.ln_f(traj.states[-1])
    torch.testing.assert_close(out.latent_states, normalised, rtol=0, atol=1e-5)
    assert not torch.allclose(out.latent_states, traj.states[-1], atol=1e-3)


def test_logit_lens_skips_the_coda(tiny_model, ids):
    traj = huginn.run_trajectory(tiny_model, ids, num_steps=2, seed=0)
    with torch.no_grad():
        expected = tiny_model.lm_head(tiny_model.transformer.ln_f(traj.states[-1])).float()
    torch.testing.assert_close(huginn.logit_lens(tiny_model, traj.states[-1]), expected, rtol=0, atol=1e-6)
    assert not torch.allclose(huginn.logit_lens(tiny_model, traj.states[-1]), huginn.coda_logits(tiny_model, traj.states[-1]), atol=1e-3)


# --- the common loop interface ------------------------------------------------------------------------------------


def test_loop_interface_reproduces_the_stepwise_driver(tiny_model, ids):
    loop = huginn.bind(tiny_model, ids, seed=0)
    traj = huginn.run_trajectory(tiny_model, ids, num_steps=4, seed=0)
    assert loop.first_pass == 0
    states = loop.run(4)
    assert torch.equal(states, traj.states)
    assert torch.equal(loop.readout(states[-1]), huginn.coda_logits(tiny_model, traj.states[-1]))


def test_loop_interface_supports_edits_between_recurrences(tiny_model, ids):
    loop = huginn.bind(tiny_model, ids, seed=0)
    clean = loop.run(4)
    edited = loop.run(4, edits={2: lambda s: s * 0.5})
    assert torch.equal(edited[:3], clean[:3])
    assert not torch.allclose(edited[3], clean[3])
    assert torch.equal(edited[3], loop.step(clean[2] * 0.5))


def test_loop_position_map_freezes_the_other_positions(tiny_model, ids):
    loop = huginn.bind(tiny_model, ids, seed=0)
    state = loop.run(2)[-1]
    f = loop.position_map(state, position=4)
    torch.testing.assert_close(f(state[0, 4]), loop.step(state)[0, 4], rtol=0, atol=1e-5)
    moved = state.clone()
    moved[0, 4] += 0.1
    torch.testing.assert_close(f(moved[0, 4]), loop.step(moved)[0, 4], rtol=0, atol=1e-5)
