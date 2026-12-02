"""Jacobian-vector products of Inkling's pass map on a tiny random model.

The spectra built on these products are tested on a small exact loop (``test_pass_spectra.py``); here the products
themselves are checked on the real architecture. The library runs in float32 only (its routers and its expert
kernels refuse float64), so finite differences use a large step and the comparisons carry float32 tolerances.
"""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.hooks import inkling_loop  # noqa: E402
from loopmem.jacobian import passes  # noqa: E402
from loopmem.jacobian.dense import dense_jacobian, spectrum  # noqa: E402
from loopmem.jacobian.operator import jacobian_operator  # noqa: E402

HIDDEN, POSITIONS = 64, 6


@pytest.fixture(scope="module")
def run():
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
        loop = inkling_loop.bind(model, torch.tensor([[5, 9, 2, 7, 1, 3]]))
        states = loop.run(3)
    assert states.dtype == torch.float32
    with inkling_loop.reference_experts(model):  # the default expert kernel has no forward-mode derivative
        yield loop, states


def test_the_reference_expert_loop_gives_the_same_pass_and_is_switched_back(run):
    loop, states = run
    implementation = loop.model.config._experts_implementation
    assert implementation == "eager"
    with torch.no_grad():
        inside = loop.step(states[0])
    torch.testing.assert_close(inside, states[1], rtol=0, atol=1e-6)  # states[1] was computed with the default kernel
    loop.model.config._experts_implementation = "grouped_mm"
    with inkling_loop.reference_experts(loop.model):
        assert loop.model.config._experts_implementation == "eager"
    assert loop.model.config._experts_implementation == "grouped_mm"
    with pytest.raises(NotImplementedError):
        torch.func.jvp(loop.step, (states[0],), (torch.ones_like(states[0]),))  # why the switch is needed
    loop.model.config._experts_implementation = implementation


def test_the_jacobian_vector_product_of_a_pass_matches_finite_differences(run):
    loop, states = run
    op = jacobian_operator(loop.step, states[0])
    assert op.shape == (POSITIONS * 2 * HIDDEN, POSITIONS * 2 * HIDDEN)
    v = np.random.default_rng(0).standard_normal(op.shape[1])
    step = 1e-2 * float(states[0].norm()) / np.linalg.norm(v)
    direction = torch.from_numpy(v).reshape(states[0].shape).float()
    with torch.no_grad():
        difference = (loop.step(states[0] + step * direction) - loop.step(states[0] - step * direction)) / (2 * step)
    product = op.matvec(v)
    np.testing.assert_allclose(product, difference.reshape(-1).numpy(), rtol=0, atol=2e-2 * np.abs(product).max())
    u = np.random.default_rng(1).standard_normal(op.shape[0])
    assert u @ product == pytest.approx(op.rmatvec(u) @ v, rel=1e-3)  # the reverse-mode product is the transpose


def test_the_radial_direction_of_each_block_is_almost_unread(run):
    # the next pass reads each block sum RMS-normalised; only the small constant in the normalisation lets the scale through
    loop, states = run
    op = jacobian_operator(loop.step, states[0])
    radial = states[0].clone()
    radial[..., HIDDEN:] = 0  # block 2 of every position, scaled together
    random = torch.randn(states[0].shape, generator=torch.Generator().manual_seed(0))
    random = random * radial.norm() / random.norm()
    assert np.linalg.norm(op.matvec(radial.reshape(-1).numpy())) < 0.02 * np.linalg.norm(op.matvec(random.reshape(-1).numpy()))


def test_the_chain_through_one_position_is_the_product_of_the_one_position_maps(run):
    loop, states = run
    position = 2
    chain = passes.position_chain(loop, states, position)
    point = states[0, 0, position].clone()
    with torch.no_grad():
        torch.testing.assert_close(chain(point), states[2, 0, position], rtol=0, atol=1e-6)  # unperturbed: the run itself
    first = dense_jacobian(loop.position_map(states[0], position), point)
    second = dense_jacobian(loop.position_map(states[1], position), states[1, 0, position].clone())
    product = second @ first
    torch.testing.assert_close(dense_jacobian(chain, point), product, rtol=0, atol=1e-4 * float(product.abs().max()))


def test_arnoldi_on_one_position_agrees_with_the_dense_spectrum(run):
    loop, states = run
    position = 2
    f, point = loop.position_map(states[0], position), states[0, 0, position].clone()
    found = passes.arnoldi(jacobian_operator(f, point), k=4, ncv=30, tol=1e-4, maxiter=20, seed=0)
    assert found["converged"] and found["dim"] == 2 * HIDDEN and found["n_returned"] == 4
    moduli = np.abs(np.array(found["real"]) + 1j * np.array(found["imag"]))
    np.testing.assert_allclose(moduli, np.abs(spectrum(dense_jacobian(f, point)))[:4], rtol=2e-3)


def test_spectra_for_a_prompt_carry_the_counts_and_the_step_sizes(run):
    from loopmem.runs import inkling_jacobian

    loop, _ = run
    cfg = {
        "passes": 3,
        "seed": 0,
        "jacobian": {"k": 2, "ncv": 8, "tol": 1e-3, "maxiter": 3, "singular_k": 1, "singular_ncv": 4, "singular_maxiter": 3,
                     "positions": ["last"], "full_sequence_max_tokens": 0},
    }  # fmt: skip
    before = loop.model.config._experts_implementation
    record, directions = inkling_jacobian.spectra_for_prompt(loop.model, {"id": "p", "category": "test", "input_ids": [5, 9, 2, 7, 1, 3]}, cfg, near=0.05)
    assert directions == {} and "mode_checks" not in record  # only with a ``modes`` section
    assert loop.model.config._experts_implementation == before
    assert record["n_tokens"] == POSITIONS and set(record["operating_points"]) == {"S1", "S2"}
    entry = record["operating_points"]["S1"]["one_position"][str(POSITIONS - 1)]
    assert entry["dim"] == 2 * HIDDEN and "full_sequence" not in record["operating_points"]["S1"]
    if entry["real"]:
        assert set(entry["counts_among_returned"]) == {"spectral_radius", "above_1", "above_0.9", "complex_near_unit_circle", "real_near_plus_1"}
    assert len(record["relative_step_at_measured_positions"][str(POSITIONS - 1)]) == 2
    assert "one_position" in record["product_of_all_passes"]


def test_arnoldi_returns_the_eigenvectors_of_the_eigenvalues_it_keeps(run):
    loop, states = run
    position = 2
    f, point = loop.position_map(states[0], position), states[0, 0, position].clone()
    op = jacobian_operator(f, point)
    found = passes.arnoldi(op, k=3, ncv=30, tol=1e-5, maxiter=30, seed=0, vectors=True)
    assert found["vectors"].shape == (3, 2 * HIDDEN)
    values = np.array(found["real"]) + 1j * np.array(found["imag"])
    for value, vector in zip(values, found["vectors"]):
        image = op.matvec(vector.real) + 1j * op.matvec(vector.imag)
        np.testing.assert_allclose(image, value * vector, atol=2e-3 * abs(value))
    assert "vectors" not in passes.arnoldi(op, k=3, ncv=30, tol=1e-5, maxiter=30, seed=0)


def test_real_directions_take_one_member_of_each_pair():
    from loopmem.runs import inkling_jacobian

    a = np.array([1.0, 0, 0, 0]) + 1j * np.array([0, 2.0, 0, 0])
    values = np.array([0.5 + 0.5j, 0.5 - 0.5j, 0.4, 0.1 + 0.2j])
    vectors = np.stack([a, np.conj(a), np.array([0, 0, 3.0, 0]) + 0j, np.array([0, 0, 0, 1.0]) + 1j * np.array([1.0, 0, 0, 0])])
    found = inkling_jacobian.real_directions(values, vectors, n=2)
    assert [(d["eigenvalue"], d["part"]) for d in found] == [(0.5 + 0.5j, "real part"), (0.5 + 0.5j, "imaginary part"), (0.4 + 0j, "real part")]
    np.testing.assert_allclose([d["direction"] for d in found], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    assert len(inkling_jacobian.real_directions(values, vectors, n=3)) == 5 and inkling_jacobian.real_directions(values[:0], vectors[:0], n=2) == []


def test_mode_checks_set_the_response_to_a_finite_change_against_the_jacobian(run, tmp_path):
    from loopmem.runs import inkling_jacobian

    loop, _ = run
    cfg = {
        "passes": 3,
        "seed": 0,
        "jacobian": {"k": 3, "ncv": 30, "tol": 1e-5, "maxiter": 30, "singular_k": 1, "singular_ncv": 6, "singular_maxiter": 10,
                     "positions": [2], "full_sequence_max_tokens": 0},
        "modes": {"eigenvalues": 1, "sizes": [1e-3, 0.3]},
    }  # fmt: skip
    record, directions = inkling_jacobian.spectra_for_prompt(loop.model, {"id": "p", "category": "test", "input_ids": [5, 9, 2, 7, 1, 3]}, cfg, near=0.05)
    assert set(record["mode_checks"]) == {"S1", "S2"} and set(directions) == {"S1/position2", "S2/position2"}
    entry = record["operating_points"]["S1"]["one_position"]["2"]
    assert "vectors" not in entry and entry["n_returned"] == 3
    rows = record["mode_checks"]["S1"]["2"]
    assert 1 <= len(rows) <= 2 and directions["S1/position2"].shape == (len(rows), 2 * HIDDEN)  # one eigenvalue: one direction, or two for a pair
    np.testing.assert_allclose(np.linalg.norm(directions["S1/position2"], axis=1), 1.0, rtol=1e-5)
    for row in rows:
        assert row["modulus"] == pytest.approx(np.hypot(*row["eigenvalue"])) and set(row["by_size"]) == {1e-3, 0.3}
        small, large = row["by_size"][1e-3], row["by_size"][0.3]
        # a small change: the pass answers as the Jacobian says, on the experts it had
        assert small["relative_error"] < 0.05 and small["cosine"] > 0.99 and small["gain"] == pytest.approx(row["linear_gain"], rel=0.05)
        assert small["experts_changed"] == 0.0 and small["layers_with_a_changed_expert"] == 0
        assert large["relative_error"] > small["relative_error"]  # a change of 30% of the state is not small
        assert 0.0 <= large["experts_changed"] <= 1.0
    # for an eigenvector the Jacobian's gain along its real part is at most the eigenvalue's modulus over the part's share
    stored = __import__("json").loads(__import__("json").dumps(inkling_jacobian.to_jsonable(record)))
    text = inkling_jacobian.tables([stored], near=0.05)
    assert "## Single maps" in text and "## Product of all the passes" in text and "## Mode-wise check" in text
    assert "| p | S1 | 2 |" in text and "nan" not in text.lower()
    assert "## Mode-wise check" not in inkling_jacobian.tables([{k: v for k, v in stored.items() if k != "mode_checks"}], near=0.05)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_spectra_and_mode_checks_on_a_gpu_agree_with_the_cpu(run):
    """The same prompt from the same small model on the CPU and on a GPU: the leading eigenvalue, the leading
    singular value and the mode-wise check for a small change. Float32 on two devices agrees to rounding."""
    import copy

    from loopmem.runs import inkling_jacobian

    loop, _ = run
    cfg = {
        "passes": 3,
        "seed": 0,
        "jacobian": {"k": 3, "ncv": 30, "tol": 1e-5, "maxiter": 30, "singular_k": 1, "singular_ncv": 6, "singular_maxiter": 10,
                     "positions": [2], "full_sequence_max_tokens": 0},
        "modes": {"eigenvalues": 1, "sizes": [1e-3]},
    }  # fmt: skip
    prompt = {"id": "p", "category": "test", "input_ids": [5, 9, 2, 7, 1, 3]}
    on_gpu = copy.deepcopy(loop.model).to("cuda")
    cpu, cpu_directions = inkling_jacobian.spectra_for_prompt(loop.model, prompt, cfg, near=0.05)
    gpu, gpu_directions = inkling_jacobian.spectra_for_prompt(on_gpu, prompt, cfg, near=0.05)
    assert set(gpu_directions) == set(cpu_directions) == {"S1/position2", "S2/position2"}
    for point in ("S1", "S2"):
        a, b = cpu["operating_points"][point]["one_position"]["2"], gpu["operating_points"][point]["one_position"]["2"]
        assert a["converged"] and b["converged"]
        np.testing.assert_allclose(np.hypot(b["real"], b["imag"]), np.hypot(a["real"], a["imag"]), rtol=1e-3)
        np.testing.assert_allclose(b["singular_values"], a["singular_values"], rtol=1e-3)
        for x, y in zip(cpu["mode_checks"][point]["2"], gpu["mode_checks"][point]["2"]):
            assert y["linear_gain"] == pytest.approx(x["linear_gain"], rel=1e-2)
            assert y["by_size"][1e-3]["experts_changed"] == x["by_size"][1e-3]["experts_changed"] == 0.0
            assert y["by_size"][1e-3]["relative_error"] < 0.05
    np.testing.assert_allclose(gpu["relative_step_at_measured_positions"]["2"], cpu["relative_step_at_measured_positions"]["2"], rtol=1e-4)
    __import__("json").dumps(inkling_jacobian.to_jsonable(gpu))


def test_home_positions_of_a_block_triangular_matrix():
    rng = np.random.default_rng(0)
    size, n = 4, 3
    matrix = np.zeros((n * size, n * size))
    for i in range(n):
        for j in range(i + 1):
            matrix[i * size : (i + 1) * size, j * size : (j + 1) * size] = rng.standard_normal((size, size))
    values, vectors = np.linalg.eig(matrix)
    found = passes.home_positions(vectors.T, n)
    for value, position in zip(values, found):
        block = matrix[position * size : (position + 1) * size, position * size : (position + 1) * size]
        assert np.abs(np.linalg.eigvals(block) - value).min() < 1e-8  # the eigenvalue is one of that position's block
    assert sorted(found) == [0] * size + [1] * size + [2] * size


def test_whole_sequence_eigenvalues_are_placed_at_their_position_and_followed_there(run):
    from loopmem.runs import inkling_jacobian

    loop, states = run
    cfg = {
        "passes": 3,
        "seed": 0,
        "jacobian": {"k": 4, "ncv": 60, "tol": 1e-6, "maxiter": 60, "singular_k": 0, "positions": [],
                     "full_sequence_max_tokens": POSITIONS, "full_sequence_vectors": True},
        "modes": {"eigenvalues": 4, "sizes": [1e-3]},
    }  # fmt: skip
    record, directions = inkling_jacobian.spectra_for_prompt(loop.model, {"id": "p", "category": "test", "input_ids": [5, 9, 2, 7, 1, 3]}, cfg, near=0.05)
    assert record["operating_points"]["S1"]["one_position"] == {} and record["product_of_all_passes"] == {"one_position": {}}
    for index, name in enumerate(("S1", "S2")):
        whole = record["operating_points"][name]["full_sequence"]
        assert "vectors" not in whole and whole["converged"] and whole["singular_values"] == [] and len(whole["by_eigenvalue"]) == 4
        positions = set()
        for row in whole["by_eigenvalue"]:
            assert row["confirmed"] and row["residual_in_the_one_position_map"] < 1e-2 and 0 < row["share_of_the_vector_there"] <= 1
            position = row["position"]
            dense = spectrum(dense_jacobian(loop.position_map(states[index], position), states[index, 0, position].clone()))
            assert np.abs(dense - complex(*row["eigenvalue"])).min() < 2e-3 * row["modulus"]  # an eigenvalue of that position's own map
            positions.add(position)
        assert set(record["mode_checks"][name]) == {str(p) for p in positions}
        for position in positions:
            rows = record["mode_checks"][name][str(position)]
            assert directions[f"{name}/position{position}"].shape == (len(rows), 2 * HIDDEN)
            assert all(r["by_size"][1e-3]["relative_error"] < 0.05 for r in rows)
    stored = __import__("json").loads(__import__("json").dumps(inkling_jacobian.to_jsonable(record)))
    text = inkling_jacobian.tables([stored], near=0.05)
    assert "## Where the whole-sequence eigenvalues sit" in text and "## Product of all the passes" not in text and "nan" not in text.lower()
