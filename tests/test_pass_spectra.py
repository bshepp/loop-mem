"""Spectra at the operating points of a run and of the product of its maps, on a small loop with exact dense answers."""

import numpy as np
import torch

from loopmem.jacobian import passes
from loopmem.jacobian.dense import dense_jacobian, spectrum
from loopmem.loop import PassLoop

DIM, POSITIONS = 8, 4
CFG = {"k": 3, "ncv": 7, "tol": 1e-12, "maxiter": 2000, "singular_k": 2, "positions": ["last", 1], "full_sequence_max_tokens": 8}


class SmallLoop(PassLoop):
    """A nonlinear pass map with coupling between positions: every position also reads the mean over positions."""

    first_pass = 1

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.own = 0.9 * torch.randn(DIM, DIM, generator=g, dtype=torch.float64)
        self.shared = 0.5 * torch.randn(DIM, DIM, generator=g, dtype=torch.float64)
        self.bias = torch.randn(POSITIONS, DIM, generator=g, dtype=torch.float64)
        self.start = torch.randn(1, POSITIONS, DIM, generator=g, dtype=torch.float64)

    def step(self, state: torch.Tensor) -> torch.Tensor:
        return torch.tanh(state @ self.own + state.mean(dim=1, keepdim=True) @ self.shared + self.bias)


def moduli(entry: dict) -> np.ndarray:
    return np.abs(np.array(entry["real"]) + 1j * np.array(entry["imag"]))


def test_spectra_at_every_operating_point_agree_with_dense_matrices():
    loop = SmallLoop()
    states = loop.run(3)
    out = passes.pass_spectra(loop, states, CFG, seed=0)
    assert set(out["operating_points"]) == {"S1", "S2"} and out["positions"] == [POSITIONS - 1, 1]
    for k, name in ((1, "S1"), (2, "S2")):
        point = out["operating_points"][name]
        assert point["reads"] == f"pass {k + 1}"
        for position in (POSITIONS - 1, 1):
            entry = point["one_position"][str(position)]
            dense = dense_jacobian(loop.position_map(states[k - 1], position), states[k - 1, 0, position].clone())
            assert entry["dim"] == DIM and entry["converged"] and entry["n_returned"] == CFG["k"]
            np.testing.assert_allclose(moduli(entry), np.abs(spectrum(dense))[: CFG["k"]], rtol=1e-8)
            np.testing.assert_allclose(entry["singular_values"], torch.linalg.svdvals(dense)[: CFG["singular_k"]].numpy(), rtol=1e-8)
        full = point["full_sequence"]
        dense = dense_jacobian(loop.step, states[k - 1])
        assert full["dim"] == POSITIONS * DIM
        np.testing.assert_allclose(moduli(full), np.abs(spectrum(dense))[: CFG["k"]], rtol=1e-8)
        np.testing.assert_allclose(full["singular_values"], torch.linalg.svdvals(dense)[: CFG["singular_k"]].numpy(), rtol=1e-8)


def test_the_product_of_all_passes_has_the_singular_values_of_the_product_of_the_jacobians():
    loop = SmallLoop()
    states = loop.run(4)
    out = passes.pass_spectra(loop, states, CFG, seed=0)["product_of_all_passes"]
    dense = [dense_jacobian(loop.step, states[index]) for index in range(3)]
    np.testing.assert_allclose(out["full_sequence"]["singular_values"], torch.linalg.svdvals(dense[2] @ dense[1] @ dense[0])[:2].numpy(), rtol=1e-8)
    assert out["full_sequence"]["from"] == "S1" and out["full_sequence"]["to"] == "S4"
    position = 1
    one = [dense_jacobian(loop.position_map(states[index], position), states[index, 0, position].clone()) for index in range(3)]
    np.testing.assert_allclose(out["one_position"][str(position)]["singular_values"], torch.linalg.svdvals(one[2] @ one[1] @ one[0])[:2].numpy(), rtol=1e-8)
    assert "real" not in out["full_sequence"]  # a product of maps between different points has no eigenvalues worth reporting


def test_the_chain_through_one_position_reproduces_the_run():
    loop = SmallLoop()
    states = loop.run(3)
    chain = passes.position_chain(loop, states, 2)
    torch.testing.assert_close(chain(states[0, 0, 2].clone()), states[2, 0, 2], rtol=0, atol=1e-14)
    torch.testing.assert_close(passes.full_chain(loop, 2)(states[0]), states[2], rtol=0, atol=1e-14)


def test_long_prompts_get_no_whole_sequence_spectrum():
    loop = SmallLoop()
    states = loop.run(3)
    out = passes.pass_spectra(loop, states, dict(CFG, full_sequence_max_tokens=POSITIONS - 1, positions=["last"]), seed=0)
    assert "full_sequence" not in out["operating_points"]["S1"] and "full_sequence" not in out["product_of_all_passes"]
    assert list(out["operating_points"]["S1"]["one_position"]) == [str(POSITIONS - 1)]


def test_a_conjugate_pair_at_the_cut_does_not_displace_the_last_eigenvalue_kept():
    # a real eigenvalue, then two conjugate pairs: asking ARPACK for exactly 2 or 4 would cut a pair
    blocks = [torch.tensor([[1.3]]), torch.tensor([[0.0, 1.1], [-1.1, 0.0]]), torch.tensor([[0.0, 0.9], [-0.9, 0.0]]), 0.5 * torch.eye(5)]
    matrix = torch.block_diag(*blocks).double()
    g = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(torch.randn(10, 10, generator=g, dtype=torch.float64))[0]
    matrix = basis @ matrix @ basis.T
    op = passes.jacobian_operator(lambda v: matrix @ v, torch.zeros(10, dtype=torch.float64))
    for k, expected in ((2, [1.3, 1.1]), (3, [1.3, 1.1, 1.1]), (4, [1.3, 1.1, 1.1, 0.9])):
        np.testing.assert_allclose(moduli(passes.arnoldi(op, k=k, ncv=8, tol=1e-12, maxiter=2000, seed=0)), expected, rtol=1e-6)


def test_a_run_that_does_not_converge_is_recorded_as_such():
    loop = SmallLoop()
    states = loop.run(2)
    op = passes.jacobian_operator(loop.step, states[0])
    result = passes.arnoldi(op, k=3, ncv=5, tol=1e-14, maxiter=1, seed=0)
    assert result["converged"] is False and result["n_returned"] <= 3 and result["dim"] == POSITIONS * DIM
