"""Jacobian spectra of a loop's pass maps at the operating points of one run (plan revision, Phase 3 step 6).

For a run with states ``S_first..S_n`` the maps are ``G_k: S_k -> S_{k+1}``, pass k+1 reading the state of pass k.
At a shipped pass count of 3 there are two of them, at the operating points ``S_1`` and ``S_2``. Neither point is a
fixed point, so the eigenvalues of one map describe that map only, not what happens when it is applied again. What
the loop as run does to a small change of its first state is given by the product of the maps; its leading singular
values are the finite-time growth.

Two versions of every map, as the brief asks: one position with every other position held at its value in the run,
and the whole sequence (short prompts only: the dimension is positions times the state size).

Routing is discrete. A Jacobian-vector product differentiates the map with the expert selection held at the one the
operating point produces, which is the derivative of the piece of the map the run is on; how often a finite change
flips a selection is a separate measurement.

Eigenvalues by implicitly restarted Arnoldi, singular values by Lanczos on the normal operator (both ARPACK through
SciPy), driven by forward- and reverse-mode products; nothing is materialised.
"""

import time
from collections.abc import Callable

import numpy as np
import torch
from scipy.sparse.linalg import ArpackNoConvergence, eigs, svds

from loopmem.jacobian.operator import jacobian_operator
from loopmem.loop import PassLoop

Map = Callable[[torch.Tensor], torch.Tensor]


def arnoldi(op, k: int, ncv: int | None = None, tol: float = 0.0, maxiter: int | None = None, seed: int = 0, vectors: bool = False) -> dict:
    """The ``k`` leading eigenvalues, largest modulus first. A run that does not converge is recorded as such, with
    whatever eigenvalues ARPACK returns. With ``vectors``, the result also has their eigenvectors under ``vectors``
    (complex, ``[kept, dim]``, unit length), which is not something to write to json.

    ARPACK is asked for one eigenvalue more than wanted and the extra one is dropped: it keeps complex-conjugate
    pairs together, so when a pair straddles the cut the last eigenvalue it returns can be one from further down the
    spectrum. With one to spare, the ``k`` kept are the true leading ones.
    """
    n = op.shape[1]
    asked = k + 1 if k + 1 < n - 1 else k
    if ncv is not None:
        ncv = min(max(ncv, asked + 2), n)
    v0 = np.random.default_rng(seed).standard_normal(n)
    found = None
    try:
        result = eigs(op, k=asked, which="LM", v0=v0, ncv=ncv, tol=tol, maxiter=maxiter, return_eigenvectors=vectors)
        values, found, converged = (*result, True) if vectors else (result, None, True)
    except ArpackNoConvergence as exc:
        values, found, converged = exc.eigenvalues, exc.eigenvectors if vectors else None, False
    order = np.argsort(-np.abs(values), kind="stable")[:k]
    values = values[order]
    out = {"dim": int(op.shape[1]), "converged": converged, "n_returned": int(len(values)), "real": values.real.tolist(), "imag": values.imag.tolist()}
    if vectors:
        out["vectors"] = found[:, order].T if len(values) else np.zeros((0, n), dtype=complex)
    return out


def singular_values(op, k: int, tol: float = 0.0, seed: int = 0, ncv: int | None = None, maxiter: int | None = None) -> list[float]:
    """The ``k`` largest singular values, largest first; an empty list if ARPACK does not converge or ``k`` is 0."""
    if k == 0:
        return []
    v0 = np.random.default_rng(seed).standard_normal(min(op.shape))
    try:
        values = svds(op, k=k, which="LM", v0=v0, tol=tol, ncv=ncv, maxiter=maxiter, return_singular_vectors=False)
    except ArpackNoConvergence:
        return []
    return np.sort(values)[::-1].tolist()


def home_positions(vectors: np.ndarray, n_positions: int, share: float = 0.02) -> list[int]:
    """For eigenvectors of the whole-sequence map of a causal model, the position each one belongs to.

    A position's next state does not depend on later positions, so the Jacobian of the whole-sequence map is block
    lower triangular: its eigenvalues are those of the one-position maps, and an eigenvector of an eigenvalue of
    the block of position p is zero before p, with an eigenvector of that block as its part at p. The position is
    taken as the first one that holds at least ``share`` of the vector's length; before it Arnoldi leaves rounding
    of the size of its tolerance. ``vectors`` is ``[n, positions * state size]``, positions outermost.
    """
    blocks = np.linalg.norm(vectors.reshape(len(vectors), n_positions, -1), axis=-1)
    blocks = blocks / np.linalg.norm(blocks, axis=-1, keepdims=True)
    return [int(np.argmax(row >= share)) for row in blocks]


def position_chain(loop: PassLoop, states: torch.Tensor, position: int, row: int = 0) -> Map:
    """All the run's passes after the first state as a map of that state at one position: ``v`` is the first state
    there, every other position is held at its value in the run at every pass, and the result is the last state at
    that position. Its Jacobian is the product of the one-position Jacobians along the run."""
    maps = [loop.position_map(states[index], position, row) for index in range(states.shape[0] - 1)]

    def chain(v: torch.Tensor) -> torch.Tensor:
        for f in maps:
            v = f(v)
        return v

    return chain


def full_chain(loop: PassLoop, n_maps: int) -> Map:
    """``n_maps`` passes in a row as a map of the whole-sequence state."""

    def chain(state: torch.Tensor) -> torch.Tensor:
        for _ in range(n_maps):
            state = loop.step(state)
        return state

    return chain


def pass_spectra(loop: PassLoop, states: torch.Tensor, cfg: dict, seed: int = 0, vectors: bool = False) -> dict:
    """Spectra at every operating point of one prompt's run and singular values of the product of all its maps.

    ``states`` is what ``loop.run`` returned for a batch of one prompt. ``cfg``: ``k`` eigenvalues per map with
    ``ncv``, ``tol``, ``maxiter`` for Arnoldi; ``singular_k`` singular values (optionally ``singular_ncv`` and
    ``singular_maxiter``); ``positions`` (indices, or "last"); ``full_sequence_max_tokens``, above which the
    whole-sequence maps are skipped. With ``vectors``, the one-position entries also carry their eigenvectors (see
    ``arnoldi``), and with ``full_sequence_vectors`` in ``cfg`` the whole-sequence ones do too; the caller takes
    them out before writing the result. With ``singular_k`` of 0 no singular values are computed and the product of
    the passes, which has nothing else, is left out.
    """
    n_states, _, n_positions, _ = states.shape
    first = loop.first_pass
    positions = [n_positions - 1 if p == "last" else int(p) for p in cfg["positions"]]
    whole = n_positions <= cfg["full_sequence_max_tokens"]
    eig = {"k": cfg["k"], "ncv": cfg.get("ncv"), "tol": cfg.get("tol", 0.0), "maxiter": cfg.get("maxiter"), "seed": seed}

    def measure(f: Map, point: torch.Tensor, eigenvalues: bool, keep_vectors: bool = False) -> dict:
        t0 = time.time()
        op = jacobian_operator(f, point)
        entry = arnoldi(op, **eig, vectors=keep_vectors) if eigenvalues else {"dim": int(op.shape[1])}
        entry["singular_values"] = singular_values(
            op, cfg["singular_k"], tol=cfg.get("tol", 0.0), seed=seed, ncv=cfg.get("singular_ncv"), maxiter=cfg.get("singular_maxiter")
        )
        entry["seconds"] = round(time.time() - t0, 1)
        return entry

    out: dict = {"positions": positions, "operating_points": {}, "product_of_all_passes": {"one_position": {}}}
    for index in range(n_states - 1):
        k = first + index
        point: dict = {"reads": f"pass {k + 1}", "one_position": {}}
        for position in positions:
            point["one_position"][str(position)] = measure(loop.position_map(states[index], position), states[index, 0, position].clone(), True, vectors)
        if whole:
            point["full_sequence"] = measure(loop.step, states[index].clone(), True, vectors and bool(cfg.get("full_sequence_vectors")))
        out["operating_points"][f"S{k}"] = point
    if cfg["singular_k"] == 0:
        return out
    ends = {"from": f"S{first}", "to": f"S{first + n_states - 1}"}
    for position in positions:
        out["product_of_all_passes"]["one_position"][str(position)] = {**measure(position_chain(loop, states, position), states[0, 0, position].clone(), False), **ends}
    if whole:
        out["product_of_all_passes"]["full_sequence"] = {**measure(full_chain(loop, n_states - 1), states[0].clone(), False), **ends}
    return out
