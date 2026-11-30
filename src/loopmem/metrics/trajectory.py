"""Per-pass trajectory metrics (LOOPMEM.md section 5).

A trajectory is a tensor whose first axis is the pass index: ``states[k]`` is the state after pass ``k`` and
``states[0]`` is the state that enters the first pass. Further leading axes are batch axes (prompt, position, ...);
the last axis is the state dimension. All functions reduce over the last axis only.
"""

import torch
import torch.nn.functional as F

# PyTorch's cosine clamps each norm at 1e-8 by default, which silently shrinks the cosine of small vectors. Updates
# near convergence are small, so every cosine here uses a floor that only guards against exact zeros.
_EPS = 1e-30


def relative_step(states: torch.Tensor) -> torch.Tensor:
    """``|h_k - h_{k-1}| / |h_{k-1}|`` for k = 1..K. Shape ``[K, *batch]``."""
    step = torch.linalg.vector_norm(states[1:] - states[:-1], dim=-1)
    return step / torch.linalg.vector_norm(states[:-1], dim=-1)


def consecutive_cosine(states: torch.Tensor) -> torch.Tensor:
    """``cos(h_k, h_{k-1})`` for k = 1..K. Shape ``[K, *batch]``."""
    return F.cosine_similarity(states[1:], states[:-1], dim=-1, eps=_EPS)


def update_cosine(states: torch.Tensor) -> torch.Tensor:
    """Cosine between consecutive updates ``h_k - h_{k-1}`` and ``h_{k-1} - h_{k-2}``, k = 2..K. Shape ``[K-1, *batch]``."""
    updates = states[1:] - states[:-1]
    return F.cosine_similarity(updates[1:], updates[:-1], dim=-1, eps=_EPS)


def state_norm(states: torch.Tensor) -> torch.Tensor:
    """Euclidean norm of each state. Shape ``[K+1, *batch]``."""
    return torch.linalg.vector_norm(states, dim=-1)


def recurrence(states: torch.Tensor, max_lag: int = 8) -> torch.Tensor:
    """``cos(h_k, h_{k-j})`` for j = 1..max_lag. Shape ``[K+1, *batch, max_lag]``; NaN where ``k - j < 0``."""
    out = states.new_full((*states.shape[:-1], max_lag), float("nan"))
    for lag in range(1, min(max_lag, states.shape[0] - 1) + 1):
        out[lag:, ..., lag - 1] = F.cosine_similarity(states[lag:], states[:-lag], dim=-1, eps=_EPS)
    return out


def kl_consecutive(log_probs: torch.Tensor) -> torch.Tensor:
    """``KL(p_{k-1} || p_k)`` between consecutive decoded distributions, k = 1..K.

    ``log_probs[k]`` are log-probabilities over the vocabulary (last axis) decoded from the state after pass ``k``.
    The direction (previous distribution as reference) matches Huginn's own KL exit criterion, so values are
    comparable with its thresholds.
    """
    prev, cur = log_probs[:-1], log_probs[1:]
    return (prev.exp() * (prev - cur)).sum(dim=-1)
