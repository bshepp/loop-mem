"""Trajectory classes (LOOPMEM.md section 5): converged, cyclic, drifting, chaotic, unclassified.

The rules are fixed here; the numbers they compare against are not. Thresholds are set on the toy model in Phase 1,
written to ``thresholds.yaml`` and frozen before any target-model trajectory is classified. ``load_thresholds``
refuses a file that is not marked frozen.

A trajectory is ``[passes + 1, state_dim]`` with ``states[0]`` the state entering the first pass. Each criterion must
hold over the last ``tail`` steps. A label is never forced: anything that meets no rule is ``"unclassified"``.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from loopmem.metrics.trajectory import relative_step, update_cosine


@dataclass(frozen=True)
class Thresholds:
    tail: int  # number of final steps over which a criterion must hold
    max_lag: int  # longest period looked for when testing for a cycle
    converged_step: float  # relative distance below which two states count as the same
    drift_update_cosine: float  # cosine between consecutive updates above which movement counts as steady
    chaos_rate: float  # growth rate per step of the log distance to a perturbed twin above which separation is exponential


def load_thresholds(path: Path) -> Thresholds:
    """Thresholds from a frozen ``thresholds.yaml``. Raises if the file has not been frozen."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data.get("status") != "frozen":
        raise RuntimeError(f"thresholds in {path} are not frozen (status: {data.get('status')!r}); see LOOPMEM.md section 4")
    return Thresholds(**data["thresholds"])


def _return_distance(states: torch.Tensor, lag: int) -> torch.Tensor:
    """``|h_k - h_{k-lag}| / |h_{k-lag}|`` for every k that has a state ``lag`` steps back."""
    return torch.linalg.vector_norm(states[lag:] - states[:-lag], dim=-1) / torch.linalg.vector_norm(states[:-lag], dim=-1)


def _separation_rate(states: torch.Tensor, twin: torch.Tensor) -> float:
    """Least-squares slope of log distance to the twin against step index."""
    distance = torch.linalg.vector_norm(states - twin, dim=-1).double().clamp_min(1e-300).log()
    steps = torch.arange(distance.shape[0], dtype=torch.float64)
    steps = steps - steps.mean()
    return float((steps * (distance - distance.mean())).sum() / steps.square().sum())


def classify_trajectory(states: torch.Tensor, thresholds: Thresholds, twin: torch.Tensor | None = None) -> str:
    """Class of one trajectory. ``twin`` is the same system started from a slightly perturbed state (needed for chaos)."""
    t = thresholds
    if states.shape[0] - 1 < t.tail:
        return "unclassified"

    if relative_step(states)[-t.tail :].max() < t.converged_step:
        return "converged"

    for lag in range(2, t.max_lag + 1):
        returns = _return_distance(states, lag)
        if returns.shape[0] >= t.tail and returns[-t.tail :].max() < t.converged_step:
            return "cyclic"

    if twin is not None and _separation_rate(states, twin) > t.chaos_rate:
        return "chaotic"

    turning = update_cosine(states)
    if turning.shape[0] >= t.tail and turning[-t.tail :].min() > t.drift_update_cosine:
        return "drifting"

    return "unclassified"
