"""Trajectory classes (LOOPMEM.md section 5): converged, cyclic, drifting, chaotic, unclassified.

The rules are fixed here; the numbers they compare against are not. Thresholds are set on the toy model in Phase 1,
written to ``thresholds.yaml`` and frozen before any target-model trajectory is classified. ``load_thresholds``
refuses a file that is not marked frozen.

A trajectory is ``[passes + 1, state_dim]`` with ``states[0]`` the state entering the first pass. Each criterion must
hold over the last ``tail`` steps. A label is never forced: anything that meets no rule is ``"unclassified"``.

Chaos needs a *twin*: the same system started from a slightly perturbed state. Its separation rate is fitted over the
growth phase only (see ``_separation_rate``).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.metrics.trajectory import relative_step, update_cosine


@dataclass(frozen=True)
class Thresholds:
    tail: int  # number of final steps over which a criterion must hold
    max_lag: int  # longest period looked for when testing for a cycle
    converged_step: float  # relative distance below which two states count as the same
    drift_update_cosine: float  # cosine between consecutive updates above which movement keeps its direction
    drift_step_ratio: float  # smallest over largest update size in the tail above which movement keeps its speed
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


def _separation_rate(states: torch.Tensor, twin: torch.Tensor, saturation: float) -> torch.Tensor:
    """Growth rate per step of the log relative distance to the twin, fitted over the growth phase only.

    The fit runs from the first state to the first one at which the relative distance exceeds ``saturation`` (or to
    the end if it never does): once two trajectories of a bounded system are far apart their distance stops growing,
    and fitting through that plateau would hide an exponential start. NaN if the twin starts beyond ``saturation``.
    """
    distance = torch.linalg.vector_norm(states - twin, dim=-1) / torch.linalg.vector_norm(states, dim=-1)
    log_distance = distance.double().clamp_min(1e-300).log()  # [K+1, *batch]
    index = torch.arange(distance.shape[0], dtype=torch.float64, device=distance.device)
    index = index.reshape(-1, *[1] * (distance.dim() - 1))
    beyond = distance > saturation
    last = torch.where(beyond.any(dim=0), beyond.double().argmax(dim=0), distance.shape[0] - 1)  # index of the fit's end
    used = (index <= last).double()
    count = used.sum(dim=0)
    mean_index = (used * index).sum(dim=0) / count
    mean_log = (used * log_distance).sum(dim=0) / count
    slope = (used * (index - mean_index) * (log_distance - mean_log)).sum(dim=0) / (used * (index - mean_index).square()).sum(dim=0)
    return torch.where(last >= 1, slope, torch.full_like(slope, float("nan")))


def trajectory_statistics(
    states: torch.Tensor, tail: int, max_lag: int, twin: torch.Tensor | None = None, saturation: float = 0.1
) -> dict:
    """The four numbers the rules compare against thresholds, for every trajectory in a batch.

    ``states`` is ``[passes + 1, *batch, state_dim]``. Returns tensors of shape ``[*batch]``:

    - ``step``: largest relative step over the last ``tail`` steps;
    - ``return_distance``: over lags 2..``max_lag``, the smallest "largest relative return distance over the last
      ``tail`` steps" (infinite if no lag has ``tail`` returns);
    - ``separation_rate``: growth rate of the log distance to the twin (NaN without a twin);
    - ``update_cosine``: smallest cosine between consecutive updates over the last ``tail`` (minus infinity if there
      are too few updates);
    - ``step_ratio``: smallest over largest update size among the last ``tail`` updates (0 if nothing moves). A drift
      keeps its speed; a contraction that has not arrived yet also keeps its direction but slows down geometrically;

    and ``enough``: whether the trajectory has at least ``tail`` steps at all.
    """
    batch_shape = states.shape[1:-1]
    n_steps = states.shape[0] - 1
    enough = n_steps >= tail
    nan = torch.full(batch_shape, float("nan"), dtype=torch.float64, device=states.device)
    if not enough:
        return {
            "enough": False,
            "step": nan,
            "return_distance": nan,
            "separation_rate": nan,
            "update_cosine": nan,
            "step_ratio": nan,
        }

    step = relative_step(states)[-tail:].max(dim=0).values
    return_distance = torch.full(batch_shape, float("inf"), dtype=step.dtype, device=states.device)
    for lag in range(2, max_lag + 1):
        returns = _return_distance(states, lag)
        if returns.shape[0] >= tail:
            return_distance = torch.minimum(return_distance, returns[-tail:].max(dim=0).values)
    turning = update_cosine(states)
    if turning.shape[0] >= tail:
        turning = turning[-tail:].min(dim=0).values
    else:
        turning = torch.full(batch_shape, float("-inf"), dtype=step.dtype, device=states.device)
    sizes = torch.linalg.vector_norm(states[1:] - states[:-1], dim=-1)[-tail:]
    largest = sizes.max(dim=0).values
    step_ratio = torch.where(largest > 0, sizes.min(dim=0).values / largest.clamp_min(1e-300), torch.zeros_like(largest))
    rate = nan if twin is None else _separation_rate(states, twin, saturation)
    return {
        "enough": True,
        "step": step,
        "return_distance": return_distance,
        "separation_rate": rate,
        "update_cosine": turning,
        "step_ratio": step_ratio,
    }


def _rules(stats: dict, t: Thresholds) -> list[tuple[str, torch.Tensor]]:
    """Each class's rule as a boolean per trajectory, from the weakest claim to the strongest."""
    return [
        ("drifting", (stats["update_cosine"] > t.drift_update_cosine) & (stats["step_ratio"] > t.drift_step_ratio)),
        ("chaotic", stats["separation_rate"] > t.chaos_rate),  # NaN compares false: no twin, no chaos label
        ("cyclic", stats["return_distance"] < t.converged_step),
        ("converged", stats["step"] < t.converged_step),
    ]


def rules_met(stats: dict, thresholds: Thresholds) -> dict[str, np.ndarray]:
    """Which class rules each trajectory meets, before precedence picks one label.

    Reported next to the labels because the rules overlap: a steady drift that has run long enough has a relative
    step below the convergence threshold and is labelled converged, while still meeting the drift rule.
    """
    shape = tuple(stats["step"].shape)
    if not stats["enough"]:
        return {name: np.zeros(shape, dtype=bool) for name in ("drifting", "chaotic", "cyclic", "converged")}
    return {name: holds.cpu().numpy().astype(bool) for name, holds in _rules(stats, thresholds)}


def classify_from_statistics(stats: dict, thresholds: Thresholds) -> np.ndarray:
    """Class of every trajectory from its statistics. Earlier rules win: converged, cyclic, chaotic, drifting."""
    labels = np.full(tuple(stats["step"].shape), "unclassified", dtype=object)
    if not stats["enough"]:
        return labels
    for name, holds in _rules(stats, thresholds):  # the strongest claim is applied last, so it is what remains
        labels[holds.cpu().numpy()] = name
    return labels


def classify_batch(states: torch.Tensor, thresholds: Thresholds, twin: torch.Tensor | None = None) -> np.ndarray:
    """Class of every trajectory in ``states`` (``[passes + 1, *batch, state_dim]``), as an array of strings."""
    stats = trajectory_statistics(states, thresholds.tail, thresholds.max_lag, twin)
    return classify_from_statistics(stats, thresholds)


def classify_trajectory(states: torch.Tensor, thresholds: Thresholds, twin: torch.Tensor | None = None) -> str:
    """Class of one trajectory. ``twin`` is the same system started from a slightly perturbed state (needed for chaos)."""
    labels = classify_batch(states[:, None], thresholds, None if twin is None else twin[:, None])
    return str(labels[0])
