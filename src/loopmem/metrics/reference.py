"""Reference labels for toy trajectories: the ground truth that classification thresholds are fitted to.

The label comes from a long float64 run and a perturbed twin, never from the classifier under test
(``thresholds.yaml``, ``selection_rule.trajectory_classes.ground_truth``):

- ``converged``: the largest relative step over the last ``window`` passes is below ``tolerance``;
- ``cyclic``: not converged, and for some lag from 2 to ``max_period`` the largest relative return distance over the
  last ``window`` passes is below ``tolerance`` (the smallest such lag is the period);
- ``chaotic``: neither, the state is bounded, and the twin ends more than ``chaos_distance`` away in relative distance;
- ``none``: anything else. Such trajectories have no reference label.

"Drifting" is never assigned here: nothing drifts forever in a bounded state, so that label comes from construction.
"""

import numpy as np
import torch

from loopmem.metrics.trajectory import relative_step


def reference_labels(
    states: torch.Tensor,
    twin: torch.Tensor,
    *,
    window: int = 64,
    tolerance: float = 1e-10,
    max_period: int = 16,
    chaos_distance: float = 1e-2,
    bound: float = 1e6,
) -> tuple[np.ndarray, np.ndarray]:
    """Labels and periods for every trajectory in ``states`` (``[passes + 1, *batch, dim]``, float64).

    The period is 1 for converged, the cycle length for cyclic and 0 otherwise.
    """
    if states.dtype != torch.float64:
        raise TypeError("reference runs must be float64")
    batch_shape = tuple(states.shape[1:-1])
    labels = np.full(batch_shape, "none", dtype=object)
    periods = np.zeros(batch_shape, dtype=np.int64)

    norms = torch.linalg.vector_norm(states, dim=-1)
    bounded = (torch.isfinite(norms).all(dim=0) & (norms.max(dim=0).values < bound)).cpu().numpy()
    far = torch.linalg.vector_norm(states[-1] - twin[-1], dim=-1) / norms[-1] > chaos_distance
    labels[bounded & far.cpu().numpy()] = "chaotic"

    for lag in range(max_period, 1, -1):  # descending, so the smallest qualifying lag is written last
        returns = torch.linalg.vector_norm(states[lag:] - states[:-lag], dim=-1) / norms[:-lag]
        recurs = (returns[-window:].max(dim=0).values < tolerance).cpu().numpy()
        labels[recurs], periods[recurs] = "cyclic", lag

    settled = (relative_step(states)[-window:].max(dim=0).values < tolerance).cpu().numpy()
    labels[settled], periods[settled] = "converged", 1
    periods[labels == "chaotic"] = 0
    return labels, periods
