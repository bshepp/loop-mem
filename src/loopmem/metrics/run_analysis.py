"""Per-position analysis of one run of any looped model: the section 5 metrics at chosen passes, and the classifier's
statistics and labels at chosen windows.

Input is the trajectory as returned by ``PassLoop.run`` with the batch and position axes flattened or kept:
``[states, *batch, state_dim]``, plus the twin run from a slightly perturbed start. A *window* of w passes is what the
classifier is allowed to see: the states up to pass w. Classifying needs frozen thresholds; without them the statistics
are still returned and the labels are left empty.
"""

import numpy as np
import torch

from loopmem.metrics.classify import Thresholds, classify_from_statistics, rules_met, trajectory_statistics
from loopmem.metrics.trajectory import relative_step, state_norm, update_cosine

STATISTICS = ("step", "return_distance", "separation_rate", "update_cosine", "step_ratio")


def analyse_run(
    states: torch.Tensor,
    twin: torch.Tensor | None,
    *,
    first_pass: int,
    report_passes: list[int],
    windows: list[int],
    thresholds: Thresholds | None,
    tail: int = 4,
    max_lag: int = 8,
) -> dict:
    """Returns numpy arrays over ``*batch``:

    - ``relative_step``, ``update_cosine``, ``state_norm``, ``twin_distance``: ``[len(report_passes), *batch]``, the
      value at each reported pass (NaN where it does not exist yet);
    - ``statistics[w]``: the classifier's five statistics for the window of w passes;
    - ``labels[w]``: the class for that window (only with thresholds);
    - ``rules_met[w]``: for each class, whether its rule holds on its own, before precedence (only with thresholds).

    ``tail`` and ``max_lag`` are used for the statistics when no thresholds are given.
    """
    if thresholds is not None:
        tail, max_lag = thresholds.tail, thresholds.max_lag
    last_pass = first_pass + states.shape[0] - 1
    batch_shape = tuple(states.shape[1:-1])
    nan = np.full(batch_shape, np.nan)

    steps, turns, norms = relative_step(states), update_cosine(states), state_norm(states)
    gap = None if twin is None else torch.linalg.vector_norm(states - twin, dim=-1) / norms
    out = {"report_passes": list(report_passes), "relative_step": [], "update_cosine": [], "state_norm": [], "twin_distance": []}
    for p in report_passes:
        row = p - first_pass  # index of the state after pass p
        in_range = first_pass <= p <= last_pass
        out["state_norm"].append(norms[row].double().cpu().numpy() if in_range else nan)
        out["twin_distance"].append(gap[row].double().cpu().numpy() if in_range and gap is not None else nan)
        out["relative_step"].append(steps[row - 1].double().cpu().numpy() if in_range and row >= 1 else nan)
        out["update_cosine"].append(turns[row - 2].double().cpu().numpy() if in_range and row >= 2 else nan)
    for key in ("relative_step", "update_cosine", "state_norm", "twin_distance"):
        out[key] = np.stack(out[key])

    out["statistics"], out["labels"], out["rules_met"] = {}, {}, {}
    for w in windows:
        if w > last_pass:
            continue
        n_states = w - first_pass + 1
        stats = trajectory_statistics(states[:n_states], tail, max_lag, None if twin is None else twin[:n_states])
        out["statistics"][w] = {k: stats[k].double().cpu().numpy() for k in STATISTICS}
        if thresholds is not None:
            out["labels"][w] = classify_from_statistics(stats, thresholds)
            out["rules_met"][w] = rules_met(stats, thresholds)
    return out
