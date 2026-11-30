"""Choose classification thresholds by the rule fixed in ``thresholds.yaml`` (``selection_rule.trajectory_classes``).

Input: sets of toy trajectories with reference labels, each marked as for fitting or held out. The classifier sees
only the first w passes of each trajectory. For every point of a declared grid the score is balanced accuracy (mean
of per-class recall over the reference classes present) on the fitting sets, averaged over the scoring windows. Ties
go to the point that labels least, then to the stricter value of each threshold.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from loopmem.metrics.classify import Thresholds, classify_from_statistics, trajectory_statistics

UNLABELLED = "none"
TIE_MARGIN = 0.005


@dataclass
class LabelledSet:
    name: str
    split: str  # "fit" or "held_out"
    states: torch.Tensor  # [states, trajectories, dim]: passes first_pass, first_pass + 1, ...
    twin: torch.Tensor  # same shape: the same system from a slightly perturbed start
    labels: np.ndarray  # [trajectories] reference labels; "none" where there is no reference
    first_pass: int = 0
    max_window: int | None = None  # the labels apply only to windows of at most this many passes


def balanced_accuracy(predicted: np.ndarray, truth: np.ndarray) -> float:
    """Mean of per-class recall over the classes present in ``truth``. NaN if ``truth`` is empty."""
    classes = sorted(set(truth.tolist()))
    if not classes:
        return float("nan")
    return float(np.mean([(predicted[truth == c] == c).mean() for c in classes]))


def _pooled_statistics(sets: list[LabelledSet], window: int, tail: int, max_lag: int) -> dict:
    """Statistics of every trajectory cut to its first ``window`` passes, pooled over sets, with truth and split."""
    keys = ("step", "return_distance", "separation_rate", "update_cosine", "step_ratio")
    filler = {"step": np.inf, "return_distance": np.inf, "separation_rate": np.nan, "update_cosine": -np.inf, "step_ratio": 0.0}
    columns = {k: [] for k in keys}
    truth, split, owner = [], [], []
    for item in sets:
        n_states = window - item.first_pass + 1
        if item.states.shape[0] < n_states:
            continue  # this set was not run that far
        stats = trajectory_statistics(item.states[:n_states], tail, max_lag, item.twin[:n_states])
        count = item.states.shape[1]
        for k in keys:
            values = stats[k].reshape(-1).double().cpu().numpy() if stats["enough"] else np.full(count, filler[k])
            columns[k].append(values)
        applies = item.max_window is None or window <= item.max_window
        truth.append(item.labels if applies else np.full(count, UNLABELLED, dtype=object))
        split.append(np.full(count, item.split, dtype=object))
        owner.append(np.full(count, item.name, dtype=object))
    if not truth:
        return {"n": 0}
    out = {k: np.concatenate(v) for k, v in columns.items()}
    out.update(n=len(out["step"]), truth=np.concatenate(truth), split=np.concatenate(split), set=np.concatenate(owner))
    return out


def _predict(pooled: dict, thresholds: Thresholds) -> np.ndarray:
    stats = {k: torch.from_numpy(pooled[k]) for k in ("step", "return_distance", "separation_rate", "update_cosine", "step_ratio")}
    stats["enough"] = True  # too-short trajectories carry filler statistics that meet no rule
    return classify_from_statistics(stats, thresholds)


def _counts(values: np.ndarray) -> dict:
    names, counts = np.unique(values.astype(str), return_counts=True)
    return {str(n): int(c) for n, c in zip(names, counts)}


def evaluate(sets: list[LabelledSet], thresholds: Thresholds, windows: list[int]) -> dict:
    """Agreement with the reference labels at every window, for each split.

    ``result[window][split]`` has ``balanced_accuracy``, ``n_labelled``, ``recall`` per class, a ``confusion`` table
    ``{truth: {predicted: count}}`` and, for trajectories without a reference label, the counts of the labels the
    classifier gave them (``unlabelled``).
    """
    result = {}
    for window in windows:
        pooled = _pooled_statistics(sets, window, thresholds.tail, thresholds.max_lag)
        result[window] = {}
        for split in ("fit", "held_out"):
            entry = {"balanced_accuracy": float("nan"), "n_labelled": 0, "recall": {}, "confusion": {}, "unlabelled": {}}
            if pooled["n"]:
                here = pooled["split"] == split
                predicted, truth = _predict(pooled, thresholds)[here], pooled["truth"][here]
                has_label = truth != UNLABELLED
                entry["n_labelled"] = int(has_label.sum())
                entry["balanced_accuracy"] = balanced_accuracy(predicted[has_label], truth[has_label])
                for c in sorted(set(truth[has_label].tolist())):
                    entry["recall"][c] = float((predicted[truth == c] == c).mean())
                    entry["confusion"][c] = _counts(predicted[truth == c])
                entry["unlabelled"] = _counts(predicted[~has_label])
            result[window][split] = entry
    return result


def _mean_score(by_window: dict, split: str, windows: list[int]) -> float:
    scores = [by_window[w][split]["balanced_accuracy"] for w in windows]
    scores = [s for s in scores if not np.isnan(s)]
    return float(np.mean(scores)) if scores else float("nan")


def fit_thresholds(sets: list[LabelledSet], grid: dict, windows: list[int], score_windows: list[int], max_lag: int) -> dict:
    """Grid search by the selection rule. Returns the chosen ``thresholds``, ``fit_score``, ``held_out_score``, the
    per-window report ``by_window`` (as from ``evaluate``) and ``n_tied``, the number of grid points within the tie
    margin of the best score."""
    fit_sets = [s for s in sets if s.split == "fit"]
    candidates = []
    for tail in grid["tail"]:
        pooled = {w: _pooled_statistics(fit_sets, w, tail, max_lag) for w in score_windows}
        for step, cosine, ratio, rate in product(
            grid["converged_step"], grid["drift_update_cosine"], grid["drift_step_ratio"], grid["chaos_rate"]
        ):
            t = Thresholds(tail, max_lag, step, cosine, ratio, rate)
            scores, unclassified = [], 0
            for w in score_windows:
                if not pooled[w]["n"]:
                    continue
                predicted, truth = _predict(pooled[w], t), pooled[w]["truth"]
                has_label = truth != UNLABELLED
                unclassified += int((predicted == "unclassified").sum())
                if has_label.any():
                    scores.append(balanced_accuracy(predicted[has_label], truth[has_label]))
            candidates.append((float(np.mean(scores)) if scores else float("nan"), unclassified, t))

    best = max(score for score, _, _ in candidates)
    tied = [c for c in candidates if c[0] >= best - TIE_MARGIN]
    # labels least; then the stricter value of each threshold; then the longest tail
    order = lambda c: (-c[1], c[2].converged_step, -c[2].drift_update_cosine, -c[2].drift_step_ratio, -c[2].chaos_rate, -c[2].tail)
    _, _, chosen = min(tied, key=order)
    by_window = evaluate(sets, chosen, windows)
    return {
        "thresholds": chosen,
        "fit_score": _mean_score(by_window, "fit", score_windows),
        "held_out_score": _mean_score(by_window, "held_out", score_windows),
        "by_window": by_window,
        "n_tied": len(tied),
        "n_grid": len(candidates),
    }


def fit_cutoff(ratios: np.ndarray, much_less: np.ndarray, split: np.ndarray, grid: list[float]) -> dict:
    """Choose the cut-off below which a ratio of effect sizes counts as "much less" (``selection_rule.subspace_tests``).

    ``ratios`` [cases]: effect after the last pass over effect between passes. ``much_less`` [cases]: the status
    known by construction. ``split`` [cases]: "fit" or "held_out". A case is called much less when its ratio is
    below the cut-off. Score: balanced accuracy on the fitting cases; among cut-offs within the tie margin of the
    best, the smallest. Returns ``cutoff``, ``fit_score``, ``held_out_score``, ``n_tied`` and ``by_cutoff``, which
    has for every cut-off and split the balanced accuracy, the number of cases and the recall of each status.
    """
    truth = np.where(much_less, "much_less", "not_much_less").astype(object)
    by_cutoff = {}
    for cutoff in grid:
        predicted = np.where(ratios < cutoff, "much_less", "not_much_less").astype(object)
        by_cutoff[cutoff] = {}
        for name in ("fit", "held_out"):
            here = split == name
            recall = lambda c: float((predicted[here & (truth == c)] == c).mean()) if (here & (truth == c)).any() else None
            by_cutoff[cutoff][name] = {
                "balanced_accuracy": balanced_accuracy(predicted[here], truth[here]),
                "n": int(here.sum()),
                "recall_much_less": recall("much_less"),
                "recall_not_much_less": recall("not_much_less"),
            }
    best = max(by_cutoff[c]["fit"]["balanced_accuracy"] for c in grid)
    tied = [c for c in grid if by_cutoff[c]["fit"]["balanced_accuracy"] >= best - TIE_MARGIN]
    chosen = min(tied)
    return {
        "cutoff": chosen,
        "fit_score": by_cutoff[chosen]["fit"]["balanced_accuracy"],
        "held_out_score": by_cutoff[chosen]["held_out"]["balanced_accuracy"],
        "n_tied": len(tied),
        "by_cutoff": by_cutoff,
    }
