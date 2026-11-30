"""Fit the trajectory-class thresholds on toy models and synthetic systems, by the rule in ``thresholds.yaml``.

    uv run python -m loopmem.runs.toy_thresholds configs/phase1_thresholds.yaml

Writes ``<output_dir>/thresholds_fit.json``: the chosen numbers, agreement with the reference labels on the fitting
and the held-out sets at every window, and what went into the fit. It does not touch ``thresholds.yaml``: freezing is
a separate, deliberate step.
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.metrics.perturbation import random_perturbation
from loopmem.metrics.reference import reference_labels
from loopmem.metrics.threshold_fit import UNLABELLED, LabelledSet, evaluate, fit_thresholds
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.toy.analysis import (
    REFERENCE_MAX_PERIOD,
    REFERENCE_PASSES,
    REFERENCE_TWIN_EPS,
    REFERENCE_WINDOW,
    WINDOW_TWIN_EPS,
    generator,
    labelled_sets,
    load,
)
from loopmem.toy.synthetic import make_system, run_system


def split_of(seed: int) -> str:
    return "fit" if seed % 2 == 0 else "held_out"


def synthetic_set(kind: str, seed: int, dim: int, n_starts: int, window_passes: int) -> tuple[LabelledSet, dict]:
    """One synthetic system as a labelled set. Its reference run decides the label, except for drift (by construction)."""
    system = make_system(kind, seed, dim)
    keep = REFERENCE_WINDOW + REFERENCE_MAX_PERIOD + 1
    exact = system.starts(n_starts, seed=seed, dtype=torch.float64)
    nudged = exact + random_perturbation(exact, REFERENCE_TWIN_EPS, generator(seed + 1))
    labels, _ = reference_labels(run_system(system, exact, REFERENCE_PASSES)[-keep:], run_system(system, nudged, REFERENCE_PASSES)[-keep:])
    if kind == "drift":
        labels = np.full(n_starts, "drifting", dtype=object)
    starts = system.starts(n_starts, seed=seed, dtype=torch.float32)
    twin_starts = starts + random_perturbation(starts, WINDOW_TWIN_EPS, generator(seed + 1))
    item = LabelledSet(
        system.name, split_of(seed), run_system(system, starts, window_passes), run_system(system, twin_starts, window_passes), labels
    )
    return item, {"built_as": system.label, "period": system.period}


def composition(item: LabelledSet) -> dict:
    names, counts = np.unique(item.labels.astype(str), return_counts=True)
    return {str(n): int(c) for n, c in zip(names, counts)}


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    commit = git_commit()  # the code that runs is the code at the start
    torch.set_num_threads(cfg.get("threads", 6))
    out_dir = Path(cfg["output_dir"])
    rule = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["selection_rule"]["trajectory_classes"]
    manifest = json.loads((out_dir / "train_manifest.json").read_text(encoding="utf-8"))

    sets, sources = [], {}
    for model_id, entry in manifest["models"].items():
        spec = entry["spec"]
        if spec["arch"] == "untied":
            continue
        started = time.time()
        made = labelled_sets(
            load(Path(entry["checkpoint"])),
            split_of(spec["seed"]),
            n_prompts=cfg["toy"]["n_prompts"],
            seed=cfg["toy"]["seed"] + spec["seed"],
            window_passes=cfg["toy"]["window_passes"],
            solved=entry["solved"],
        )
        for item in made:
            sources[item.name] = {"kind": "toy", "split": item.split, "solved": entry["solved"], "labels": composition(item)}
        sets += made
        log(f"{model_id}: {time.time() - started:.0f}s " + " ".join(f"{i.name}={composition(i)}" for i in made))
    s = cfg["synthetic"]
    for kind in s["kinds"]:
        for seed in s["seeds"]:
            item, info = synthetic_set(kind, seed, s["dim"], s["n_starts"], s["window_passes"])
            sources[item.name] = {"kind": "synthetic", "split": item.split, **info, "labels": composition(item)}
            sets.append(item)
    log(f"{len(sets)} sets, {sum(i.states.shape[1] for i in sets)} trajectories")

    result = fit_thresholds(sets, rule["grid"], cfg["windows"], cfg["score_windows"], rule["fixed_in_advance"]["max_lag"])
    # what the chosen thresholds make of each set on its own: {set: {window: {reference label: {given label: count}}}}
    by_set = {}
    for item in sets:
        alone = evaluate([item], result["thresholds"], cfg["windows"])
        by_set[item.name] = {
            str(w): {**e[item.split]["confusion"], **({UNLABELLED: e[item.split]["unlabelled"]} if e[item.split]["unlabelled"] else {})}
            for w, e in alone.items()
        }
    totals = {}
    for item in sets:
        for label, count in composition(item).items():
            totals.setdefault(item.split, {}).setdefault(label, 0)
            totals[item.split][label] += count
    report = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "thresholds_yaml_sha256": file_sha256(Path("thresholds.yaml")),
        "train_manifest_sha256": file_sha256(out_dir / "train_manifest.json"),
        "git_commit": commit,
        "thresholds": asdict(result["thresholds"]),
        "fit_score": result["fit_score"],
        "held_out_score": result["held_out_score"],
        "n_grid": result["n_grid"],
        "n_tied": result["n_tied"],
        "reference_label_totals": totals,
        "unlabelled_marker": UNLABELLED,
        "by_window": result["by_window"],
        "by_set": by_set,
        "sources": sources,
    }
    (out_dir / "thresholds_fit.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    log(f"chosen: {report['thresholds']}")
    log(f"fit score {result['fit_score']:.4f}, held-out score {result['held_out_score']:.4f}, {result['n_tied']} of {result['n_grid']} tied")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
