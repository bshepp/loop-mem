"""Train the toy models of Phase 5 (inducing memory; LOOPMEM.md section 6, Phase 5; NOTES/decisions.md D101).

    uv run python -m loopmem.runs.toy_phase5_train configs/phase5_toy_train.yaml

One model per (arm, seed). An arm is one way of changing the Inkling-like toy of the pointer task: a protected
register, an explicit carry between passes, a randomised pass count, from scratch or by fine-tuning the toy that
Phase 1 trained at a fixed count (the whole model, or its loop block only). Arms are listed in the config; every
key of an arm overrides the config's ``defaults``, and ``model_args`` are merged. ``init_from: fixed`` (or
``sampled``) starts from the Phase 1 checkpoint of that variant and the same seed in ``base_dir``.

Training, evaluation at many pass counts and the manifest are those of ``loopmem.runs.toy_train``. Resumable: a
model whose checkpoint exists is not trained again. Fine-tuned arms are started first: they are the short ones,
and the ones a decision about the real model would rest on.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import torch
import yaml

from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.toy_train import train_one
from loopmem.toy.train import TrainSpec


def build_specs(cfg: dict) -> list[TrainSpec]:
    """One spec per (arm, seed), in the order of the config."""
    defaults = dict(cfg["defaults"])
    default_model_args = defaults.pop("model_args", {})
    specs = []
    for name, arm in cfg["arms"].items():
        arm = dict(arm or {})
        model_args = {**default_model_args, **arm.pop("model_args", {})}
        start = arm.pop("init_from", "")
        settings = {**defaults, **arm}
        for seed in cfg["seeds"]:
            base = f"{cfg['base_dir']}/models/{settings['task']}-{settings['arch']}-{start}-s{seed}.pt" if start else ""
            specs.append(TrainSpec(id=f"{settings['task']}-{settings['arch']}-{name}-s{seed}", seed=seed, model_args=model_args, init_from=base, **settings))
    return specs


def cost(spec: TrainSpec) -> float:
    return spec.steps * ((spec.n_min + spec.n_max) / 2 if spec.variant == "sampled" else spec.n_fixed)


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    specs = build_specs(cfg)
    for spec in specs:
        if spec.init_from and not Path(spec.init_from).exists():
            raise FileNotFoundError(f"{spec.id} starts from {spec.init_from}, which is not there")
    manifest_path = out_dir / "train_manifest.json"
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "device": cfg["device"],
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "starting_checkpoints": {spec.init_from: file_sha256(Path(spec.init_from)) for spec in specs if spec.init_from},
        "models": {},
    }
    log(f"{len(specs)} models, {cfg['workers']} workers x {cfg['threads_per_worker']} threads on {cfg['device']}")
    # fine-tuned arms first, then the longest jobs, so the pool is not left with one long job at the end
    order = sorted(specs, key=lambda s: (not s.init_from, -cost(s)))
    with ProcessPoolExecutor(max_workers=cfg["workers"], mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(train_one, spec, cfg, str(out_dir)): spec for spec in order}
        for done, future in enumerate(as_completed(futures), start=1):
            spec = futures[future]
            entry = future.result()
            manifest["models"][spec.id] = entry
            manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            ordered = {s.id: manifest["models"][s.id] for s in specs if s.id in manifest["models"]}
            manifest_path.write_text(json.dumps({**manifest, "models": ordered}, indent=1), encoding="utf-8", newline="\n")
            took = "loaded" if entry["train_seconds"] is None else f"{entry['train_seconds']:.0f}s"
            by = entry["accuracy_by_passes"]
            log(f"[{done}/{len(specs)}] {spec.id} ({took}) solved={entry['solved']} " + " ".join(f"{n}:{a:.2f}" for n, a in by.items()))
    log(f"manifest: {manifest_path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
