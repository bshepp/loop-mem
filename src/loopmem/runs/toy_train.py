"""Train every toy model listed in a Phase 1 config, in parallel worker processes, and evaluate each at many pass counts.

    uv run python -m loopmem.runs.toy_train configs/phase1_toy_train.yaml

Resumable: a model whose checkpoint already exists is not retrained. Each model writes its own checkpoint and log as
soon as it finishes; the manifest is rewritten after every model.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import torch
import yaml

from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.toy.tasks import IGNORE
from loopmem.toy.train import TrainSpec, accuracy, load_checkpoint, run_model, save_checkpoint, to_device, train


def build_specs(cfg: dict) -> list[TrainSpec]:
    """One spec per (task, architecture, variant, seed); the untied baseline once per (task, seed)."""
    defaults = dict(cfg["defaults"])
    default_model_args = defaults.pop("model_args", {})
    specs = []
    for task, t in cfg["tasks"].items():
        model_args = {**default_model_args, **t.get("model_args", {})}
        common = dict(
            task=task,
            task_args=t.get("task_args", {}),
            model_args=model_args,
            n_fixed=t.get("n_fixed", t["n_max"]),
            n_min=t["n_min"],
            n_max=t["n_max"],
            steps=t["steps"],
            **defaults,
        )
        for seed in cfg["seeds"]:
            for variant in t["variants"]:
                for arch in ["untied"] if variant == "untied" else cfg["archs"]:
                    specs.append(TrainSpec(id=f"{task}-{arch}-{variant}-s{seed}", arch=arch, variant=variant, seed=seed, **common))
    return specs


def trained_passes(spec: TrainSpec) -> list[int]:
    return list(range(spec.n_min, spec.n_max + 1)) if spec.variant == "sampled" else [spec.n_fixed]


@torch.no_grad()
def breakdown(model, spec: TrainSpec, n_passes: int, seed: int, batch_size: int, device: str) -> dict:
    """Accuracy split by the quantity that says how much sequential work an answer needs."""
    task = spec.task_object()
    batch = to_device(task.sample(batch_size, torch.Generator().manual_seed(seed)), device)
    targets = task.targets(batch, n_passes)
    right = run_model(model, batch.fields, n_passes, seed=seed).logits.argmax(-1) == targets
    if spec.task == "ptr":
        hops, queries = batch.truth["hops"], right[:, task.n_nodes :]
        return {f"hops={h}": float(queries[hops == h].float().mean()) for h in range(1, task.max_hops + 1)}
    if spec.task == "add":
        depth = batch.truth["carry_depth"]
        return {f"carry_depth={d}": float(right[depth == d].float().mean()) for d in range(int(depth.max()) + 1)}
    if spec.task == "par":
        return {f"position={p}": float(v) for p, v in enumerate(right.float().mean(0).tolist())}
    scored = targets != IGNORE
    return {"all": float(right[scored].float().mean())} if scored.any() else {}


def evaluate_model(model, spec: TrainSpec, cfg: dict, device: str) -> dict:
    ev = cfg["eval"]
    task = spec.task_object()
    passes = [spec.n_fixed] if spec.arch == "untied" else ev["passes"]
    by_passes, by_work = {}, {}
    for n in passes:
        by_passes[n] = accuracy(model, task, n, seed=ev["seed"], batch_size=ev["batch_size"], n_batches=ev["n_batches"], device=device)
        by_work[n] = breakdown(model, spec, n, ev["seed"] + 1, 4 * ev["batch_size"], device)
    if spec.arch == "untied":
        at_trained = [by_passes[spec.n_fixed]]
    else:
        at_trained = [
            accuracy(model, task, n, seed=ev["seed"] + 2, batch_size=ev["batch_size"], n_batches=1, device=device)
            for n in trained_passes(spec)
        ]
    if spec.variant == "sampled" and not spec.task.startswith("cnt"):
        solved = at_trained[-1] >= cfg["solved_accuracy"]  # same target at every count: judged at the largest
    else:
        solved = min(at_trained) >= cfg["solved_accuracy"]
    return {
        "accuracy_by_passes": by_passes,
        "accuracy_by_work": by_work,
        "accuracy_at_trained_passes": dict(zip(trained_passes(spec), at_trained)),
        "solved": bool(solved),
    }


def train_one(spec: TrainSpec, cfg: dict, out_dir: str) -> dict:
    """Worker: train (or load) one model, evaluate it, return its manifest entry."""
    torch.set_num_threads(cfg["threads_per_worker"])
    device = cfg["device"]
    model_dir = Path(out_dir) / "models"
    checkpoint = model_dir / f"{spec.id}.pt"
    started = time.time()
    if checkpoint.exists():
        model, _ = load_checkpoint(checkpoint, device=device)
        seconds, resumed = None, True
    else:
        lines = []
        model, history = train(spec, device=device, log_every=max(1, spec.steps // 20), log=lines.append)
        save_checkpoint(checkpoint, model, spec, history)
        (model_dir / f"{spec.id}.log").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        seconds, resumed = time.time() - started, False
    entry = {
        "id": spec.id,
        "spec": asdict(spec),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": seconds,
        "loaded_existing_checkpoint": resumed,
        "checkpoint": str(checkpoint.as_posix()),
        "checkpoint_sha256": file_sha256(checkpoint),
        **evaluate_model(model, spec, cfg, device),
    }
    return entry


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    specs = build_specs(cfg)
    manifest_path = out_dir / "train_manifest.json"
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "device": cfg["device"],
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": {},
    }
    log(f"{len(specs)} models, {cfg['workers']} workers x {cfg['threads_per_worker']} threads on {cfg['device']}")
    # longest jobs first, so the pool is not left with one long job at the end
    order = sorted(specs, key=lambda s: -s.steps * (s.n_max if s.variant == "sampled" else s.n_fixed))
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
            at = ", ".join(f"n={n}:{a:.3f}" for n, a in list(entry["accuracy_at_trained_passes"].items())[-3:])
            log(f"[{done}/{len(specs)}] {spec.id} ({took}) solved={entry['solved']} {at}")
    log(f"manifest: {manifest_path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
