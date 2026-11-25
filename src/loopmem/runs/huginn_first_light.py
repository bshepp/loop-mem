"""First-light run on Huginn-0125: driver verification and a first look at per-step dynamics.

Usage: python -m loopmem.runs.huginn_first_light configs/first_light_huginn.yaml

Writes ``results/first_light/<run_id>/``: ``manifest.json`` (everything needed to rerun), ``metrics.json`` (per-step
summaries, small enough to commit) and ``raw/states_metrics.npz`` (per-position arrays, not committed). Results are
written after every prompt so an interrupted run still leaves usable output.
"""

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch
import yaml
from scipy.sparse.linalg import ArpackNoConvergence, eigs

from loopmem.hooks import huginn
from loopmem.jacobian.operator import jacobian_operator
from loopmem.metrics import trajectory as tm
from loopmem.metrics.perturbation import perturbation_ratio, random_perturbation


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def build_prompts(cfg: dict, tokenizer) -> list[dict]:
    by_id: dict[str, dict] = {}
    for spec in cfg["prompts"]:
        if "text" in spec:
            ids = tokenizer.encode(spec["text"], return_tensors="pt", add_special_tokens=True)
        else:
            src = by_id[spec["shuffle_of"]]["input_ids"]
            perm = torch.randperm(src.shape[1] - 1, generator=torch.Generator().manual_seed(spec["shuffle_seed"])) + 1
            ids = torch.cat([src[:, :1], src[:, perm]], dim=1)  # keep the first (begin-text) token in place
        by_id[spec["id"]] = {"id": spec["id"], "category": spec["category"], "input_ids": ids}
    return list(by_id.values())


def decode_stats(model, states: torch.Tensor, input_ids: torch.Tensor) -> dict[str, np.ndarray]:
    """Decode every state with the coda lens and the logit lens, keeping per-position summaries only."""
    targets = input_ids[0, 1:]
    out: dict[str, list] = {k: [] for k in ("coda_kl", "lens_kl", "coda_entropy", "coda_top1", "lens_top1", "coda_nll")}
    prev_coda = prev_lens = None
    for state in states:
        coda = torch.log_softmax(huginn.coda_logits(model, state)[0].double(), dim=-1)
        lens = torch.log_softmax(huginn.logit_lens(model, state)[0].double(), dim=-1)
        out["coda_entropy"].append(-(coda.exp() * coda).sum(-1).numpy())
        out["coda_top1"].append(coda.argmax(-1).numpy())
        out["lens_top1"].append(lens.argmax(-1).numpy())
        out["coda_nll"].append(-coda[:-1].gather(-1, targets[:, None])[:, 0].numpy())
        if prev_coda is not None:
            out["coda_kl"].append(tm.kl_consecutive(torch.stack([prev_coda, coda])).squeeze(0).numpy())
            out["lens_kl"].append(tm.kl_consecutive(torch.stack([prev_lens, lens])).squeeze(0).numpy())
        prev_coda, prev_lens = coda, lens
    return {k: np.stack(v) for k, v in out.items()}


def trajectory_stats(states: torch.Tensor) -> dict[str, np.ndarray]:
    s = states[:, 0].double()  # [steps + 1, positions, width]
    return {
        "relative_step": tm.relative_step(s).numpy(),
        "consecutive_cosine": tm.consecutive_cosine(s).numpy(),
        "update_cosine": tm.update_cosine(s).numpy(),
        "state_norm": tm.state_norm(s).numpy(),
        "recurrence": tm.recurrence(s, max_lag=8).numpy(),
    }


def perturbation_stats(model, traj, cfg: dict) -> dict:
    pcfg = cfg["perturbation"]
    gen = torch.Generator().manual_seed(cfg["seeds"]["perturbation"])
    out: dict = {"one_step": {}, "tracking": {}}
    with torch.no_grad():
        for step in pcfg["at_steps"]:
            if step >= traj.states.shape[0]:
                continue
            state = traj.states[step]

            def f(x, _step=step):
                return huginn.core_step(model, x, traj.injected, _step)

            for eps in pcfg["rel_eps"]:
                ratios = perturbation_ratio(f, state, rel_eps=eps, n_samples=pcfg["n_samples"], generator=gen)
                out["one_step"][f"step{step}_eps{eps}"] = ratios.tolist()

        tr = pcfg["tracking"]
        start = tr["inject_at_step"]
        if start + tr["follow_steps"] < traj.states.shape[0]:
            delta0 = random_perturbation(traj.states[start], tr["rel_eps"], gen)
            x = traj.states[start] + delta0
            norm0 = torch.linalg.vector_norm(delta0).item()
            growth = []
            for g in range(1, tr["follow_steps"] + 1):
                x = huginn.core_step(model, x, traj.injected, start + g - 1)
                growth.append(torch.linalg.vector_norm(x - traj.states[start + g]).item() / norm0)
            out["tracking"] = {
                "inject_at_step": start,
                "rel_eps": tr["rel_eps"],
                "ratio_to_initial": growth,
                "per_iteration_geometric_mean": float(growth[-1] ** (1.0 / len(growth))),
            }
    return out


def jacobian_stats(model, traj, cfg: dict) -> dict:
    """Leading eigenvalues of the one-step map at one position, all other positions held fixed."""
    jcfg = cfg["jacobian"]
    position = traj.states.shape[2] - 1 if jcfg["position"] == "last" else int(jcfg["position"])
    out = {}
    for step in jcfg["at_steps"]:
        if step >= traj.states.shape[0]:
            continue
        base = traj.states[step]

        def f(vec, _base=base, _step=step):
            full = torch.cat([_base[:, :position], vec[None, None, :], _base[:, position + 1 :]], dim=1)
            return huginn.core_step(model, full, traj.injected, _step, forward_ad=True)[0, position]

        t0 = time.time()
        op = jacobian_operator(f, base[0, position].clone())
        v0 = np.random.default_rng(cfg["seeds"]["arnoldi"]).standard_normal(op.shape[1])
        try:
            vals = eigs(
                op, k=jcfg["k_eigenvalues"], which="LM", v0=v0, ncv=jcfg["ncv"], tol=jcfg["tol"],
                maxiter=jcfg["maxiter"], return_eigenvectors=False,
            )
            converged = True
        except ArpackNoConvergence as exc:
            vals, converged = exc.eigenvalues, False
        vals = vals[np.argsort(-np.abs(vals), kind="stable")]
        out[f"step{step}"] = {
            "position": position,
            "converged": converged,
            "n_returned": int(len(vals)),
            "eigenvalues_real": vals.real.tolist(),
            "eigenvalues_imag": vals.imag.tolist(),
            "magnitudes": np.abs(vals).tolist(),
            "seconds": round(time.time() - t0, 1),
        }
        log(f"    jacobian step {step}: converged={converged}, |lambda| max={np.abs(vals).max() if len(vals) else float('nan'):.4f}, {time.time() - t0:.0f}s")
    return out


def summarise(arr: np.ndarray) -> dict:
    """Per-step summary over positions (begin-text position excluded): median, mean, max."""
    a = arr[:, 1:] if arr.ndim == 2 else arr
    return {"median": np.median(a, axis=1).tolist(), "mean": a.mean(axis=1).tolist(), "max": a.max(axis=1).tolist()}


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path("results/first_light") / cfg["run_id"]
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    snapshot = huginn.snapshot_dir()
    log(f"loading model from {snapshot}")
    t0 = time.time()
    model = huginn.load_model(snapshot, dtype=getattr(torch, cfg["model"]["dtype"]), device=cfg["model"]["device"])
    from transformers import AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    log(f"loaded in {time.time() - t0:.0f}s; parameters: {sum(p.numel() for p in model.parameters()):,}")

    manifest = {
        "run_id": cfg["run_id"],
        "config_path": config_path,
        "config": cfg,
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_revision": huginn.HUGINN_REVISION,
        "reviewed_code_sha256": huginn.REVIEWED_SHA256,
        "weights_sha256": {p.name: file_sha256(p) for p in sorted(snapshot.glob("model*.safetensors*"))},
        "parameters": sum(p.numel() for p in model.parameters()),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "transformers": __import__("transformers").__version__,
        },
        "host": {"platform": platform.platform(), "processor": platform.processor(), "torch_threads": torch.get_num_threads()},
        "precision": "weights float32, forward float32, metrics float64",
    }

    prompts = build_prompts(cfg, tokenizer)
    for p in prompts:
        p["tokens"] = tokenizer.convert_ids_to_tokens(p["input_ids"][0].tolist())
    manifest["prompts"] = [{"id": p["id"], "category": p["category"], "n_tokens": len(p["tokens"]), "tokens": p["tokens"]} for p in prompts]

    # --- 1. Does the driver compute what the model computes? -------------------------------------------------
    verify = {"driver_vs_forward": [], "generate": None}
    for p in prompts[:2]:
        traj = huginn.run_trajectory(model, p["input_ids"], num_steps=cfg["verify"]["steps"], seed=0)
        with torch.no_grad():
            ref = model(p["input_ids"], num_steps=cfg["verify"]["steps"], input_states=traj.states[0]).logits
        mine = huginn.coda_logits(model, traj.states[-1])
        verify["driver_vs_forward"].append({
            "prompt": p["id"],
            "steps": cfg["verify"]["steps"],
            "bitwise_equal": bool(torch.equal(mine, ref)),
            "max_abs_logit_diff": float((mine - ref).abs().max()),
            "max_abs_logit": float(ref.abs().max()),
        })
        log(f"verify {p['id']}: bitwise={verify['driver_vs_forward'][-1]['bitwise_equal']}, max diff={verify['driver_vs_forward'][-1]['max_abs_logit_diff']:.3e}")
    try:
        gen_cfg = GenerationConfig(
            max_new_tokens=cfg["verify"]["generate_new_tokens"], do_sample=False, use_cache=True,
            temperature=None, top_k=None, top_p=None, min_p=None, return_dict_in_generate=True,
            eos_token_id=65505, bos_token_id=65504, pad_token_id=65509,
        )
        ids = tokenizer.encode("The capital of France is", return_tensors="pt", add_special_tokens=True)
        t0 = time.time()
        gen = model.generate(ids, gen_cfg, tokenizer=tokenizer, num_steps=cfg["verify"]["generate_num_steps"])
        text = tokenizer.decode(gen.sequences[0], skip_special_tokens=False)
        verify["generate"] = {"ok": True, "text": text, "seconds": round(time.time() - t0, 1), "num_steps": cfg["verify"]["generate_num_steps"]}
        log(f"generate ok: {text!r}")
    except Exception as exc:  # recorded, not hidden: generation is not needed by the analysis path
        verify["generate"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
        log(f"generate FAILED: {verify['generate']['error']}")
    manifest["verification"] = verify
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    # --- 2. Trajectories ------------------------------------------------------------------------------------
    metrics: dict = {"prompts": {}}
    raw: dict[str, np.ndarray] = {}
    for p in prompts:
        entry: dict = {"category": p["category"], "n_tokens": len(p["tokens"]), "seeds": {}}
        final_states = []
        for seed in cfg["seeds"]["initial_state"]:
            t0 = time.time()
            traj = huginn.run_trajectory(model, p["input_ids"], num_steps=cfg["num_steps"], seed=seed)
            t_traj = time.time() - t0
            stats = trajectory_stats(traj.states)
            t0 = time.time()
            dec = decode_stats(model, traj.states, p["input_ids"])
            t_dec = time.time() - t0
            for k, v in {**stats, **dec}.items():
                raw[f"{p['id']}/seed{seed}/{k}"] = v
            seed_entry = {
                "seconds_trajectory": round(t_traj, 1),
                "seconds_decode": round(t_dec, 1),
                "relative_step": summarise(stats["relative_step"]),
                "consecutive_cosine": summarise(stats["consecutive_cosine"]),
                "update_cosine": summarise(stats["update_cosine"]),
                "state_norm": summarise(stats["state_norm"]),
                "coda_kl": summarise(dec["coda_kl"]),
                "lens_kl": summarise(dec["lens_kl"]),
                "coda_entropy": summarise(dec["coda_entropy"]),
                "coda_nll_mean": dec["coda_nll"].mean(axis=1).tolist(),
                "last_position_top1_by_step": [tokenizer.convert_ids_to_tokens([int(t)])[0] for t in dec["coda_top1"][:, -1]],
                "last_position_relative_step": stats["relative_step"][:, -1].tolist(),
                "last_position_coda_kl": dec["coda_kl"][:, -1].tolist(),
            }
            if seed == cfg["seeds"]["initial_state"][0]:
                seed_entry["perturbation"] = perturbation_stats(model, traj, cfg)
                if p["id"] in cfg["jacobian"]["prompts"]:
                    log(f"  {p['id']}: jacobian spectra")
                    seed_entry["jacobian"] = jacobian_stats(model, traj, cfg)
            entry["seeds"][str(seed)] = seed_entry
            final_states.append(traj.states)
            med = seed_entry["relative_step"]["median"]
            marks = [k for k in (8, 32, cfg["num_steps"]) if k <= len(med)]
            log(f"  {p['id']} seed {seed}: {cfg['num_steps']} steps in {t_traj:.0f}s, decode {t_dec:.0f}s, median rel step at "
                + ", ".join(f"{k}: {med[k - 1]:.5f}" for k in marks))
        if len(final_states) >= 2:  # path independence: distance between runs from two initial states, per step
            a, b = final_states[0][:, 0].double(), final_states[1][:, 0].double()
            gap = torch.linalg.vector_norm(a - b, dim=-1) / torch.linalg.vector_norm(a, dim=-1)
            entry["between_seeds_relative_distance"] = summarise(gap.numpy())
            raw[f"{p['id']}/between_seeds_relative_distance"] = gap.numpy()
        metrics["prompts"][p["id"]] = entry
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        np.savez_compressed(out_dir / "raw" / "states_metrics.npz", **raw)

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
