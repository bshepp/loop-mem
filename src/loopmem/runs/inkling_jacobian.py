"""Phase 3 step 6 on Inkling: Jacobian spectra of the pass maps (NOTES/plan_revision_proposal.md, section 4).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_jacobian configs/<run>.yaml

For some prompts of each category: the leading eigenvalues and singular values of the map pass k -> pass k+1 at
every operating point of the shipped run (``S_1`` read by pass 2, ``S_2`` read by pass 3), for one position with the
others held and, on short prompts, for the whole sequence; and the leading singular values of the product of all
the maps, which is what the loop as run does to a small change of its first state. See ``loopmem.jacobian.passes``.

Stated limits, recorded in every output: products are float32 (the library has no float64 path); routing is held at
the selection of the operating point; none of the operating points is a fixed point, so an eigenvalue above one
does not by itself mean growth under repetition.

Resumable: one json per prompt; a prompt whose json exists is skipped.
"""

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.jacobian.dense import spectrum_summary
from loopmem.jacobian.passes import pass_spectra
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import load_model, select_prompts, to_jsonable


def add_counts(entry: dict, near: float) -> None:
    """The counts the brief asks for, from the eigenvalues an Arnoldi run returned (the leading few, not all)."""
    if "real" in entry and entry["real"]:
        values = np.array(entry["real"]) + 1j * np.array(entry["imag"])
        entry["counts_among_returned"] = spectrum_summary(values, near=near)


def spectra_for_prompt(model, prompt: dict, cfg: dict, near: float) -> dict:
    """Spectra for one prompt at the configured pass count."""
    t0 = time.time()
    ids = torch.tensor(prompt["input_ids"])[None]
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
        states = loop.run(cfg["passes"])
    with inkling_loop.reference_experts(model):
        spectra = pass_spectra(loop, states, cfg["jacobian"], seed=cfg.get("seed", 0))
    for point in spectra["operating_points"].values():
        for entry in list(point["one_position"].values()) + ([point["full_sequence"]] if "full_sequence" in point else []):
            add_counts(entry, near)
    step = torch.linalg.vector_norm(states[1:] - states[:-1], dim=-1) / torch.linalg.vector_norm(states[:-1], dim=-1)
    return {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": ids.shape[1],
        "passes": cfg["passes"],
        "relative_step_at_measured_positions": {str(p): step[:, 0, p].tolist() for p in spectra["positions"]},
        **spectra,
        "seconds": round(time.time() - t0, 1),
    }


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    commit = git_commit()
    out_dir = Path(cfg["output_dir"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    near = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]["jacobian_near_unit_circle"]
    model, tokenizer, loaded_as = load_model(cfg)
    prompts = select_prompts(cfg, tokenizer)
    shipped = cfg["model"]["shipped_passes"]
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": commit,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"],
        "loaded_as": loaded_as,
        "jacobian": cfg["jacobian"],
        "near_unit_circle": near,
        "limits": [
            "Jacobian products are computed in float32 (the library has no float64 path); ARPACK runs in float64 on top of them",
            "routing is held at the selection of the operating point",
            "no operating point is a fixed point: an eigenvalue above one does not by itself mean growth under repetition",
        ],
        "extrapolation": None if cfg["passes"] == shipped else f"run at {cfg['passes']} passes; the checkpoint was trained at {shipped}: OUT OF DISTRIBUTION",
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts],
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "torch_threads": torch.get_num_threads()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(prompts)} prompts, {cfg['passes']} passes")
    for index, prompt in enumerate(prompts):
        target = out_dir / "prompts" / f"{prompt['id']}.json"
        if target.exists():
            continue
        record = spectra_for_prompt(model, prompt, cfg, near)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(prompts)}] {prompt['id']} ({record['n_tokens']} tokens): {record['seconds']:.0f}s")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
