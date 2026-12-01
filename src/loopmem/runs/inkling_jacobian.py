"""Phase 3 step 6 on Inkling: Jacobian spectra of the pass maps (NOTES/plan_revision_proposal.md, section 4).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_jacobian configs/<run>.yaml

For some prompts of each category: the leading eigenvalues and singular values of the map pass k -> pass k+1 at
every operating point of the shipped run (``S_1`` read by pass 2, ``S_2`` read by pass 3), for one position with the
others held and, on short prompts, for the whole sequence; and the leading singular values of the product of all
the maps, which is what the loop as run does to a small change of its first state. See ``loopmem.jacobian.passes``.

Stated limits, recorded in every output: products are float32 (the library has no float64 path); routing is held at
the selection of the operating point; none of the operating points is a fixed point, so an eigenvalue above one
does not by itself mean growth under repetition.

Mode-wise check (config section ``modes``, after arXiv 2610.18174): the state at one position is moved along a
leading eigenvector by a finite amount and the pass is run again. The response per unit of change is set next to
the Jacobian's prediction, and the experts the pass then selects next to those of the unedited pass. This says up
to what size of change the spectra describe the map, and where routing flips take over. The directions are kept in
``raw/<id>.npz`` for the subspace tests.

Resumable: one json per prompt; a prompt whose json exists is skipped. ``tables.md`` is rewritten at the end.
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
from loopmem.hooks.inkling_capture import run_recorded, step_recorded
from loopmem.jacobian.dense import spectrum_summary
from loopmem.jacobian.passes import pass_spectra
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, load_model, select_prompts, to_jsonable
from loopmem.runs.toy_summary import fmt, table


def add_counts(entry: dict, near: float) -> None:
    """The counts the brief asks for, from the eigenvalues an Arnoldi run returned (the leading few, not all)."""
    if "real" in entry and entry["real"]:
        values = np.array(entry["real"]) + 1j * np.array(entry["imag"])
        entry["counts_among_returned"] = spectrum_summary(values, near=near)


def real_directions(values: np.ndarray, vectors: np.ndarray, n: int, tolerance: float = 1e-9) -> list[dict]:
    """Unit real directions from the ``n`` leading eigenvalues: the real part of each eigenvector and, for a complex
    eigenvalue, the imaginary part as well (the two span the plane the pair turns in). The second member of a
    conjugate pair adds nothing and is skipped."""
    out, used = [], []
    for value, vector in zip(values, vectors):
        if any(abs(value - np.conj(other)) < 1e-6 * max(abs(value), 1e-12) for other in used) and abs(value.imag) > tolerance:
            continue
        if len(used) == n:
            break
        used.append(value)
        parts = [("real part", vector.real)] + ([("imaginary part", vector.imag)] if abs(value.imag) > tolerance else [])
        for name, part in parts:
            size = np.linalg.norm(part)
            if size > 1e-6:
                out.append({"eigenvalue": complex(value), "part": name, "direction": part / size})
    return out


def mode_checks(loop, states: torch.Tensor, records: list[dict], vectors: dict, cfg: dict) -> tuple[dict, dict]:
    """The mode-wise check at every operating point and position that has eigenvectors.

    ``records`` are those of the unedited run (``run_recorded``); ``vectors[point][position]`` is
    ``(eigenvalues, eigenvectors)``; ``cfg`` has ``eigenvalues`` (how many leading ones to follow) and ``sizes``
    (the change, as a share of the length of the state at that position). Call inside ``reference_experts``.
    Returns the checks and the directions used, ``{"S1/position5": [directions, 2 * hidden]}``.
    """
    out, kept = {}, {}
    for point, by_position in vectors.items():
        k = int(point.removeprefix("S"))  # the state of pass k, read by pass k + 1
        index = k - loop.first_pass
        out[point] = {}
        for position, (values, eigenvectors) in by_position.items():
            p = int(position)
            x = states[index, 0, p]
            scale = float(torch.linalg.vector_norm(x))
            f = loop.position_map(states[index], p)
            clean_next, clean_experts = states[index + 1][0, p], records[index + 1]["experts"][:, 0, p]
            rows = []
            directions = real_directions(values, eigenvectors, cfg["eigenvalues"])
            for d in directions:
                u = torch.as_tensor(d["direction"], dtype=x.dtype, device=x.device)
                linear = torch.func.jvp(f, (x,), (u,))[1].detach()
                by_size = {}
                for size in cfg["sizes"]:
                    moved = states[index].clone()
                    moved[0, p] += size * scale * u
                    with torch.no_grad():
                        new_state, record = step_recorded(loop, moved, k)
                    response = (new_state[0, p] - clean_next) / (size * scale)
                    experts = record["experts"][:, 0, p]
                    kept_experts = (clean_experts[:, :, None] == experts[:, None, :]).any(-1)  # [layers, top_k]
                    by_size[size] = {
                        "relative_error": float(torch.linalg.vector_norm(response - linear) / torch.linalg.vector_norm(linear)),
                        "cosine": float(torch.nn.functional.cosine_similarity(response, linear, dim=0)),
                        "gain": float(torch.linalg.vector_norm(response)),
                        "experts_changed": float(1 - kept_experts.float().mean()),
                        "layers_with_a_changed_expert": int((~kept_experts.all(-1)).sum()),
                    }
                rows.append(
                    {
                        "eigenvalue": [d["eigenvalue"].real, d["eigenvalue"].imag],
                        "modulus": abs(d["eigenvalue"]),
                        "part": d["part"],
                        "state_coordinate": float(u @ x) / scale,  # how much of the state already lies along the direction
                        "linear_gain": float(torch.linalg.vector_norm(linear)),
                        "by_size": by_size,
                    }
                )
            out[point][position] = rows
            if directions:
                kept[f"{point}/position{position}"] = np.stack([d["direction"] for d in directions]).astype(np.float32)
    return out, kept


def spectra_for_prompt(model, prompt: dict, cfg: dict, near: float) -> tuple[dict, dict]:
    """Spectra for one prompt at the configured pass count, and with a ``modes`` section in the config the mode-wise
    check. Returns the record and the directions followed (empty without ``modes``)."""
    t0 = time.time()
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))[None]
    modes = cfg.get("modes")
    with torch.no_grad():
        loop = inkling_loop.bind(model, ids)
        states, records = run_recorded(loop, cfg["passes"])
    checks, directions = None, {}
    with inkling_loop.reference_experts(model):
        spectra = pass_spectra(loop, states, cfg["jacobian"], seed=cfg.get("seed", 0), vectors=bool(modes))
        vectors: dict = {}
        for name, point in spectra["operating_points"].items():
            for position, entry in point["one_position"].items():
                found = entry.pop("vectors", None)
                if found is not None and len(found):
                    vectors.setdefault(name, {})[position] = (np.array(entry["real"]) + 1j * np.array(entry["imag"]), found)
        if modes:
            checks, directions = mode_checks(loop, states, records, vectors, modes)
    for point in spectra["operating_points"].values():
        for entry in list(point["one_position"].values()) + ([point["full_sequence"]] if "full_sequence" in point else []):
            add_counts(entry, near)
    step = torch.linalg.vector_norm(states[1:] - states[:-1], dim=-1) / torch.linalg.vector_norm(states[:-1], dim=-1)
    record = {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": ids.shape[1],
        "passes": cfg["passes"],
        "relative_step_at_measured_positions": {str(p): step[:, 0, p].tolist() for p in spectra["positions"]},
        **spectra,
        "seconds": round(time.time() - t0, 1),
    }
    if checks is not None:
        record["mode_checks"] = checks
    return record, directions


def tables(records: list[dict], near: float) -> str:
    """The run as tables: spectra of the single maps, singular values of the product, and the mode-wise check."""
    moduli = lambda e: " ".join(fmt(float(m), 3) for m in np.abs(np.array(e.get("real", [])) + 1j * np.array(e.get("imag", []))))  # noqa: E731
    singular = lambda e: " ".join(fmt(float(v), 3) for v in e["singular_values"]) or "not converged"  # noqa: E731
    spectra, products, checks = [], [], []
    for r in records:
        for name, point in r["operating_points"].items():
            maps = [(f"one position ({p})", e) for p, e in point["one_position"].items()] + ([("whole sequence", point["full_sequence"])] if "full_sequence" in point else [])
            for label, e in maps:
                counts = e.get("counts_among_returned", {})
                spectra.append(
                    [r["id"], r["n_tokens"], f"{name}, read by {point['reads']}", label, e["dim"], "yes" if e.get("converged") else "no", moduli(e),
                     counts.get("above_1", "–"), counts.get("above_0.9", "–"), counts.get("complex_near_unit_circle", "–"), counts.get("real_near_plus_1", "–"),
                     singular(e), fmt(e["seconds"] / 60, 1)]
                )  # fmt: skip
        product = r["product_of_all_passes"]
        for label, e in [(f"one position ({p})", e) for p, e in product["one_position"].items()] + ([("whole sequence", product["full_sequence"])] if "full_sequence" in product else []):
            products.append([r["id"], f"{e['from']} to {e['to']}", label, singular(e)])
        for name, by_position in r.get("mode_checks", {}).items():
            for position, rows in by_position.items():
                for row in rows:
                    for size, at in row["by_size"].items():
                        checks.append(
                            [r["id"], name, position, f"{fmt(row['modulus'], 3)} ({row['part']})", fmt(row["state_coordinate"], 3), fmt(row["linear_gain"], 3),
                             size, fmt(at["gain"], 3), fmt(at["cosine"], 3), fmt(at["relative_error"], 3), fmt(at["experts_changed"], 3), at["layers_with_a_changed_expert"]]
                        )  # fmt: skip
    text = (
        f"# Jacobian spectra of the pass maps\n\nGenerated by `loopmem.runs.inkling_jacobian`. {len(records)} prompts. Products are float32; "
        "routing is held at the selection of the operating point; no operating point is a fixed point, so an eigenvalue above one does "
        f"not by itself mean growth under repetition. Counts are among the eigenvalues returned; near means within {near} of the unit circle "
        "(frozen).\n\n## Single maps\n\n"
    )
    text += table(
        ["prompt", "tokens", "operating point", "map", "dimension", "Arnoldi converged", "moduli of the leading eigenvalues", "above 1", "above 0.9",
         "complex near the unit circle", "real near +1", "leading singular values", "minutes"],
        spectra,
    )  # fmt: skip
    text += "\n## Product of all the passes\n\nWhat the loop as run does to a small change of its first state.\n\n"
    text += table(["prompt", "from, to", "map", "leading singular values"], products)
    if checks:
        text += (
            "\n## Mode-wise check\n\nThe state at one position is moved along a leading eigenvector by a share of its length and the pass run "
            "again. The gain is the size of the response per unit of change, to be set against the Jacobian's; the relative error is the "
            "distance between the two responses over the size of the Jacobian's. Experts changed: the share of the unedited pass's experts at "
            "that position that the pass no longer selects.\n\n"
        )
        text += table(
            ["prompt", "operating point", "position", "eigenvalue modulus (direction)", "state's coordinate along it", "gain predicted by the Jacobian",
             "size of the change", "gain found", "cosine with the prediction", "relative error", "experts changed", "layers with a changed expert"],
            checks,
        )  # fmt: skip
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    commit = git_commit()
    out_dir = Path(cfg["output_dir"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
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
        "host": {
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "device": str(device_of(model)),
            "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(prompts)} prompts, {cfg['passes']} passes")
    for index, prompt in enumerate(prompts):
        target = out_dir / "prompts" / f"{prompt['id']}.json"
        if target.exists():
            continue
        record, directions = spectra_for_prompt(model, prompt, cfg, near)
        if directions:
            np.savez_compressed(out_dir / "raw" / f"{prompt['id']}.npz", **directions)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(prompts)}] {prompt['id']} ({record['n_tokens']} tokens): {record['seconds']:.0f}s")
    done = [json.loads((out_dir / "prompts" / f"{p['id']}.json").read_text(encoding="utf-8")) for p in prompts if (out_dir / "prompts" / f"{p['id']}.json").exists()]
    (out_dir / "tables.md").write_text(tables(done, near), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
