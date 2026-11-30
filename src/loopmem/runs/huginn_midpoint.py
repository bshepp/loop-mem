"""Phase 2 check, made after the prediction run: where the state goes when it is started between the states it
moves among.

    uv run python -m loopmem.runs.huginn_midpoint configs/phase2_huginn_midpoint.yaml

Two pilot prompts never settle. For each, the prediction run (``huginn_positions``) took the mean state over 64 late
recurrences as the nearest thing to the fixed point the trajectory moves around, and computed the leading
eigenvalues of the one-position map there. On ``twohop-0155`` they came out as predicted: a complex pair just
outside the unit circle. On ``prose-0048`` they did not: a negative real eigenvalue of modulus 0.87, inside the
circle, from an Arnoldi run that had not converged, where a state that flips for ever between two values was
predicted to sit around a fixed point with modulus at least 1 (NOTES/decisions.md, D53).

An eigenvalue is a statement about what the map does to a state near that point, and that can be tried directly.
This run starts the model at the mean state, and at points on the line from there to a state on the orbit, and
follows it: does it leave or stay, how fast, and turning by what angle per recurrence. No Jacobian is needed for
that. When a run started at the mean ends at a fixed point, the leading eigenvalues there are computed as well.

It was designed after the predictions were scored, so it tests nothing in advance. What each outcome would mean is
written in D53 before the run.

Resumable: one JSON and one npz per case under ``<output_dir>/cases/``; ``tables.md`` is rewritten after every case.
"""

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import huginn
from loopmem.jacobian.operator import jacobian_operator
from loopmem.jacobian.passes import arnoldi
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.huginn_phase2 import to_jsonable
from loopmem.runs.huginn_positions import decay_rate, decay_summary, fmt, leading


@torch.no_grad()
def follow(loop, start: torch.Tensor, n: int, position: int, references: dict[str, torch.Tensor]) -> tuple[dict, torch.Tensor]:
    """``n`` recurrences from ``start`` (``[positions, hidden]``).

    Kept per recurrence, at ``position``: the relative step, the cosine between this step and the one before (nan
    for the first), and the relative distance to each reference: a state ``[positions, hidden]``, or a stack of
    states ``[m, positions, hidden]`` of which the nearest counts. Also the largest relative step over all
    positions. ``start_to_<name>`` is the distance of the start itself. Returns the arrays and the last state."""
    norm = torch.linalg.vector_norm
    refs = {name: (r if r.dim() == 3 else r[None])[:, position].double() for name, r in references.items()}

    def distances(x: torch.Tensor) -> dict:
        return {name: float((norm(r - x, dim=-1) / norm(r, dim=-1)).min()) for name, r in refs.items()}

    out: dict = {"relative_step": [], "largest_step": [], "cosine": [], **{f"to_{name}": [] for name in refs}}
    state, previous = start[None], None
    for _ in range(n):
        new = loop.step(state)
        step = (new - state)[0].double()
        size = norm(step, dim=-1) / norm(new[0].double(), dim=-1)
        out["relative_step"].append(float(size[position]))
        out["largest_step"].append(float(size.max()))
        out["cosine"].append(float("nan") if previous is None else float(torch.nn.functional.cosine_similarity(step[position], previous, dim=0)))
        for name, d in distances(new[0, position].double()).items():
            out[f"to_{name}"].append(d)
        previous, state = step[position], new
    arrays = {key: np.array(value) for key, value in out.items()}
    arrays.update({f"start_to_{name}": np.array(d) for name, d in distances(start[position].double()).items()})
    return arrays, state[0]


def summarise(arrays: dict, floor: float, window: list[int], span: int, orbit_tolerance: float) -> dict:
    """What a followed run did. ``early``: the factor by which the step changes per recurrence over the recurrences
    of ``window`` and the angle between consecutive steps there, given only if the step stays above ``floor``
    throughout. ``late``: the same factor over the last ``span`` recurrences above the floor. ``ends_at``: a fixed
    point (no position moves by more than ``floor``), the orbit (within ``orbit_tolerance`` of one of its states and
    still moving), or neither yet."""
    steps, (first, last) = arrays["relative_step"], window
    early = None
    if len(steps) >= last and (steps[first - 1 : last] > floor).all():
        cosine = float(np.mean(arrays["cosine"][first - 1 : last]))
        early = {"recurrences": [first, last], "rate": decay_rate(steps, first, last), "angle": float(np.arccos(np.clip(cosine, -1.0, 1.0)))}
    if arrays["largest_step"][-1] <= floor:
        ends_at = "a fixed point"
    elif arrays["to_orbit"][-1] <= orbit_tolerance:
        ends_at = "the orbit"
    else:
        ends_at = "neither yet"
    return {
        "start_to_mean": float(arrays["start_to_mean"]),
        "start_to_orbit": float(arrays["start_to_orbit"]),
        "first_step": float(steps[0]),
        "last_step": float(steps[-1]),
        "early": early,
        "late": decay_summary(steps, floor, span, 1)["recent"],
        "end_to_mean": float(arrays["to_mean"][-1]),
        "end_to_orbit": float(arrays["to_orbit"][-1]),
        "ends_at": ends_at,
    }


def analyse_case(model, input_ids: list[int], case: dict, cfg: dict) -> tuple[dict, dict]:
    """One prompt: its trajectory, then a followed run from each start ``mean + share * (orbit state - mean)``, where
    the orbit state is the last one of the trajectory. Share 0 is the mean itself; share 1 is on the orbit and has to
    stay there, which checks the procedure. Returns the record and the per-recurrence arrays."""
    c, f = cfg["trajectory"], cfg["follow"]
    ids, position = torch.tensor(input_ids), case["position"]
    t0 = time.time()
    with torch.no_grad():
        states = huginn.bind(model, ids[None], seed=c["seed"]).run(c["num_steps"])[:, 0]
    a, b = case["mean_over"]
    orbit = states[a : b + 1]
    mean = orbit.mean(0)
    loop = huginn.bind(model, ids[None], seed=c["seed"])
    record: dict = {"id": case["prompt"], "n_tokens": len(input_ids), "position": position, "mean_over": [a, b], "runs": {}}
    record["seconds"] = {"trajectory": round(time.time() - t0, 1)}
    raw: dict = {}
    for share in case["shares"]:
        t0 = time.time()
        arrays, end = follow(loop, mean + share * (states[-1] - mean), f["recurrences"], position, {"mean": mean, "orbit": orbit})
        summary = summarise(arrays, c["floor"], f["rate_window"], f["rate_span"], f["orbit_tolerance"])
        if share == 0 and summary["ends_at"] == "a fixed point" and cfg.get("jacobian"):
            j = cfg["jacobian"]
            jvp_loop = huginn.bind(model, ids[None], seed=c["seed"], forward_ad=True)
            op = jacobian_operator(jvp_loop.position_map(end[None], position), end[position].clone())
            result = arnoldi(op, j["k"], ncv=j["ncv"], tol=j["tol"], maxiter=j["maxiter"], seed=j.get("seed", 0))
            summary["jacobian_at_end"] = result
            log(f"{case['prompt']} position {position}, fixed point reached from the mean: leading modulus {leading(result)[0]:.4f}, angle {leading(result)[1]:.3f}")
        summary["seconds"] = round(time.time() - t0, 1)
        record["runs"][str(share)] = summary
        raw.update({f"share{share}/{key}": value for key, value in arrays.items()})
        early = summary["early"]
        log(
            f"{case['prompt']} position {position} from share {share}: step {summary['first_step']:.2e} -> {summary['last_step']:.2e}, "
            f"early rate {fmt(early['rate'] if early else None)}, ends at {summary['ends_at']} ({summary['seconds']:.0f}s)"
        )
    return record, raw


def response_along(plain, forward, base: torch.Tensor, position: int, direction: torch.Tensor, sizes: list[float]) -> dict:
    """What the map at one position does to a displacement of the state there along ``direction``, from ``base``
    (``[positions, hidden]``; the other positions stay at ``base``).

    ``linear``: the Jacobian's product with the unit direction, one forward-mode product, no Arnoldi. ``by_size``:
    the change of the output per unit of displacement, for displacements of ``sizes`` (shares of the length of the
    state at the position) in both senses. ``along`` is the component of either along the direction itself: -1 is a
    displacement returned with its sign flipped and its size kept, a modulus above 1 one that comes back larger.
    ``plain`` and ``forward`` are the same loop without and with the forward-mode attention backend."""
    norm = torch.linalg.vector_norm
    state = base[position]
    length = float(norm(state))
    u = direction.double() / norm(direction.double())
    op = jacobian_operator(forward.position_map(base[None], position), state.clone())
    linear = torch.as_tensor(op.matvec(u.numpy()))
    f = plain.position_map(base[None], position)
    rows = []
    with torch.no_grad():
        centre = f(state).double()
        for size in sizes:
            for sign in (1.0, -1.0):
                moved = f(state + (sign * size * length * u).to(state.dtype)).double()
                response = (moved - centre) / (sign * size * length)
                rows.append({
                    "size": sign * size,
                    "norm": float(norm(response)),
                    "along": float(response @ u),
                    "cosine_with_linear": float(torch.nn.functional.cosine_similarity(response, linear, dim=0)),
                    "relative_error": float(norm(response - linear) / norm(linear)),
                })  # fmt: skip
    return {"step_at_base": float(norm(centre - state.double()) / length), "linear": {"norm": float(norm(linear)), "along": float(linear @ u)}, "by_size": rows}


def response_case(model, input_ids: list[int], case: dict, cfg: dict) -> dict:
    """The response of the map at the case's position, at the mean state, along the direction from the mean to the
    last state of the trajectory (for a two-state cycle, the direction of the flip)."""
    c = cfg["trajectory"]
    ids, position = torch.tensor(input_ids), case["position"]
    with torch.no_grad():
        states = huginn.bind(model, ids[None], seed=c["seed"]).run(c["num_steps"])[:, 0]
    a, b = case["mean_over"]
    mean = states[a : b + 1].mean(0)
    plain = huginn.bind(model, ids[None], seed=c["seed"])
    forward = huginn.bind(model, ids[None], seed=c["seed"], forward_ad=True)
    offset = states[-1, position] - mean[position]
    out = response_along(plain, forward, mean, position, offset, cfg["response"]["sizes"])
    out.update({"id": case["prompt"], "position": position, "orbit_state_at": float(torch.linalg.vector_norm(offset) / torch.linalg.vector_norm(mean[position]))})
    log(f"{case['prompt']} position {position}: Jacobian product along the direction to the orbit {out['linear']['along']:+.3f} (length {out['linear']['norm']:.3f})")
    return out


def response_tables(records: list[dict]) -> str:
    header = ["prompt", "position", "displacement (share of the state's length)", "response per unit: length", "component along the direction",
              "cosine with the Jacobian's product", "relative difference from it"]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in records:
        lines.append(f"| {r['id']} | {r['position']} | infinitesimal: the Jacobian's product | {fmt(r['linear']['norm'])} | {fmt(r['linear']['along'])} | – | – |")
        for row in r["by_size"]:
            lines.append(f"| {r['id']} | {r['position']} | {row['size']:+.3f} | {fmt(row['norm'])} | {fmt(row['along'])} | {fmt(row['cosine_with_linear'])} | {fmt(row['relative_error'])} |")
    where = ", ".join(f"{r['id']} {fmt(r['orbit_state_at'], 4)}" for r in records)
    text = (
        "\n## The map at the mean state, along the direction to the orbit\n\nThe state at the position is moved from the mean state along the "
        "unit direction towards the orbit state, by the share of its length given, and the map at that position is applied. The response is the "
        "change of the output per unit of displacement. The first row of each prompt is the Jacobian's product with the direction: the response "
        "to a displacement small enough. A component of -1 along the direction is a displacement returned flipped at the same size. The orbit "
        f"state itself is at a displacement of: {where}. The map moves the mean state itself by (relative step): "
        + ", ".join(f"{r['id']} {fmt(r['step_at_base'], 4)}" for r in records) + ".\n\n"
    )
    return text + "\n".join(lines) + "\n"


def tables(records: list[dict]) -> str:
    header = ["prompt", "position", "start (share of the way from the mean to the orbit)", "start: distance to the mean", "to the nearest orbit state",
              "step at recurrence 1", "step changes per recurrence by (early)", "over recurrences", "angle between steps there",
              "(late)", "over recurrences", "step at the last recurrence", "end: distance to the mean", "to the nearest orbit state",
              "ends at", "leading eigenvalue there: modulus", "angle", "Arnoldi converged"]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in records:
        for share, s in r["runs"].items():
            early, late, jac = s["early"], s["late"], s.get("jacobian_at_end")
            row = [
                r["id"], r["position"], share, fmt(s["start_to_mean"], 4), fmt(s["start_to_orbit"], 4), f"{s['first_step']:.1e}",
                fmt(early["rate"]) if early else "–", "{}–{}".format(*early["recurrences"]) if early else "–", fmt(early["angle"]) if early else "–",
                fmt(late["rate"]) if late else "–", "{}–{}".format(*late["recurrences"]) if late else "–", f"{s['last_step']:.1e}",
                fmt(s["end_to_mean"], 4), fmt(s["end_to_orbit"], 4), s["ends_at"],
                fmt(leading(jac)[0]) if jac else "–", fmt(leading(jac)[1]) if jac else "–", ("yes" if jac["converged"] else "no") if jac else "–",
            ]  # fmt: skip
            lines.append("| " + " | ".join(str(x) for x in row) + " |")
    text = (
        "# Started between the states of an orbit\n\nGenerated by `loopmem.runs.huginn_midpoint`. Designed after the prediction run was "
        "scored (D53): it tests nothing in advance. The mean is the mean state over the recurrences named in the config; the orbit is the "
        "set of states over the same recurrences. Distances and steps are relative to the size of the state at the position. A rate above "
        "1 is a step that grows. Angles are in radians (pi is a sign flip every recurrence).\n\n"
    )
    return text + "\n".join(lines) + "\n"


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    raw_dir = out_dir / "cases"
    raw_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))

    snapshot = huginn.snapshot_dir()
    model = huginn.load_model(snapshot, dtype=getattr(torch, cfg["model"]["dtype"]), device=cfg["model"]["device"])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    rows = {}
    for line in Path(cfg["prompts"]["file"]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["id"]] = row
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_revision": huginn.HUGINN_REVISION,
        "reviewed_code_sha256": huginn.REVIEWED_SHA256,
        "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "cases": cfg["cases"],
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "torch_threads": torch.get_num_threads()},
        "precision": "weights float32, forward float32, steps and distances taken in float64, Jacobian products float32, Arnoldi float64",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")

    for case in cfg["cases"]:
        target = raw_dir / f"{case['prompt']}.json"
        if not target.exists():
            ids = tokenizer.encode(rows[case["prompt"]]["text"], add_special_tokens=True)
            record, raw = analyse_case(model, ids, case, cfg)
            np.savez_compressed(raw_dir / f"{case['prompt']}.npz", **raw)
            target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        if cfg.get("response") and not (raw_dir / f"{case['prompt']}.response.json").exists():
            ids = tokenizer.encode(rows[case["prompt"]]["text"], add_special_tokens=True)
            (raw_dir / f"{case['prompt']}.response.json").write_text(json.dumps(to_jsonable(response_case(model, ids, case, cfg))), encoding="utf-8", newline="\n")
        read = lambda suffix: [json.loads(q.read_text(encoding="utf-8")) for c in cfg["cases"] if (q := raw_dir / f"{c['prompt']}{suffix}").exists()]  # noqa: E731
        responses = read(".response.json")
        (out_dir / "tables.md").write_text(tables(read(".json")) + (response_tables(responses) if responses else ""), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
