"""Phase 2 follow-up: at which position a prompt's slowest mode sits, and what turns at a position that never settles.

    uv run python -m loopmem.runs.huginn_positions configs/phase2_huginn_slow_modes.yaml

Huginn is causal: one recurrence moves the state at position p as a function of the states at positions up to p. The
Jacobian of the whole-sequence map is therefore block lower triangular, and its eigenvalues are those of the
one-position maps, position by position. Near the fixed point the step at position p shrinks per recurrence by the
largest eigenvalue modulus over the positions up to p. A prompt whose step shrinks more slowly than the leading
eigenvalue at its last position must hold a slower mode at an earlier position: the first one still moving late in
the run. A position that keeps moving at a steady size, each step turned by a steady angle from the one before,
should show a complex pair of eigenvalues at the unit circle with that angle.

The config lists cases: a prompt, positions in it, and for each position what is predicted for the leading
eigenvalue (a range for its modulus, optionally one for its angle), written down from the pilot's trajectories
before this script was run on the model. For each case the trajectory is recomputed, the step at every position and
recurrence is kept, and the leading eigenvalues of the one-position map are computed at the listed positions and
operating points: the states at the listed recurrences and, for a case with ``mean_over``, the mean state over a
stretch of recurrences (for an orbit, the nearest thing to the fixed point it circles).

Resumable: one JSON per prompt under ``<output_dir>/prompts/``; ``tables.md`` is rewritten after every prompt.
"""

import json
import os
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


def lower_priority() -> None:
    """Below-normal priority, so that a run started next to a longer one takes the cores that one leaves idle."""
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(5)


def relative_steps(states: torch.Tensor) -> np.ndarray:
    """``[recurrences, positions]``: row n-1 is the size of the step into recurrence n over the size of the state."""
    step = torch.linalg.vector_norm(states[1:] - states[:-1], dim=-1) / torch.linalg.vector_norm(states[1:], dim=-1)
    return step.double().numpy()


def turning_angle(states: torch.Tensor, first: int, last: int) -> np.ndarray:
    """Per position: the angle in radians between consecutive steps, from the mean cosine over the steps into
    recurrences ``first..last``. A rotation by a fixed angle per recurrence in one plane gives that angle."""
    steps = (states[first:last + 1] - states[first - 1:last]).double()
    cosine = torch.nn.functional.cosine_similarity(steps[1:], steps[:-1], dim=-1).mean(0)
    return torch.arccos(cosine.clamp(-1.0, 1.0)).numpy()


def decay_rate(steps: np.ndarray, first: int, last: int) -> float | None:
    """Factor by which the step shrinks per recurrence over recurrences ``first..last`` (least squares on the log).
    ``steps[n - 1]`` is the step into recurrence n."""
    if last - first < 2:
        return None
    n = np.arange(first, last + 1)
    return float(np.exp(np.polyfit(n, np.log(steps[first - 1 : last]), 1)[0]))


def decay_summary(steps: np.ndarray, floor: float, span: int, settled_from: int) -> dict:
    """How fast the step at one position shrinks, clear of the float32 noise level.

    ``last_above_floor``: the last recurrence before the step first falls to ``floor``. ``recent``: the rate over the
    ``span`` recurrences up to there. ``settled``: the rate from recurrence ``settled_from`` to there, when that is at
    least ``span`` recurrences; a longer stretch averages over the beat of a complex pair of eigenvalues.
    """
    below = np.flatnonzero(steps <= floor)
    last = int(below[0]) if len(below) else len(steps)  # as a recurrence number: steps[last - 1] is the last one above
    out: dict = {"floor": floor, "last_above_floor": last, "recent": None, "settled": None}
    if last >= span + 1:
        out["recent"] = {"recurrences": [last - span, last], "rate": decay_rate(steps, last - span, last)}
    if last - settled_from >= span:
        out["settled"] = {"recurrences": [settled_from, last], "rate": decay_rate(steps, settled_from, last)}
    return out


def prediction(predicted) -> dict:
    """A position's prediction as ``{"modulus": [low, high], "angle": [low, high] or None}``; the config may give
    the modulus range alone as a list."""
    if isinstance(predicted, dict):
        return {"modulus": list(predicted["modulus"]), "angle": list(predicted["angle"]) if predicted.get("angle") else None}
    return {"modulus": list(predicted), "angle": None}


def leading(result: dict) -> tuple[float, float]:
    """Modulus of the leading eigenvalue and its angle in radians (0 to pi: a pair counts once)."""
    if not result["n_returned"]:
        return float("nan"), float("nan")
    values = np.array(result["real"]) + 1j * np.array(result["imag"])
    top = values[np.argmax(np.abs(values))]
    return float(abs(top)), float(abs(np.angle(top)))


def leading_modulus(result: dict) -> float:
    return leading(result)[0]


def analyse_case(model, input_ids: list[int], pieces: list[str], case: dict, cfg: dict) -> dict:
    """The trajectory of one prompt, the decay of its step at every position, and the leading eigenvalues of the
    one-position map at the case's positions and operating points."""
    c, j = cfg["trajectory"], cfg["jacobian"]
    ids = torch.tensor(input_ids)
    t0 = time.time()
    with torch.no_grad():
        states = huginn.bind(model, ids[None], seed=c["seed"]).run(c["num_steps"])[:, 0]
    steps = relative_steps(states)
    points = {f"step{step}": states[step] for step in case.get("at_steps", j["at_steps"])}  # a case may name its own
    if case.get("mean_over"):
        a, b = case["mean_over"]
        points[f"mean{a}-{b}"] = states[a : b + 1].mean(0)
    turning = turning_angle(states, c["num_steps"] - c["rate_span"], c["num_steps"])
    record: dict = {
        "id": case["prompt"],
        "n_tokens": len(input_ids),
        "predicted_at": case.get("predicted_at", f"step{j['predicted_at']}" if j.get("predicted_at") else None),
        "seconds": {"trajectory": round(time.time() - t0, 1)},
        "relative_step": steps,
        "decay_by_position": [decay_summary(steps[:, p], c["floor"], c["rate_span"], c["settled_from"]) for p in range(len(input_ids))],
        "positions": {},
    }
    loop = huginn.bind(model, ids[None], seed=c["seed"], forward_ad=True)
    for position, predicted in case["positions"].items():
        entry: dict = {
            "token": pieces[position],
            "predicted": prediction(predicted),
            "last_relative_step": float(steps[-1, position]),
            "turning_angle_late": float(turning[position]),
            "jacobian": {},
        }
        for label, point in points.items():
            t0 = time.time()
            base = point[None]
            op = jacobian_operator(loop.position_map(base, position), base[0, position].clone())
            result = arnoldi(op, j["k"], ncv=j["ncv"], tol=j["tol"], maxiter=j["maxiter"], seed=j.get("seed", 0))
            result["seconds"] = round(time.time() - t0, 1)
            entry["jacobian"][label] = result
            modulus, angle = leading(result)
            log(f"{case['prompt']} position {position} at {label}: leading modulus {modulus:.4f}, angle {angle:.3f} ({result['seconds']:.0f}s)")
        record["positions"][str(position)] = entry
    return record


def fmt(x, digits: int = 3) -> str:
    return "–" if x is None or x != x else f"{x:.{digits}f}"


def verdict(predicted: dict, result: dict) -> str:
    modulus, angle = leading(result)
    inside = predicted["modulus"][0] <= modulus <= predicted["modulus"][1]
    if predicted["angle"]:
        inside = inside and predicted["angle"][0] <= angle <= predicted["angle"][1]
    return "yes" if inside else "NO"


def tables(records: list[dict]) -> str:
    """One row per position and operating point: the prediction, the eigenvalue found, how the step behaves there.
    A prediction is for one operating point of its case (``predicted_at``), or for all when the case names none."""
    header = ["prompt", "position", "token", "predicted modulus", "predicted angle", "operating point", "leading moduli found",
              "angle of the leading one", "Arnoldi converged", "inside the prediction", "step shrinks per recurrence by (recent)",
              "over recurrences", "(settled)", "over recurrences", "step at the last recurrence", "angle between late steps"]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in records:
        for position, entry in r["positions"].items():
            decay = r["decay_by_position"][int(position)]
            recent, settled, predicted = decay["recent"], decay["settled"], entry["predicted"]
            still_moving = entry["last_relative_step"] > decay["floor"]
            for label, result in entry["jacobian"].items():
                moduli = sorted(np.abs(np.array(result["real"]) + 1j * np.array(result["imag"])), reverse=True)
                row = [
                    r["id"], position, f"`{entry['token']!r}`", "{} to {}".format(*(fmt(x) for x in predicted["modulus"])),
                    "{} to {}".format(*(fmt(x) for x in predicted["angle"])) if predicted["angle"] else "–",
                    label.replace("step", "recurrence ").replace("mean", "mean of recurrences "),
                    " ".join(fmt(float(m)) for m in moduli), fmt(leading(result)[1]), "yes" if result["converged"] else "no",
                    verdict(predicted, result) if r["predicted_at"] in (None, label) else "not predicted",
                    fmt(recent["rate"]) if recent else "–", "{}–{}".format(*recent["recurrences"]) if recent else "–",
                    fmt(settled["rate"]) if settled else "–", "{}–{}".format(*settled["recurrences"]) if settled else "–",
                    f"{entry['last_relative_step']:.1e}", fmt(entry["turning_angle_late"]) if still_moving else "–",
                ]  # fmt: skip
                lines.append("| " + " | ".join(str(x) for x in row) + " |")
    text = (
        "# Where the slow mode sits\n\nGenerated by `loopmem.runs.huginn_positions`. The predictions are in the config and were "
        "committed before the run. Angles are in radians (pi is a sign flip every recurrence; 2.09 is a turn of a third).\n\n"
    )
    text += "\n".join(lines) + "\n\n## Slowest late decay by position\n\n"
    text += "The step at each position, as the factor by which it shrinks per recurrence over the last stretch above the noise floor. "
    text += "A position whose rate is higher than that of every position before it holds a mode of its own.\n\n"
    for r in records:
        rates = [d["recent"]["rate"] if d["recent"] else None for d in r["decay_by_position"]]
        ends = [d["last_above_floor"] for d in r["decay_by_position"]]
        text += f"**{r['id']}** ({r['n_tokens']} tokens). Rate by position: " + " ".join(fmt(x) for x in rates) + "\n\n"
        text += "Last recurrence above the floor, by position: " + " ".join(str(x) for x in ends) + "\n\n"
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    raw_dir = out_dir / "prompts"
    raw_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    if cfg.get("low_priority"):
        lower_priority()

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
        "precision": "weights float32, forward float32, Jacobian products float32, Arnoldi float64",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")

    for case in cfg["cases"]:
        target = raw_dir / f"{case['prompt']}.json"
        if not target.exists():
            ids = tokenizer.encode(rows[case["prompt"]]["text"], add_special_tokens=True)
            record = analyse_case(model, ids, [tokenizer.decode([i]) for i in ids], case, cfg)
            target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        done = [json.loads((raw_dir / f"{c['prompt']}.json").read_text(encoding="utf-8")) for c in cfg["cases"] if (raw_dir / f"{c['prompt']}.json").exists()]
        (out_dir / "tables.md").write_text(tables(done), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
