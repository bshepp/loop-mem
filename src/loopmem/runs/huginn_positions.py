"""Phase 2 follow-up: at which position a prompt's slowest mode sits.

    uv run python -m loopmem.runs.huginn_positions configs/phase2_huginn_slow_modes.yaml

Huginn is causal: one recurrence moves the state at position p as a function of the states at positions up to p. The
Jacobian of the whole-sequence map is therefore block lower triangular, and its eigenvalues are those of the
one-position maps, position by position. Near the fixed point the step at position p shrinks per recurrence by the
largest eigenvalue modulus over the positions up to p. A prompt whose step shrinks more slowly than the leading
eigenvalue at its last position must hold a slower mode at an earlier position: the first one still moving late in
the run.

The config lists cases: a prompt, positions in it, and for each position the range predicted for the leading
eigenvalue modulus, written down from the pilot's step sizes before this script was run on the model. For each case
the trajectory is recomputed, the step at every position and recurrence is kept, and the leading eigenvalues of the
one-position map are computed at the listed positions and recurrences.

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


def analyse_case(model, input_ids: list[int], pieces: list[str], case: dict, cfg: dict) -> dict:
    """The trajectory of one prompt, the decay of its step at every position, and the leading eigenvalues of the
    one-position map at the case's positions."""
    c, j = cfg["trajectory"], cfg["jacobian"]
    ids = torch.tensor(input_ids)
    t0 = time.time()
    with torch.no_grad():
        states = huginn.bind(model, ids[None], seed=c["seed"]).run(c["num_steps"])[:, 0]
    steps = relative_steps(states)
    record: dict = {
        "id": case["prompt"],
        "n_tokens": len(input_ids),
        "seconds": {"trajectory": round(time.time() - t0, 1)},
        "relative_step": steps,
        "decay_by_position": [decay_summary(steps[:, p], c["floor"], c["rate_span"], c["settled_from"]) for p in range(len(input_ids))],
        "positions": {},
    }
    loop = huginn.bind(model, ids[None], seed=c["seed"], forward_ad=True)
    for position, predicted in case["positions"].items():
        entry: dict = {"token": pieces[position], "predicted_modulus": predicted, "jacobian": {}}
        for step in j["at_steps"]:
            t0 = time.time()
            base = states[step][None]
            op = jacobian_operator(loop.position_map(base, position), base[0, position].clone())
            result = arnoldi(op, j["k"], ncv=j["ncv"], tol=j["tol"], maxiter=j["maxiter"], seed=j.get("seed", 0))
            result["seconds"] = round(time.time() - t0, 1)
            result["relative_step_into_it"] = float(steps[step - 1, position])
            entry["jacobian"][f"step{step}"] = result
            log(f"{case['prompt']} position {position} at recurrence {step}: leading modulus {leading_modulus(result):.4f} ({result['seconds']:.0f}s)")
        record["positions"][str(position)] = entry
    return record


def leading_modulus(result: dict) -> float:
    if not result["n_returned"]:
        return float("nan")
    return float(np.abs(np.array(result["real"]) + 1j * np.array(result["imag"])).max())


def fmt(x, digits: int = 3) -> str:
    return "–" if x is None or x != x else f"{x:.{digits}f}"


def tables(records: list[dict], predicted_at: int | None = None) -> str:
    """One row per position analysed: the prediction, the eigenvalue found, the decay of the step there. The
    prediction is for the operating point at recurrence ``predicted_at`` (every recurrence when not given)."""
    header = ["prompt", "position", "token", "predicted leading modulus", "at recurrence", "leading moduli found", "Arnoldi converged",
              "inside the predicted range", "step shrinks per recurrence by (recent)", "over recurrences", "(settled)", "over recurrences"]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in records:
        for position, entry in r["positions"].items():
            decay = r["decay_by_position"][int(position)]
            recent, settled = decay["recent"], decay["settled"]
            lo, hi = entry["predicted_modulus"]
            for step, result in entry["jacobian"].items():
                moduli = sorted(np.abs(np.array(result["real"]) + 1j * np.array(result["imag"])), reverse=True)
                top = leading_modulus(result)
                row = [
                    r["id"], position, f"`{entry['token']!r}`", f"{fmt(lo)} to {fmt(hi)}", step.removeprefix("step"),
                    " ".join(fmt(float(m)) for m in moduli), "yes" if result["converged"] else "no",
                    "not predicted" if predicted_at not in (None, int(step.removeprefix("step"))) else "yes" if lo <= top <= hi else "NO",
                    fmt(recent["rate"]) if recent else "–", "{}–{}".format(*recent["recurrences"]) if recent else "–",
                    fmt(settled["rate"]) if settled else "–", "{}–{}".format(*settled["recurrences"]) if settled else "–",
                ]  # fmt: skip
                lines.append("| " + " | ".join(str(x) for x in row) + " |")
    text = "# Where the slow mode sits\n\nGenerated by `loopmem.runs.huginn_positions`. The predicted ranges are in the config and were committed before the run.\n\n"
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
        (out_dir / "tables.md").write_text(tables(done, cfg["jacobian"].get("predicted_at")), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
