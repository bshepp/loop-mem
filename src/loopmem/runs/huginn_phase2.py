"""Phase 2: Huginn replication (LOOPMEM.md Phase 2; NOTES/plan_revision_proposal.md section 4).

    uv run python -m loopmem.runs.huginn_phase2 configs/phase2_huginn_local.yaml

One long trajectory per prompt gives every shorter step count. For each prompt: the trajectory and a twin from a
slightly perturbed initial state; per-position metrics at chosen steps; the trajectory class at every window, with the
frozen thresholds; coda-lens and logit-lens decodes at chosen steps; for some prompts a second initial state (path
independence). On a subset: the perturbation ratio under every choice the literature leaves open, the state-swap and
injection-swap tests, and leading Jacobian eigenvalues.

Resumable: one JSON per prompt under ``<output_dir>/prompts/``; a prompt whose file exists is skipped. The pooled
``metrics.json`` is rewritten after every prompt.

The model runs on the device and in the precision the config names. Statistics are always taken on a float32 copy
of the states; Jacobian products are refused in half precision (LOOPMEM.md section 4). With ``trajectory.series``
the step and the cosine to a later state are also kept for every recurrence and position, one npz per prompt under
``<output_dir>/series/``, so that a detector that reads the whole course of a run can be applied afterwards.
"""

import json
import platform
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.sparse.linalg import ArpackNoConvergence, eigs

from loopmem.hooks import huginn
from loopmem.jacobian.operator import jacobian_operator
from loopmem.metrics.classify import load_thresholds
from loopmem.metrics.perturbation import random_perturbation
from loopmem.metrics.run_analysis import analyse_run
from loopmem.metrics.trajectory import kl_consecutive, relative_step
from loopmem.runs.common import file_sha256, git_commit, log, memory_line


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def select_prompts(cfg: dict, tokenizer) -> list[dict]:
    """A fixed number of prompts per category, in round-robin order so that a partial run is balanced."""
    c = cfg["prompts"]
    rows = [json.loads(line) for line in Path(c["file"]).read_text(encoding="utf-8").splitlines()]
    by_category: dict[str, list] = {}
    for row in rows:
        row["input_ids"] = tokenizer.encode(row["text"], add_special_tokens=True)
        if len(row["input_ids"]) <= c["max_tokens"]:
            by_category.setdefault(row["category"], []).append(row)
    rng = random.Random(c["seed"])
    chosen = {k: rng.sample(v, min(c["per_category"], len(v))) for k, v in by_category.items()}
    ordered = []
    for i in range(c["per_category"]):
        ordered += [v[i] for v in chosen.values() if i < len(v)]
    return ordered[: c.get("limit")]  # ``limit``: the first prompts of that order, for a short run on the same ones


def device_of(model) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def run_with_twin(loop, twin_start: torch.Tensor, num_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The trajectory of ``loop`` and that of the same prompt from ``twin_start``, run as one batch of two.

    The two rows do not see each other, so each is the trajectory it would be alone, to the round-off of a
    batched product; on a GPU the pair costs little more than one. Returns two tensors
    ``[num_steps + 1, positions, width]`` that do not share memory."""
    both = huginn.HuginnLoop(loop.model, loop.injected.expand(2, -1, -1), torch.cat([loop.start, twin_start]))
    state = both.start
    own, twin = [state[0].clone()], [state[1].clone()]
    for _ in range(num_steps):
        state = both.step(state)
        own.append(state[0].clone())
        twin.append(state[1].clone())
    states = torch.stack(own)
    del own
    return states, torch.stack(twin)


@torch.no_grad()
def step_and_cosine_series(states: torch.Tensor, finals: list[int]) -> dict:
    """For every recurrence and position: the relative step, and one minus the cosine between the state and the
    state after ``n`` recurrences, for each ``n`` in ``finals`` that the run reaches. float32 arrays,
    ``relative_step`` ``[steps, positions]`` and ``one_minus_cosine_to_<n>`` ``[n, positions]`` (states 0 to n - 1).

    One minus the cosine is taken as half the squared distance between the two unit vectors: near a cosine of 1
    that keeps the digits a float32 cosine would lose."""
    states = states.float()
    out = {"relative_step": relative_step(states).cpu().numpy().astype(np.float32)}
    unit = states / torch.linalg.vector_norm(states, dim=-1, keepdim=True)
    for n in finals:
        if n < states.shape[0]:
            distance = torch.linalg.vector_norm(unit[:n] - unit[n], dim=-1).double()
            out[f"one_minus_cosine_to_{n}"] = (0.5 * distance.square()).cpu().numpy().astype(np.float32)
    return out


@torch.no_grad()
def decode_at(model, states: torch.Tensor, steps: list[int], input_ids: torch.Tensor, answer_id: int | None) -> dict:
    """Coda-lens and logit-lens summaries at the given steps and KL from the step before each. ``states`` is
    ``[steps + 1, positions, width]``. Everything is per position; the vocabulary axis is never kept."""
    targets = input_ids[1:]
    out = {k: [] for k in ("coda_kl", "lens_kl", "coda_top1", "lens_top1", "coda_entropy", "coda_nll", "answer_probability", "answer_is_top1")}
    cache: dict[int, tuple] = {}

    def log_probs(step: int) -> tuple:
        if step not in cache:
            state = states[step][None]
            cache.clear() if len(cache) > 3 else None
            cache[step] = (
                torch.log_softmax(huginn.coda_logits(model, state)[0].double(), dim=-1),
                torch.log_softmax(huginn.logit_lens(model, state)[0].double(), dim=-1),
            )
        return cache[step]

    for step in steps:
        prev_coda, prev_lens = log_probs(step - 1)
        coda, lens = log_probs(step)
        out["coda_kl"].append(kl_consecutive(torch.stack([prev_coda, coda]))[0].cpu().numpy())
        out["lens_kl"].append(kl_consecutive(torch.stack([prev_lens, lens]))[0].cpu().numpy())
        out["coda_top1"].append(coda.argmax(-1).cpu().numpy())
        out["lens_top1"].append(lens.argmax(-1).cpu().numpy())
        out["coda_entropy"].append(-(coda.exp() * coda).sum(-1).cpu().numpy())
        out["coda_nll"].append(-coda[:-1].gather(-1, targets[:, None])[:, 0].cpu().numpy())
        if answer_id is not None:
            out["answer_probability"].append(float(coda[-1, answer_id].exp()))
            out["answer_is_top1"].append(bool(coda[-1].argmax() == answer_id))
    return {k: np.stack(v) if k not in ("answer_probability", "answer_is_top1") else v for k, v in out.items() if len(v)}


@torch.no_grad()
def perturbation_table(loop, states: torch.Tensor, cfg: dict, seed: int) -> list[dict]:
    """Per-recurrence contraction of a random perturbation under every choice arXiv 2609.19934 leaves open:
    where it is injected, how large it is, which positions it touches, and over how many recurrences it is followed."""
    c = cfg["perturbation"]
    rows = []
    for inject in c["inject_at_steps"]:
        for eps in c["rel_eps"]:
            for where in c["positions"]:
                base = states[inject][None]
                delta = random_perturbation(base, eps, generator(seed + inject))
                if where == "last":
                    delta[:, :-1] = 0.0
                x, size = base + delta, float(torch.linalg.vector_norm(delta))
                ratios = {}
                for g in range(1, max(c["horizons"]) + 1):
                    x = loop.step(x)
                    if g in c["horizons"]:
                        whole = float(torch.linalg.vector_norm(x - states[inject + g][None])) / size
                        ratios[g] = {"ratio_to_initial": whole, "per_recurrence": whole ** (1.0 / g)}
                rows.append({"inject_at_step": inject, "rel_eps": eps, "positions": where, "by_horizon": ratios})
    return rows


@torch.no_grad()
def swap_tests(model, receiver, donor, receiver_states: torch.Tensor, donor_states: torch.Tensor, cfg: dict) -> dict:
    """Stored or recomputed? Two prompts of equal length. After step k the receiver gets either the donor's *state*
    (and keeps its own injected input) or the donor's *injected input* (and keeps its own state). The output is then
    followed: does it return to the receiver's own answer, or go over to the donor's?"""
    c = cfg["swap"]
    k = c["at_step"]
    own_final = huginn.coda_logits(model, receiver_states[-1][None])[0, -1].argmax()
    donor_final = huginn.coda_logits(model, donor_states[-1][None])[0, -1].argmax()
    out = {"at_step": k, "own_and_donor_answers_differ": bool(own_final != donor_final), "state_swap": [], "injection_swap": []}
    runs = {
        "state_swap": (donor_states[k][None].clone(), receiver.injected),
        "injection_swap": (receiver_states[k][None].clone(), donor.injected),
    }
    for label, (state, injected) in runs.items():
        for g in range(1, c["follow_steps"] + 1):
            state = huginn.core_step(model, state, injected)
            top1 = huginn.coda_logits(model, state)[0, -1].argmax()
            own, other = receiver_states[min(k + g, receiver_states.shape[0] - 1)], donor_states[min(k + g, donor_states.shape[0] - 1)]
            out[label].append(
                {
                    "steps_after": g,
                    "top1_is_own_final": bool(top1 == own_final),
                    "top1_is_donor_final": bool(top1 == donor_final),
                    "relative_distance_to_own_state": float(torch.linalg.vector_norm(state[0] - own) / torch.linalg.vector_norm(own)),
                    "relative_distance_to_donor_state": float(torch.linalg.vector_norm(state[0] - other) / torch.linalg.vector_norm(other)),
                }
            )
    return out


def jacobian_eigenvalues(model, input_ids: torch.Tensor, states: torch.Tensor, cfg: dict, seed: int) -> dict:
    """Leading eigenvalues by Arnoldi: of the one-step map at the last position with the others frozen, and of the
    full-sequence map. Unconverged runs are recorded as such with whatever eigenvalues ARPACK returns."""
    c = cfg["jacobian"]
    if states.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"Jacobian products are computed in float32 or float64 (LOOPMEM.md section 4), not {states.dtype}")
    loop = huginn.bind(model, input_ids[None], seed=seed, forward_ad=True)
    out = {}
    for step in c["at_steps"]:
        base = states[step][None]
        maps = {"one_position": (loop.position_map(base, base.shape[1] - 1), base[0, -1].clone())}
        if base.shape[1] <= c["full_sequence_max_tokens"]:
            maps["full_sequence"] = (loop.step, base.clone())
        entry = {}
        for label, (f, point) in maps.items():
            t0 = time.time()
            op = jacobian_operator(f, point)
            v0 = np.random.default_rng(seed).standard_normal(op.shape[1])
            try:
                values = eigs(op, k=c["k"], which="LM", v0=v0, ncv=c["ncv"], tol=c["tol"], maxiter=c["maxiter"], return_eigenvectors=False)
                converged = True
            except ArpackNoConvergence as exc:
                values, converged = exc.eigenvalues, False
            values = values[np.argsort(-np.abs(values), kind="stable")]
            entry[label] = {
                "dim": int(op.shape[1]),
                "converged": converged,
                "n_returned": int(len(values)),
                "real": values.real.tolist(),
                "imag": values.imag.tolist(),
                "seconds": round(time.time() - t0, 1),
            }
        out[f"step{step}"] = entry
    return out


@torch.no_grad()
def analyse_prompt(model, prompt: dict, cfg: dict, thresholds, answer_id: int | None, second_seed: bool) -> tuple:
    """Everything recorded for one prompt. Returns ``(record, loop, states)``; the caller keeps the loop and the
    states only as long as a later section needs them."""
    c = cfg["trajectory"]
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))
    t0 = time.time()
    loop = huginn.bind(model, ids[None], seed=c["seed"])
    nudge = random_perturbation(loop.start, c["twin_rel_eps"], generator(c["seed"] + 1))
    if c.get("twin_in_batch"):
        states, twin_states = run_with_twin(loop, loop.start + nudge, c["num_steps"])
    else:
        twin = huginn.bind(model, ids[None], start=loop.start + nudge)
        states, twin_states = loop.run(c["num_steps"])[:, 0], twin.run(c["num_steps"])[:, 0]
    # statistics on a float32 copy: the same tensors when the model runs in float32
    run = analyse_run(
        states.float(), twin_states.float(), first_pass=0, report_passes=c["report_steps"], windows=c["windows"], thresholds=thresholds
    )
    del twin_states
    seconds_run = time.time() - t0
    t0 = time.time()
    decoded = decode_at(model, states, c["decode_steps"], ids, answer_id)
    record = {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": len(prompt["input_ids"]),
        "report_steps": c["report_steps"],
        "decode_steps": c["decode_steps"],
        "seconds": {"trajectories": round(seconds_run, 1), "decode": round(time.time() - t0, 1)},
        "device": str(states.device),
        "twin_in_batch": bool(c.get("twin_in_batch")),
        "relative_step": run["relative_step"],
        "update_cosine": run["update_cosine"],
        "state_norm": run["state_norm"],
        "twin_distance": run["twin_distance"],
        "statistics": run["statistics"],
        "labels": {w: v.tolist() for w, v in run["labels"].items()},
        "rules_met": {w: {name: holds.tolist() for name, holds in rules.items()} for w, rules in run["rules_met"].items()},
        **decoded,
    }
    if second_seed:
        other = huginn.bind(model, ids[None], seed=c["second_seed"]).run(c["num_steps"])[:, 0]
        rows = [p for p in c["report_steps"] if p < states.shape[0]]
        own, far = states[rows].float(), other[rows].float()
        distance = torch.linalg.vector_norm(own - far, dim=-1) / torch.linalg.vector_norm(own, dim=-1)
        record["second_seed"] = {
            "report_steps": rows,
            "relative_distance": distance.double().cpu().numpy(),
            "same_final_top1": bool(
                (huginn.coda_logits(model, states[-1][None]).argmax(-1) == huginn.coda_logits(model, other[-1][None]).argmax(-1)).all()
            ),
        }
        del other
    return record, loop, states


def attempt(record: dict, name: str, compute) -> None:
    """Run one optional section and time it. A failure is written into the record under ``errors`` and the run goes
    on: an unattended run should not lose its trajectories to a side measurement."""
    t0 = time.time()
    try:
        record[name] = compute()
    except Exception as exc:  # noqa: BLE001
        record.setdefault("errors", {})[name] = f"{type(exc).__name__}: {exc}"
        log(f"{record.get('id', '?')}: {name} failed: {type(exc).__name__}: {exc}")
    record["seconds"][name] = round(time.time() - t0, 1)


def sections_on_disk(records: list[dict]) -> dict[str, dict[str, int]]:
    """Per category, how many finished prompts already carry (or tried and failed) each optional section, so that a
    resumed run does not spend its budget of slow sections a second time."""
    counts: dict[str, dict[str, int]] = {"perturbation": {}, "jacobian": {}}
    for r in records:
        for name, by_category in counts.items():
            if name in r or name in r.get("errors", {}):
                by_category[r["category"]] = by_category.get(r["category"], 0) + 1
    return counts


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        value = float(x)
        return None if value != value or value in (float("inf"), float("-inf")) else float(f"{value:.6g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def pool(records: list[dict]) -> dict:
    """Pooled summaries over all positions of all prompts, the begin-text position left out."""
    if not records:
        return {}
    array = lambda r, key: np.array(r[key], dtype=float)[:, 1:]  # [steps, positions without the first]
    steps = records[0]["report_steps"]
    out = {"n_prompts": len(records), "n_positions": int(sum(r["n_tokens"] - 1 for r in records)), "report_steps": steps}
    for key in ("relative_step", "update_cosine", "state_norm", "twin_distance"):
        pooled = np.concatenate([array(r, key) for r in records], axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a step with no value yet (all NaN) stays NaN, quietly
            out[key] = {
                "median": np.nanmedian(pooled, axis=1).tolist(),
                "mean": np.nanmean(pooled, axis=1).tolist(),
                "p90": np.nanquantile(pooled, 0.9, axis=1).tolist(),
                "max": np.nanmax(pooled, axis=1).tolist(),
            }
    decode_steps = records[0]["decode_steps"]
    out["decode_steps"] = decode_steps
    for key in ("coda_kl", "lens_kl", "coda_entropy"):
        pooled = np.concatenate([array(r, key) for r in records], axis=1)
        out[key] = {"median": np.median(pooled, axis=1).tolist(), "max": pooled.max(axis=1).tolist()}
    agree = np.concatenate([(np.array(r["coda_top1"]) == np.array(r["lens_top1"]))[:, 1:] for r in records], axis=1)
    out["coda_and_logit_lens_same_top1"] = agree.mean(axis=1).tolist()
    final = np.concatenate([(np.array(r["coda_top1"]) == np.array(r["coda_top1"])[-1])[:, 1:] for r in records], axis=1)
    out["top1_already_final"] = final.mean(axis=1).tolist()

    classes: dict = {}
    for r in records:
        for window, labels in r["labels"].items():
            # A long steady drift has a small relative step and takes the label converged; counted here so that the
            # label cannot hide it (see the Phase 1 summary).
            entry = classes.setdefault(str(window), {"all": {}, "by_category": {}, "labelled_converged_and_meets_drift_rule": 0})
            drift = r["rules_met"][window]["drifting"]
            entry["labelled_converged_and_meets_drift_rule"] += sum(a == "converged" and b for a, b in zip(labels[1:], drift[1:]))
            for label in labels[1:]:
                entry["all"][label] = entry["all"].get(label, 0) + 1
                by = entry["by_category"].setdefault(r["category"], {})
                by[label] = by.get(label, 0) + 1
    out["classes_by_window"] = classes

    answers: dict = {}
    for r in records:
        if "answer_is_top1" in r:
            entry = answers.setdefault(r["category"], {"n": 0, "correct": np.zeros(len(decode_steps)), "probability": np.zeros(len(decode_steps))})
            entry["n"] += 1
            entry["correct"] += np.array(r["answer_is_top1"], dtype=float)
            entry["probability"] += np.array(r["answer_probability"], dtype=float)
    out["first_answer_token"] = {
        k: {"n": v["n"], "top1_accuracy": (v["correct"] / v["n"]).tolist(), "mean_probability": (v["probability"] / v["n"]).tolist()}
        for k, v in answers.items()
    }
    seconds = [r for r in records if "second_seed" in r]
    if seconds:
        distance = np.concatenate([np.array(r["second_seed"]["relative_distance"], dtype=float)[:, 1:] for r in seconds], axis=1)
        out["second_seed"] = {
            "n_prompts": len(seconds),
            "report_steps": seconds[0]["second_seed"]["report_steps"],
            "relative_distance_median": np.median(distance, axis=1).tolist(),
            "relative_distance_max": distance.max(axis=1).tolist(),
            "same_final_top1_everywhere": sum(r["second_seed"]["same_final_top1"] for r in seconds),
        }
    return out


def write_pooled(raw_dir: Path, out_dir: Path) -> None:
    done = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(raw_dir.glob("*.json"))]
    (out_dir / "metrics.json").write_text(json.dumps(to_jsonable(pool(done)), indent=1), encoding="utf-8", newline="\n")


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    raw_dir = out_dir / "prompts"  # per-prompt records are small (no states) and are committed with the run
    raw_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    thresholds = load_thresholds(Path("thresholds.yaml"))  # refuses to run before the freeze

    snapshot = huginn.snapshot_dir()
    t0 = time.time()
    model = huginn.load_model(snapshot, dtype=getattr(torch, cfg["model"]["dtype"]), device=cfg["model"]["device"])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    log(f"model loaded in {time.time() - t0:.0f}s")
    prompts = select_prompts(cfg, tokenizer)
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_revision": huginn.HUGINN_REVISION,
        "reviewed_code_sha256": huginn.REVIEWED_SHA256,
        "thresholds_yaml_sha256": file_sha256(Path("thresholds.yaml")),
        "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts],
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "device": str(device_of(model)),
            "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None,
        },
        "precision": f"weights {cfg['model']['dtype']}, forward {cfg['model']['dtype']}, statistics float32, decoded distributions float64",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(prompts)} prompts, {sum(len(p['input_ids']) for p in prompts)} tokens, {cfg['trajectory']['num_steps']} steps each")

    extras = cfg["extras"]
    on_disk = sections_on_disk([json.loads(p.read_text(encoding="utf-8")) for p in raw_dir.glob("*.json")])
    perturbed, with_jacobian = on_disk["perturbation"], on_disk["jacobian"]
    last_of_length: dict[int, tuple] = {}  # an earlier prompt of each token length, kept for the swap tests
    finals = cfg["trajectory"].get("series")  # recurrences whose state the cosine series are taken to; None: no series
    series_dir, failed_dir = out_dir / "series", out_dir / "failed"
    on_gpu = device_of(model).type == "cuda"
    for index, prompt in enumerate(prompts):
        target = raw_dir / f"{prompt['id']}.json"
        if target.exists():
            continue
        t0 = time.time()
        answer_id = None
        if prompt.get("answer"):
            answer_id = tokenizer.encode(prompt["answer"], add_special_tokens=False)[0]
        second = index % cfg["trajectory"]["second_seed_every"] == 0
        try:
            record, loop, states = analyse_prompt(model, prompt, cfg, thresholds, answer_id, second)
            if finals:
                series_dir.mkdir(exist_ok=True)
                np.savez_compressed(series_dir / f"{prompt['id']}.npz", **step_and_cosine_series(states, finals))
        except torch.OutOfMemoryError as exc:
            # a prompt too long for this GPU is written down and left for a larger one; the run goes on
            record = loop = states = None
            torch.cuda.empty_cache()
            failed_dir.mkdir(exist_ok=True)
            note = {"id": prompt["id"], "n_tokens": len(prompt["input_ids"]), "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            (failed_dir / f"{prompt['id']}.json").write_text(json.dumps(note), encoding="utf-8", newline="\n")
            log(f"{prompt['id']} ({len(prompt['input_ids'])} tokens): out of GPU memory, left out")
            continue
        category = prompt["category"]
        if perturbed.get(category, 0) < extras["prompts_per_category"]:
            perturbed[category] = perturbed.get(category, 0) + 1
            attempt(record, "perturbation", lambda: perturbation_table(loop, states, cfg, seed=cfg["trajectory"]["seed"] + 10))
        if with_jacobian.get(category, 0) < extras["jacobian_prompts_per_category"]:
            with_jacobian[category] = with_jacobian.get(category, 0) + 1
            attempt(record, "jacobian", lambda: jacobian_eigenvalues(model, torch.tensor(prompt["input_ids"]), states, cfg, seed=0))
        length = len(prompt["input_ids"])
        if length in last_of_length:  # an earlier prompt of the same length is waiting: it becomes the donor
            donor_prompt, donor_loop, donor_states = last_of_length.pop(length)
            attempt(
                record, "swap", lambda: {"donor": donor_prompt["id"], **swap_tests(model, loop, donor_loop, states, donor_states, cfg)}
            )
        elif len(last_of_length) < extras["swap_candidates_kept"] and length <= extras.get("swap_max_tokens", length):
            last_of_length[length] = (prompt, loop, states)
        record["seconds"]["total"] = round(time.time() - t0, 1)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        n_done = sum(1 for _ in raw_dir.glob("*.json"))
        if n_done % cfg.get("pool_every", 1) == 0:  # pooling reads every record again: not after each of thousands
            write_pooled(raw_dir, out_dir)
        gpu = f"; GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if on_gpu else ""
        log(f"[{n_done}/{len(prompts)}] {prompt['id']} ({length} tokens): {record['seconds']['total']:.0f}s{gpu}")
        if n_done % 50 == 0:
            log(memory_line())
        del record, loop, states
    write_pooled(raw_dir, out_dir)
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
