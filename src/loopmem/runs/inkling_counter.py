"""Phase 3 step 4 on Inkling: the pass counter (NOTES/plan_revision_proposal.md, section 4).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_counter configs/<run>.yaml

Reads the states stored by a finished ``inkling_phase3`` run and does two things.

1. **Fit**, from the stored states alone (no model): a linear probe for the pass index on the reader's view of the
   state, tested on held-out prompts with the shuffled-label control; the same on each block sum alone and for
   passes 2 and 3 only (pass 1 is the only pass that read no message, so telling it apart is the easy part);
   iterated removal of the probe's directions; and the subspace of class-mean differences, whose removal leaves a
   linear probe nothing to read. Candidate counter subspaces: the class-mean differences (2 directions), the first
   probe's directions (2), and the single difference between the means of passes 2 and 1.

2. **Partial replay**, on held-out prompts (model needed): pass 3 reads the state of pass 2 with only the candidate
   subspace taken from pass 1. Every candidate is run next to matched random subspaces (same dimension, same
   captured variance of the edited states; their number is the frozen ``random_controls_per_subspace``) and next
   to the replay of the whole state, which is an identity: the pass becomes an exact repeat of pass 2.

   Prediction if a subspace carries the count: the edited pass writes a state that reads as pass 2 and routes like
   pass 2, while the output stays closer to the three-pass model than to the two-pass model, and matched random
   subspaces do none of this.

Outputs: ``fit.json``, ``subspaces.npz``, ``prompts/<id>.json`` (resumable), ``summary.json``, ``manifest.json``.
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
from loopmem.hooks.inkling_capture import run_recorded
from loopmem.interventions.counter_swap import partial_replay, reader_view
from loopmem.interventions.subspace import matched_random_subspace, orthonormalise, project
from loopmem.probes.linear import fit_probe, probe_selectivity
from loopmem.probes.pass_counter import class_mean_directions, iterated_probe_subspace, split_by_prompt
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import load_model, select_prompts, to_jsonable

METRICS = ("kl_from_clean", "kl_from_replay_reference", "state_likeness", "experts_shared_with_clean_pass", "experts_shared_with_replayed_pass")


def load_samples(run_dir: Path) -> dict:
    """Stored states of a Phase 3 run: ``{prompt id: {"category", "positions", "states" [passes, kept, 2 * hidden]}}``,
    the first position of every prompt left out."""
    samples = {}
    for path in sorted((Path(run_dir) / "raw").glob("*.npz")):
        if path.stem == "message_means":
            continue
        record = json.loads((Path(run_dir) / "prompts" / f"{path.stem}.json").read_text(encoding="utf-8"))
        with np.load(path) as arrays:
            positions, states = arrays["sample/positions"], arrays["sample/states"]
        keep = positions != 0
        samples[path.stem] = {"category": record["category"], "positions": positions[keep], "states": torch.from_numpy(states[:, keep]).float()}
    return samples


def views(samples: dict, ids: list[str], hidden: int, passes: tuple | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Reader's views of the stored states of the given prompts with their pass index as the label (class j is pass
    j + 1); ``passes`` restricts to some passes, relabelled from 0 in the order given."""
    x, y = [], []
    for i in ids:
        states = samples[i]["states"]
        for label, k in enumerate(passes or range(1, states.shape[0] + 1)):
            x.append(reader_view(states[k - 1], hidden))
            y.append(torch.full((states.shape[1],), label))
    return torch.cat(x), torch.cat(y)


def fit_counter(samples: dict, cfg: dict, hidden: int) -> dict:
    """Probes, candidate subspaces and the covariance the matched controls need. ``cfg`` is the ``probe`` section."""
    fit_ids, test_ids = split_by_prompt(list(samples), cfg["test_share"], cfg["seed"])
    n_passes = next(iter(samples.values()))["states"].shape[0]
    g = torch.Generator().manual_seed(cfg["seed"])
    fit_args = {"l2": cfg["l2"]}
    x_fit, y_fit = views(samples, fit_ids, hidden)
    x_test, y_test = views(samples, test_ids, hidden)

    def selectivity(a, b, labels_fit=y_fit, labels_test=y_test, classes=n_passes) -> dict:
        return probe_selectivity(a, labels_fit, b, labels_test, classes, g, **fit_args)

    whole = selectivity(x_fit, x_test)
    probe = whole.pop("probe")
    means = class_mean_directions(x_fit, y_fit, n_passes)
    probe_directions = probe.subspace()
    first_two = orthonormalise((x_fit[y_fit == 1].mean(0) - x_fit[y_fit == 0].mean(0))[None])
    probes = {"whole_state": whole}
    probes["block2_only"] = selectivity(x_fit[:, :hidden], x_test[:, :hidden])
    probes["block3_only"] = selectivity(x_fit[:, hidden:], x_test[:, hidden:])
    if n_passes >= 3:
        late_fit, late_test = views(samples, fit_ids, hidden, passes=(2, 3)), views(samples, test_ids, hidden, passes=(2, 3))
        probes["passes_2_and_3_only"] = selectivity(late_fit[0], late_test[0], late_fit[1], late_test[1], classes=2)
    probes["after_removing_class_means"] = selectivity(x_fit - project(x_fit, means), x_test - project(x_test, means))
    probes["after_removing_probe"] = selectivity(x_fit - project(x_fit, probe_directions), x_test - project(x_test, probe_directions))
    for result in probes.values():
        result.pop("probe", None)
    iterated = iterated_probe_subspace(x_fit, y_fit, x_test, y_test, n_passes, cfg["rounds"], g, **fit_args)

    edited = views(samples, fit_ids, hidden, passes=(2,))[0].double()  # the population the replay edits: states of pass 2
    centred = edited - edited.mean(0)
    report = {
        "fit_prompts": fit_ids,
        "test_prompts": test_ids,
        "positions": {"fit": int(len(y_fit) // n_passes), "test": int(len(y_test) // n_passes)},
        "chance": 1 / n_passes,
        "probes": probes,
        "iterated": iterated["rounds"],
        "overlap_of_probe_and_class_means": float((probe_directions @ means.T).square().sum()),  # 0 to 2: shared dimensions
    }
    return {
        "report": report,
        "probe": probe,
        "subspaces": {"class_means": means, "probe": probe_directions, "pass2_minus_pass1": first_two},
        "covariance": (centred.T @ centred / (len(centred) - 1)).float(),
    }


def controls_for(fit: dict, cfg: dict) -> dict:
    """Matched random subspaces for every candidate: ``{name: [basis, ...]}``, ``cfg["controls"]`` of each."""
    out = {}
    for index, (name, basis) in enumerate(fit["subspaces"].items()):
        g = torch.Generator().manual_seed(1000 * (cfg["seed"] + 1) + index)
        out[name] = [matched_random_subspace(fit["covariance"], basis, g) for _ in range(cfg["controls"])]
    return out


@torch.no_grad()
def replay_prompt(model, prompt: dict, fit: dict, controls: dict, cfg: dict, passes: int) -> dict:
    """Partial replay on one prompt for every candidate, its controls and the whole state."""
    t0 = time.time()
    loop = inkling_loop.bind(model, torch.tensor(prompt["input_ids"])[None])
    states, records = run_recorded(loop, passes)
    log_probs = [torch.log_softmax(loop.readout(state)[0].double(), dim=-1) for state in states]
    args = {"k": cfg["k"], "source": cfg["source"], "probe": fit["probe"], "coordinates": cfg["coordinates"]}

    def replay(basis: torch.Tensor) -> dict:
        return partial_replay(loop, states, records, log_probs, basis, **args)

    subspaces = {name: {"candidate": replay(basis), "controls": [replay(c) for c in controls[name]]} for name, basis in fit["subspaces"].items()}
    subspaces["whole_state"] = {"candidate": replay(torch.eye(2 * loop.hidden)), "controls": []}
    return {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": len(prompt["input_ids"]),
        "passes": passes,
        "edited_pass_reads": f"the state of pass {cfg['k']} with the subspace taken from pass {cfg['source']}",
        "replayed_pass": cfg["source"] + 1,  # the pass the edited one would repeat exactly if the whole state were taken
        "subspaces": subspaces,
        "seconds": round(time.time() - t0, 1),
    }


def _value(result: dict, metric: str, replayed_class: int):
    if metric == "share_read_as_replayed_pass":
        return result["probe_share_by_pass"][replayed_class] if "probe_share_by_pass" in result else None
    return result[metric]


def summarise(records: list[dict]) -> dict:
    """Mean over prompts of every metric for each candidate, next to the range over its controls (each control
    subspace first averaged over the same prompts)."""
    out = {"prompts": len(records), "subspaces": {}}
    if not records:
        return out
    for name in records[0]["subspaces"]:
        rows = {}
        n_controls = len(records[0]["subspaces"][name]["controls"])
        replayed_class = records[0]["replayed_pass"] - 1  # the probe's class j is pass j + 1
        for metric in METRICS + ("share_read_as_replayed_pass",):
            candidate = [_value(r["subspaces"][name]["candidate"], metric, replayed_class) for r in records]
            if candidate[0] is None:
                continue
            per_control = [float(np.mean([_value(r["subspaces"][name]["controls"][c], metric, replayed_class) for r in records])) for c in range(n_controls)]
            value = float(np.mean(candidate))
            rows[metric] = {
                "candidate": value,
                "controls_min": min(per_control) if per_control else None,
                "controls_median": float(np.median(per_control)) if per_control else None,
                "controls_max": max(per_control) if per_control else None,
                "candidate_above_every_control": value > max(per_control) if per_control else None,
                "candidate_below_every_control": value < min(per_control) if per_control else None,
            }
        out["subspaces"][name] = rows
    return out


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    commit = git_commit()
    out_dir, source = Path(cfg["output_dir"]), Path(cfg["source_run"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_cfg = yaml.safe_load(Path(source_manifest["config"]).read_text(encoding="utf-8"))
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    replay_cfg = dict(cfg["replay"], controls=cfg["replay"].get("controls", frozen["random_controls_per_subspace"]))

    model, tokenizer, loaded_as = load_model(source_cfg)
    hidden, passes = model.config.hidden_size, source_cfg["capture"]["passes"]
    samples = load_samples(source)
    log(f"{len(samples)} prompts with stored states, {sum(s['states'].shape[1] for s in samples.values())} positions")
    fit = fit_counter(samples, cfg["probe"], hidden)
    (out_dir / "fit.json").write_text(json.dumps(to_jsonable(fit["report"]), indent=1), encoding="utf-8", newline="\n")
    controls = controls_for(fit, replay_cfg)
    np.savez_compressed(
        out_dir / "subspaces.npz",
        **{name: basis.numpy() for name, basis in fit["subspaces"].items()},
        **{f"control/{name}/{i}": c.numpy() for name, bases in controls.items() for i, c in enumerate(bases)},
    )
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": commit,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": {"folder": str(source), "run_id": source_manifest["run_id"], "git_commit": source_manifest["git_commit"]},
        "model": source_cfg["model"],
        "loaded_as": loaded_as,
        "controls_per_subspace": replay_cfg["controls"],
        "frozen_controls_per_subspace": frozen["random_controls_per_subspace"],
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "torch_threads": torch.get_num_threads()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"fit done: held-out accuracy {fit['report']['probes']['whole_state']['accuracy']:.3f}; {replay_cfg['controls']} controls per subspace")

    by_id = {p["id"]: p for p in select_prompts(source_cfg, tokenizer)}
    chosen = fit["report"]["test_prompts"][: cfg["replay"].get("prompts", len(fit["report"]["test_prompts"]))]
    for index, prompt_id in enumerate(chosen):
        target = out_dir / "prompts" / f"{prompt_id}.json"
        if not target.exists():
            record = replay_prompt(model, by_id[prompt_id], fit, controls, replay_cfg, passes)
            target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
            log(f"[{index + 1}/{len(chosen)}] {prompt_id}: {record['seconds']:.0f}s")
    records = [json.loads((out_dir / "prompts" / f"{i}.json").read_text(encoding="utf-8")) for i in chosen]
    (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summarise(records)), indent=1), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
