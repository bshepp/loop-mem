"""Is the pass counter a scratch register: do the output layers read it? (NOTES/decisions.md D123.)

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_counter_readout configs/<run>.yaml fit   # no model
    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_counter_readout configs/<run>.yaml

The scratch-subspace test of the brief has four conditions: the input layers do not write the subspace, variance
appears in it during the loop, the next pass reads it, and the output layers read it much less. The counter
directions (the two directions in which the mean states of the three passes differ) went through that test only in
the CPU pilot: three prompts, controls matched in variance only, and with the replacement the test prescribes, the
mean of the same pass, which leaves a pass count where it was (results/phase3/SUMMARY.md). They were left out of
the run on the GPU. This run puts them through it on the held-out prompts of the hold test (D90), with two
replacements side by side:

- **swap**: the content of the subspace is taken from another pass's state of the same prompt, which is what
  changes the count a pass reads (``partial_replay``). For condition 3, pass 3 reads the state of pass 2 with the
  content of the state of pass 1; for condition 4 the output layers read the state of pass 3 with the content of
  the state of pass 2, and of pass 1;
- **mean**: the content is replaced by the mean of the same pass over the fit prompts, as the frozen test says.

Each next to the frozen number of random subspaces of the same dimension and variance within the edited pass
(those of the hold test), twice: as they are, and with their edit rescaled to the size of the candidate's
(``edit_rows(match_first=True)``), because a swap between passes moves the counter directions much further than it
moves a random direction. Conditions 1 and 2 are read from the stored states in the ``fit`` step. The verdict is
``scratch_verdict`` with the frozen ``scratch_much_less_ratio``; the between-pass effect is that of the one edit
inside the shipped passes for which the hold test has controls (the state pass 3 reads).

Everything here is at the shipped three passes: in distribution. Outputs: ``fit.json``, ``fit.npz``,
``prompts/<id>.json`` (resumable), ``summary.json``, ``tables.md``, ``manifest.json``.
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
from loopmem.interventions.batched_tests import edit_rows, output_rows
from loopmem.interventions.counter_swap import reader_view
from loopmem.interventions.memory_tests import scratch_verdict
from loopmem.interventions.subspace import captured_variance
from loopmem.runs import inkling_reset
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, load_model, select_prompts, to_jsonable
from loopmem.runs.inkling_subspaces import choose_held_out, second_moment
from loopmem.runs.toy_summary import fmt, table

# test: (index of the edited state, where the replacement comes from, whether a pass reads the edited state)
TESTS = {
    "swap/between": (1, ("state", 0), True),  # pass 3 reads the state of pass 2 with the content of the state of pass 1
    "swap/last_from_pass_2": (2, ("state", 1), False),  # the output layers read the state of pass 3 with the content of pass 2's
    "swap/last_from_pass_1": (2, ("state", 0), False),
    "mean/between": (1, ("mean", 1), True),
    "mean/last": (2, ("mean", 2), False),
}
VERDICTS = {  # replacement: (the between-pass test, the test on what the output layers read)
    "swap, from the pass before": ("swap/between", "swap/last_from_pass_2"),
    "swap, from pass 1": ("swap/between", "swap/last_from_pass_1"),
    "mean of the same pass (the frozen test)": ("mean/between", "mean/last"),
}
MATCHING = ("matched_variance", "matched_size")


def views_of(run_dir: Path, hidden: int, ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Reader's views of what a capture stored for the given prompts, first positions left out: the states
    ``[passes, positions, 2 * hidden]`` and the prelude output laid out like a state ``[positions, 2 * hidden]``."""
    states, inputs = [], []
    for prompt_id in ids:
        with np.load(Path(run_dir) / "raw" / f"{prompt_id}.npz") as arrays:
            keep = arrays["sample/positions"] != 0
            s, b1 = torch.from_numpy(arrays["sample/states"][:, keep]).float(), torch.from_numpy(arrays["sample/b1"][keep]).float()
        states.append(reader_view(s, hidden))
        inputs.append(reader_view(torch.cat([b1, b1], dim=-1), hidden))
    return torch.cat(states, dim=1), torch.cat(inputs)


def fit(cfg: dict) -> tuple[dict, dict]:
    """Conditions 1 and 2 for the candidates and controls of the hold test, and the mean view of each pass, from the
    stored states of the prompts that fit was made on. Returns the report and the arrays the run needs."""
    reset = inkling_reset.load_fit(Path(cfg["counter_fit"]))
    hidden = reset["report"]["hidden"]
    states, inputs = views_of(Path(cfg["source_run"]), hidden, reset["report"]["fit_prompts"])
    input_covariance, state_covariances = second_moment(inputs), [second_moment(s) for s in states]

    def inside(basis: torch.Tensor) -> dict:
        b = basis.double()
        return {"input_variance": float(captured_variance(input_covariance, b)), "state_variance": [float(captured_variance(c, b)) for c in state_covariances]}

    variances = {
        name: {"candidate": inside(basis), "controls": {state: [inside(b) for b in by[name]] for state, by in reset["controls"].items()}}
        for name, basis in reset["candidates"].items()
    }
    arrays = {"means": states.mean(1).numpy()}
    arrays.update({f"candidate/{name}": basis.float().numpy() for name, basis in reset["candidates"].items()})
    arrays.update({f"control/{state}/{name}/{i}": b.float().numpy() for state, by in reset["controls"].items() for name, found in by.items() for i, b in enumerate(found)})
    report = {
        "hidden": hidden,
        "counter_fit": {"folder": cfg["counter_fit"], "git_commit": reset["report"].get("git_commit")},
        "fit_prompts": len(reset["report"]["fit_prompts"]),
        "fit_positions_per_pass": int(states.shape[1]),
        "held_out_prompts": reset["report"]["held_out_prompts"],
        "candidates": {name: int(basis.shape[0]) for name, basis in reset["candidates"].items()},
        "variances": variances,
    }
    return report, arrays


def load_fit(out_dir: Path) -> dict:
    report = json.loads((out_dir / "fit.json").read_text(encoding="utf-8"))
    with np.load(out_dir / "fit.npz") as arrays:
        stored = {name: torch.from_numpy(arrays[name]) for name in arrays.files}
    controls: dict = {}
    for name, basis in stored.items():
        if name.startswith("control/"):
            _, state, candidate, index = name.split("/")
            controls.setdefault(state, {}).setdefault(candidate, {})[int(index)] = basis
    return {
        "report": report,
        "means": stored["means"],
        "candidates": {name.split("/", 1)[1]: basis for name, basis in stored.items() if name.startswith("candidate/")},
        "controls": {state: {c: [found[i] for i in sorted(found)] for c, found in by.items()} for state, by in controls.items()},
    }


@torch.no_grad()
def test_prompt(model, prompt: dict, fitted: dict) -> dict:
    """Every test on one prompt: per candidate and test, the output effect (KL from the unedited output, mean over
    the positions after the first) of the candidate (first) and of each control, with the controls as they are and
    with their edit rescaled to the candidate's, and the size of each edit in the reader's view."""
    t0 = time.time()
    device, hidden = device_of(model), model.config.hidden_size
    ids = torch.tensor(prompt["input_ids"], device=device)
    single = inkling_loop.bind(model, ids[None])
    clean = single.run(3)
    clean_logits = single.readout(clean[-1])
    positions = list(range(1, ids.shape[0]))
    scored = torch.zeros(ids.shape[0], dtype=torch.bool, device=device)
    scored[1:] = True
    views = [reader_view(state, hidden) for state in clean]
    means = fitted["means"].to(device)
    out: dict = {}
    for name, basis in fitted["candidates"].items():
        entry: dict = {}
        for test, (index, (kind, source), through_a_pass) in TESTS.items():
            bases = torch.stack([basis, *fitted["controls"][f"state{index + 1}"][name]]).to(device)
            rows = bases.shape[0]
            loop = inkling_loop.bind(model, ids[None].expand(rows, -1))
            at = clean[index].expand(rows, -1, -1)
            donor = views[source] if kind == "state" else means[source]
            for matching in MATCHING:
                edited = edit_rows(at, bases, donor, hidden, positions, match_first=matching == "matched_size")
                kl, changed = output_rows(clean_logits, loop.readout(loop.step(edited) if through_a_pass else edited), scored)
                moved = (reader_view(edited, hidden) - views[index])[:, positions]
                size = moved.pow(2).sum(dim=(-2, -1)).sqrt() / views[index][:, positions].pow(2).sum(dim=(-2, -1)).sqrt()
                entry[f"{test}/{matching}"] = {"kl": kl, "top1_changed": changed, "edit_size": size.tolist()}
        out[name] = entry
    return {"id": prompt["id"], "category": prompt["category"], "n_tokens": int(ids.shape[0]), "candidates": out, "seconds": round(time.time() - t0, 1)}


def summarise(records: list[dict], report: dict, much_less: float) -> dict:
    """Means over the prompts for each candidate and control, and the verdict of the frozen rule for each replacement
    and each kind of control."""
    out: dict = {"prompts": len(records), "positions": sum(r["n_tokens"] - 1 for r in records), "candidates": {}}
    for name in records[0]["candidates"]:
        tests = {}
        for key in records[0]["candidates"][name]:
            kl = np.mean([r["candidates"][name][key]["kl"] for r in records], axis=0)  # [1 + controls]
            size = np.mean([r["candidates"][name][key]["edit_size"] for r in records], axis=0)
            tests[key] = {
                "candidate": float(kl[0]), "controls": kl[1:].tolist(), "controls_min": float(kl[1:].min()), "controls_median": float(np.median(kl[1:])), "controls_max": float(kl[1:].max()),
                "candidate_edit_size": float(size[0]), "median_control_edit_size": float(np.median(size[1:])),
            }  # fmt: skip
        variances = report["variances"][name]
        verdicts = {}
        for replacement, (between, last) in VERDICTS.items():
            for matching in MATCHING:
                b, e = tests[f"{between}/{matching}"], tests[f"{last}/{matching}"]
                candidate = {"input_variance": variances["candidate"]["input_variance"], "state_variance_first_passes": variances["candidate"]["state_variance"][:2],
                             "effect_between_max": b["candidate"], "effect_last": e["candidate"]}  # fmt: skip
                controls = [
                    {"input_variance": variances["controls"]["state2"][i]["input_variance"], "effect_between_max": b["controls"][i], "effect_last": e["controls"][i]}
                    for i in range(len(b["controls"]))
                ]
                verdicts[f"{replacement}/{matching}"] = {
                    **scratch_verdict(candidate, controls, much_less),
                    "output_layers_over_next_pass": e["candidate"] / b["candidate"] if b["candidate"] > 0 else None,
                    "next_pass_over_median_control": b["candidate"] / b["controls_median"] if b["controls_median"] > 0 else None,
                    "output_layers_over_median_control": e["candidate"] / e["controls_median"] if e["controls_median"] > 0 else None,
                }
        out["candidates"][name] = {
            "dimensions": report["candidates"][name],
            "input_variance": variances["candidate"]["input_variance"],
            "input_variance_of_controls": sorted(c["input_variance"] for c in variances["controls"]["state2"]),
            "state_variance_by_pass": variances["candidate"]["state_variance"],
            "tests": tests,
            "verdicts": verdicts,
        }
    return out


def tables(summary: dict, much_less: float) -> str:
    yes = lambda value: "yes" if value else "no"  # noqa: E731
    spread = lambda t: f"{t['controls_min']:.2e} to {t['controls_max']:.2e}"  # noqa: E731
    text = (
        "# Is the pass counter a scratch register?\n\nGenerated by `loopmem.runs.inkling_counter_readout`. In distribution: the shipped three passes. "
        f"{summary['prompts']} held-out prompts, {summary['positions']} positions (first positions left out). Effects are KL from the unedited output, nats. "
        f"Controls: random subspaces of the same dimension and variance within the edited pass, as they are (matched variance) and with their edit rescaled to the candidate's (matched size). "
        f"Condition 4 asks for an effect on the output layers below {much_less:g} of the effect on the next pass, and below every control's.\n\n## The effects\n\n"
    )
    rows = []
    for name, c in summary["candidates"].items():
        for test in TESTS:
            a, b = c["tests"][f"{test}/matched_variance"], c["tests"][f"{test}/matched_size"]
            rows.append([name, c["dimensions"], test, f"{a['candidate']:.2e}", spread(a), spread(b), fmt(a["candidate_edit_size"] / a["median_control_edit_size"], 1)])
    text += table(["candidate", "dimensions", "test", "effect", "controls, matched variance", "controls, matched size", "its edit over the median control's, before matching"], rows)
    text += "\n## The four conditions\n\n"
    rows = []
    for name, c in summary["candidates"].items():
        for key, v in c["verdicts"].items():
            replacement, matching = key.rsplit("/", 1)
            rows.append(
                [name, replacement, matching.replace("_", " "), yes(v["1_low_variance_in_input"]), yes(v["2_variance_appears_in_loop"]), yes(v["3_read_by_next_pass"]), yes(v["4_output_reads_much_less"]),
                 yes(v["qualifies"]), fmt(v["output_layers_over_next_pass"], 3), fmt(v["next_pass_over_median_control"], 1), fmt(v["output_layers_over_median_control"], 2)]
            )  # fmt: skip
    text += table(["candidate", "replacement", "controls", "1", "2", "3", "4", "qualifies", "output layers over next pass", "next pass over median control", "output layers over median control"], rows)
    text += "\n## Variance inside the candidate\n\n"
    text += table(
        ["candidate", "prelude output", "controls (range)", "state of pass 1", "pass 2", "pass 3"],
        [[name, f"{c['input_variance']:.2e}", f"{c['input_variance_of_controls'][0]:.2e} to {c['input_variance_of_controls'][-1]:.2e}", *(f"{v:.2e}" for v in c["state_variance_by_pass"])] for name, c in summary["candidates"].items()],
    )
    return text


def main(config_path: str, mode: str = "run") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir, source = Path(cfg["output_dir"]), Path(cfg["source_run"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    if mode == "fit" or not (out_dir / "fit.npz").exists():
        report, arrays = fit(cfg)
        report["git_commit"] = git_commit()
        (out_dir / "fit.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        np.savez_compressed(out_dir / "fit.npz", **arrays)
        log(f"fit: {report['fit_positions_per_pass']} positions per pass from {report['fit_prompts']} prompts")
        if mode == "fit":
            return
    fitted = load_fit(out_dir)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_cfg = yaml.safe_load(Path(source_manifest["config"]).read_text(encoding="utf-8"))
    model, tokenizer, loaded_as = load_model(source_cfg)
    by_id = {p["id"]: p for p in select_prompts({key: value for key, value in source_cfg.items() if key != "positions"}, tokenizer)}
    t = cfg["tests"]
    chosen = choose_held_out(fitted["report"]["held_out_prompts"], by_id, t.get("prompts"), t.get("max_tokens"), t["seed"])
    manifest = {
        "run_id": cfg["run_id"], "config": config_path, "config_sha256": file_sha256(Path(config_path)), "git_commit": git_commit(), "fit_git_commit": fitted["report"].get("git_commit"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "source_run": {"folder": str(source), "run_id": source_manifest["run_id"], "git_commit": source_manifest["git_commit"]},
        "model": source_cfg["model"], "loaded_as": loaded_as, "tested": chosen, "in_distribution": "every run here has the shipped three passes",
        "frozen": {key: frozen[key] for key in ("random_controls_per_subspace", "scratch_much_less_ratio")},
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device_of(model)), "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None},
    }  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    for index, prompt_id in enumerate(chosen):
        target = out_dir / "prompts" / f"{prompt_id}.json"
        if not target.exists():
            record = test_prompt(model, by_id[prompt_id], fitted)
            target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
            log(f"[{index + 1}/{len(chosen)}] {prompt_id} ({record['n_tokens']} tokens): {record['seconds']:.0f}s")
    records = [json.loads((out_dir / "prompts" / f"{i}.json").read_text(encoding="utf-8")) for i in chosen]
    summary = summarise(records, fitted["report"], frozen["scratch_much_less_ratio"])
    (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, frozen["scratch_much_less_ratio"]), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
