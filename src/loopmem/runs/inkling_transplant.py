"""Phase 3 step 9 on Inkling, second half: is a decodable intermediate value used by the next pass?

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_transplant configs/<run>.yaml

For a value (config: a category and a label of ``inkling_content``, e.g. the bridge country of two-hop questions)
and a pass k, the subspace of the reader's view of the state in which the value's class means differ is fitted at
the last position of the fit prompts. That is the subspace whose removal leaves a linear probe nothing to read
(NOTES/decisions.md, D40). The split into fit and held-out prompts is the one of ``inkling_content``.

On held-out prompts the content of that subspace, at the last position of the state of pass k as pass k+1 reads
it, is then replaced by

- that of a held-out donor prompt with a different value (transplant). For two-hop questions the donor asks the
  same relation, so the answer the transplant should produce is the donor's;
- the mean over the fit prompts (mean ablation),

next to the same edits in matched random subspaces (their number is the frozen ``random_controls_per_subspace``)
and to the transplant of the whole view at that position, which is the most the state at this position can carry.
Measured at the last position of the output: the change in log-probability of the prompt's own answer and of the
donor's answer (first tokens), whether the top-1 token becomes the donor's answer, and KL from the unedited output.

Prediction 3 of the brief, restated: if an intermediate result is carried between passes, the transplant moves the
answer towards the donor's and the matched random subspaces do not. A value that is decodable and whose transplant
does nothing is present in the state and not used through this position.

Outputs: ``fit.json``, ``subspaces.npz``, ``prompts/<value>/<id>.json`` (resumable), ``summary.json``,
``tables.md``, ``manifest.json``.
"""

import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.interventions.counter_swap import reader_space
from loopmem.interventions.subspace import matched_random_subspaces
from loopmem.probes.pass_counter import class_mean_directions
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_content import labels_for, last_position_sites, split
from loopmem.runs.inkling_phase3 import load_model, select_prompts, to_jsonable
from loopmem.runs.toy_summary import fmt, table

EDITS = ("transplant", "mean")


def fit_value(run_dir: Path, rows: list[dict], label: str, ks: list[int], hidden: int, cfg: dict, n_controls: int) -> dict:
    """The value's subspace at the last position of the state of each pass in ``ks``, its matched controls, the mean
    view there, and the last-position views of the held-out prompts (the donors' content).

    ``rows`` are the prompts of one category; ``cfg`` has ``test_share`` and ``seed`` as in ``inkling_content``.
    """
    fit_ids, test_ids = split(rows, cfg["test_share"], cfg["seed"])
    labels = {r["id"]: labels_for(r).get(label) for r in rows}
    data = last_position_sites(run_dir, fit_ids + test_ids, hidden)
    index = {i: n for n, i in enumerate(data["ids"])}
    fit = [i for i in fit_ids if i in index and labels[i] is not None]
    classes = sorted({labels[i] for i in fit}, key=str)
    test = [i for i in test_ids if i in index and labels[i] in classes]
    y = torch.tensor([classes.index(labels[i]) for i in fit])
    out: dict = {"label": label, "classes": classes, "fit_ids": fit, "test_ids": test, "labels": {i: labels[i] for i in fit + test}, "passes": {}}
    for n, k in enumerate(ks):
        x = data["sites"][f"state of pass {k}"]
        x_fit = x[[index[i] for i in fit]]
        basis = class_mean_directions(x_fit, y, len(classes)).float()
        centred = x_fit.double() - x_fit.double().mean(0)
        covariance = centred.T @ centred / (len(centred) - 1)
        g = torch.Generator().manual_seed(1000 * (cfg["seed"] + 1) + n)
        out["passes"][k] = {
            "basis": basis,
            "controls": [b.float() for b in matched_random_subspaces(covariance, basis, n_controls, g)],
            "mean": x_fit.mean(0),
            "views": {i: x[index[i]] for i in test},
            "variance_share": float(torch.einsum("kd,de,ke->", basis.double(), covariance, basis.double()) / torch.trace(covariance)),
        }
    return out


def choose_pairs(rows: list[dict], fitted: dict, n: int, seed: int) -> list[tuple[str, str]]:
    """``(receiver, donor)`` among the held-out prompts: the donor has another value, another answer and, where the
    prompts record a relation, the same relation. At most ``n`` receivers, drawn with ``seed``; a receiver with no
    possible donor is left out."""
    by_id = {r["id"]: r for r in rows}
    labels = fitted["labels"]
    rng = random.Random(seed)
    receivers = [i for i in fitted["test_ids"] if by_id[i].get("answer")]
    rng.shuffle(receivers)
    pairs = []
    for i in receivers:
        donors = [
            j for j in fitted["test_ids"]
            if labels[j] != labels[i] and by_id[j].get("answer") and by_id[j]["answer"] != by_id[i]["answer"]
            and by_id[j]["meta"].get("relation") == by_id[i]["meta"].get("relation")
        ]  # fmt: skip
        if donors:
            pairs.append((i, rng.choice(sorted(donors))))
        if len(pairs) == n:
            break
    return pairs


def answer_shift(clean: torch.Tensor, edited: torch.Tensor, own: int, donor: int) -> dict:
    """What an edit did to the output at one position. ``clean`` and ``edited`` are log-probabilities over the
    vocabulary; ``own`` and ``donor`` are the first tokens of the two prompts' answers."""
    top = int(edited.argmax())
    return {
        "own_answer_log_prob_change": float(edited[own] - clean[own]),
        "donor_answer_log_prob_change": float(edited[donor] - clean[donor]),
        "top1_is_donor_answer": top == donor,
        "top1_is_own_answer": top == own,
        "kl_from_clean": float((clean.exp() * (clean - edited)).sum()),
    }


@torch.no_grad()
def transplant_prompt(model, receiver: dict, donor_id: str, own_answer: int, donor_answer: int, fitted: dict, passes: int) -> dict:
    """Every edit on one receiver prompt, for the value's subspace, its controls and the whole view."""
    t0 = time.time()
    loop = inkling_loop.bind(model, torch.tensor(receiver["input_ids"])[None])
    clean = loop.run(passes)
    last = clean.shape[2] - 1
    clean_log = torch.log_softmax(loop.readout(clean[-1])[0, last].double(), dim=-1)
    space = reader_space(loop.hidden)

    def run_with(k: int, basis: torch.Tensor, content: torch.Tensor) -> dict:
        edited = loop.run(passes, edits={k: space.edit(basis, content, [last])}, clean=clean)
        return answer_shift(clean_log, torch.log_softmax(loop.readout(edited[-1])[0, last].double(), dim=-1), own_answer, donor_answer)

    by_pass = {}
    for k, entry in fitted["passes"].items():
        sources = {"transplant": entry["views"][donor_id], "mean": entry["mean"]}
        by_pass[k] = {
            "candidate": {name: run_with(k, entry["basis"], content) for name, content in sources.items()},
            "controls": [{name: run_with(k, basis, content) for name, content in sources.items()} for basis in entry["controls"]],
            "whole_view": {"transplant": run_with(k, torch.eye(2 * loop.hidden), sources["transplant"])},
        }
    return {
        "id": receiver["id"],
        "donor": donor_id,
        "own_value": fitted["labels"][receiver["id"]],
        "donor_value": fitted["labels"][donor_id],
        "clean": {"own_answer_log_prob": float(clean_log[own_answer]), "donor_answer_log_prob": float(clean_log[donor_answer]),
                  "top1_is_own_answer": int(clean_log.argmax()) == own_answer},  # fmt: skip
        "edited_state_of_pass": by_pass,
        "seconds": round(time.time() - t0, 1),
    }


def summarise(records: list[dict]) -> dict:
    """Per edited pass and edit: the mean over receivers of every measure for the value's subspace, next to the
    range over its controls (each control first averaged over the same receivers) and to the whole view."""
    out: dict = {"receivers": len(records), "passes": {}}
    if not records:
        return out
    out["clean_top1_is_own_answer"] = float(np.mean([r["clean"]["top1_is_own_answer"] for r in records]))
    mean = lambda entries, key: float(np.mean([float(e[key]) for e in entries]))  # noqa: E731
    for k in records[0]["edited_state_of_pass"]:
        per = [r["edited_state_of_pass"][k] for r in records]
        n_controls = len(per[0]["controls"])
        rows = {}
        for edit in EDITS:
            for key in per[0]["candidate"][edit]:
                controls = [mean([p["controls"][c][edit] for p in per], key) for c in range(n_controls)]
                value = mean([p["candidate"][edit] for p in per], key)
                rows[f"{edit}/{key}"] = {
                    "candidate": value,
                    "controls_min": min(controls) if controls else None,
                    "controls_median": float(np.median(controls)) if controls else None,
                    "controls_max": max(controls) if controls else None,
                    "candidate_above_every_control": value > max(controls) if controls else None,
                    "candidate_below_every_control": value < min(controls) if controls else None,
                    "whole_view": mean([p["whole_view"][edit] for p in per], key) if edit in per[0]["whole_view"] else None,
                }
        out["passes"][str(k)] = rows
    return out


def tables(summaries: dict, fits: dict) -> str:
    spread = lambda row: "–" if row["controls_min"] is None else f"{fmt(row['controls_min'], 3)} to {fmt(row['controls_max'], 3)}"  # noqa: E731
    body = []
    for name, summary in summaries.items():
        for k, rows in summary["passes"].items():
            for edit in EDITS:
                own, donor, top = (rows[f"{edit}/{key}"] for key in ("own_answer_log_prob_change", "donor_answer_log_prob_change", "top1_is_donor_answer"))
                body.append(
                    [
                        name, k, {"transplant": "donor's content", "mean": "mean content"}[edit], fits[name]["dim"][k], summary["receivers"],
                        fmt(own["candidate"], 3), spread(own), fmt(own["whole_view"], 3), fmt(donor["candidate"], 3), spread(donor), fmt(donor["whole_view"], 3),
                        fmt(top["candidate"], 3), spread(top), fmt(top["whole_view"], 3), fmt(rows[f"{edit}/kl_from_clean"]["candidate"], 4), spread(rows[f"{edit}/kl_from_clean"]),
                    ]
                )  # fmt: skip
    text = (
        "# Transplanting a decoded value between prompts\n\nGenerated by `loopmem.runs.inkling_transplant`. The edit is made at the last "
        "position of the state of the given pass, as the next pass reads it; everything is measured at the last position of the output. "
        "Ranges are over the matched random subspaces. The whole view is the transplant of everything at that position.\n\n"
    )
    header = ["value", "edited: state of pass", "replaced by", "dimensions", "receivers", "own answer: change in log-probability", "controls", "whole view",
              "donor's answer: change in log-probability", "controls", "whole view", "top-1 becomes the donor's answer", "controls", "whole view",
              "KL from the unedited output", "controls"]  # fmt: skip
    return text + table(header, body)


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    commit = git_commit()
    out_dir, source = Path(cfg["output_dir"]), Path(cfg["source_run"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_cfg = yaml.safe_load(Path(source_manifest["config"]).read_text(encoding="utf-8"))
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    tests = cfg["tests"]
    n_controls = tests.get("controls", frozen["random_controls_per_subspace"])

    model, tokenizer, loaded_as = load_model(source_cfg)
    hidden, passes = model.config.hidden_size, source_cfg["capture"]["passes"]
    prompts = {p["id"]: p for p in select_prompts(source_cfg, tokenizer)}
    first_token = lambda row: tokenizer.encode(row["answer"], add_special_tokens=False)[0]  # noqa: E731
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": commit,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": {"folder": str(source), "run_id": source_manifest["run_id"], "git_commit": source_manifest["git_commit"]},
        "model": source_cfg["model"],
        "loaded_as": loaded_as,
        "controls_per_subspace": n_controls,
        "frozen_controls_per_subspace": frozen["random_controls_per_subspace"],
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "torch_threads": torch.get_num_threads()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")

    fits, summaries, stored = {}, {}, {}
    for value in cfg["values"]:
        name = f"{value['category']}.{value['label']}"
        rows = [p for p in prompts.values() if p["category"] == value["category"] and (source / "prompts" / f"{p['id']}.json").exists()]
        fitted = fit_value(source, rows, value["label"], tests["ks"], hidden, cfg["probe"], n_controls)
        pairs = choose_pairs(rows, fitted, tests["receivers"], tests["seed"])
        fits[name] = {
            "classes": len(fitted["classes"]), "fit_prompts": len(fitted["fit_ids"]), "held_out_prompts": len(fitted["test_ids"]), "pairs": pairs,
            "dim": {str(k): int(entry["basis"].shape[0]) for k, entry in fitted["passes"].items()},
            "variance_share": {str(k): entry["variance_share"] for k, entry in fitted["passes"].items()},
        }  # fmt: skip
        for k, entry in fitted["passes"].items():
            stored[f"{name}/pass{k}"] = entry["basis"].numpy()
            stored.update({f"control/{name}/pass{k}/{i}": b.numpy() for i, b in enumerate(entry["controls"])})
        (out_dir / "fit.json").write_text(json.dumps(to_jsonable(fits), indent=1), encoding="utf-8", newline="\n")
        np.savez_compressed(out_dir / "subspaces.npz", **stored)
        log(f"{name}: {len(fitted['classes'])} classes, {len(fitted['fit_ids'])} fit prompts, {len(pairs)} pairs")
        folder = out_dir / "prompts" / name
        folder.mkdir(parents=True, exist_ok=True)
        for index, (receiver, donor) in enumerate(pairs):
            target = folder / f"{receiver}.json"
            if not target.exists():
                record = transplant_prompt(model, prompts[receiver], donor, first_token(prompts[receiver]), first_token(prompts[donor]), fitted, passes)
                target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
                log(f"{name} [{index + 1}/{len(pairs)}] {receiver} <- {donor}: {record['seconds']:.0f}s")
        records = [json.loads((folder / f"{receiver}.json").read_text(encoding="utf-8")) for receiver, _ in pairs]
        summaries[name] = summarise(records)
        (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summaries), indent=1), encoding="utf-8", newline="\n")
        (out_dir / "tables.md").write_text(tables(summaries, fits), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
