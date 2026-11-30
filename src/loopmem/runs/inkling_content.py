"""Phase 3 step 9 on Inkling, first half: are intermediate values decodable from the states, and from which pass on?

    uv run python -m loopmem.runs.inkling_content configs/<run>.yaml

Reads the states stored by a finished ``inkling_phase3`` run (no model needed) and the prompt file, which carries
the ground truth of every prompt. For each probing category and each value below, a probe is fitted on the state at
the *last position* of the prompt, where the answer is predicted, at four sites: the prelude output and the state
after each pass (reader's view: block sums RMS-normalised).

- two-hop questions: the bridge country, which is never written in the prompt (and the relation asked, which is);
- addition: the carry out of each digit and the length of the longest carry chain;
- pointer chasing: the start node (written in the prompt: a ceiling), the node after one and after two hops, the
  final node, and the number of hops asked for.

Held-out prompts; for two-hop questions held-out *cities*, so the probe cannot learn a city-to-country table for
the cities it is tested on. Every accuracy is reported next to the shuffled-label control; "decodable" means the
selectivity (accuracy minus control) reaches the frozen ``probe_decodable_selectivity``. A linear probe can miss a
value the model reads out non-linearly (Phase 1, failure case F1), so a one-hidden-layer probe is run as well.

Decodable does not mean used: the causal half of step 9 (transplanting the value's subspace between prompts) needs
the model and is a separate run, ``loopmem.runs.inkling_transplant``.
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks.inkling import rms_normalise
from loopmem.interventions.counter_swap import reader_view
from loopmem.probes.linear import mlp_probe_selectivity, probe_selectivity
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.toy_summary import fmt
from loopmem.runs.toy_summary import table as markdown_table


def labels_for(row: dict) -> dict:
    """Values a probe is asked for, from the ground truth recorded with a prompt."""
    meta, category = row["meta"], row["category"]
    if category == "arithmetic":
        out = {f"carry_out_of_digit_{i + 1}": int(c) for i, c in enumerate(meta["carries"])}
        out["longest_carry_chain"] = int(meta["longest_carry_chain"])
        return out
    if category == "two_hop":
        return {"bridge_country": meta["bridge"], "relation": meta["relation"]}
    if category == "pointer":
        chain = meta["chain"]
        out = {"start_node": chain[0]}
        if len(chain) > 2:
            out["node_after_1_hop"] = chain[1]
        if len(chain) > 3:
            out["node_after_2_hops"] = chain[2]
        out["final_node"] = chain[-1]
        out["hops"] = int(meta["hops"])
        return out
    return {}


def split(rows: list[dict], test_share: float, seed: int) -> tuple[list[str], list[str]]:
    """Fit and test prompt ids of one category. Two-hop prompts are split by city, one city of every country held
    out; other categories by prompt. Depends only on the set of prompts and the seed."""
    rows = sorted(rows, key=lambda r: r["id"])
    rng = random.Random(seed)
    if rows and rows[0]["category"] == "two_hop":
        by_country: dict[str, list[str]] = {}
        for r in rows:
            cities = by_country.setdefault(r["meta"]["bridge"], [])
            if r["meta"]["city"] not in cities:
                cities.append(r["meta"]["city"])
        held_out = {rng.choice(sorted(cities)) for _, cities in sorted(by_country.items())}
        test = [r["id"] for r in rows if r["meta"]["city"] in held_out]
    else:
        test = sorted(rng.sample([r["id"] for r in rows], round(test_share * len(rows))))
    chosen = set(test)
    return [r["id"] for r in rows if r["id"] not in chosen], test


def last_position_sites(run_dir: Path, ids: list[str], hidden: int) -> dict:
    """``{site: [prompts, dim]}`` at the last position of each prompt; prompts whose last position was not stored
    are reported under ``missing``."""
    sites: dict[str, list] = {}
    kept, missing = [], []
    for i in ids:
        path = Path(run_dir) / "raw" / f"{i}.npz"
        record = Path(run_dir) / "prompts" / f"{i}.json"
        if not path.exists() or not record.exists():
            missing.append(i)
            continue
        last = json.loads(record.read_text(encoding="utf-8"))["n_tokens"] - 1
        with np.load(path) as arrays:
            where = np.nonzero(arrays["sample/positions"] == last)[0]
            if len(where) == 0:
                missing.append(i)
                continue
            states = torch.from_numpy(arrays["sample/states"][:, where[0]]).float()
            b1 = torch.from_numpy(arrays["sample/b1"][where[0]]).float()
        sites.setdefault("prelude output", []).append(rms_normalise(b1))
        for k in range(states.shape[0]):
            sites.setdefault(f"state of pass {k + 1}", []).append(reader_view(states[k], hidden))
        kept.append(i)
    return {"ids": kept, "missing": missing, "sites": {name: torch.stack(values) for name, values in sites.items()}}


def probe_run(run_dir: Path, prompt_file: Path, hidden: int, cfg: dict, decodable: float) -> list[dict]:
    """One row per category, value and site. ``cfg``: ``test_share``, ``seed``, ``l2``, ``min_prompts`` (values with
    fewer prompts, or with one class only, are left out), ``mlp`` (also run the non-linear probe; ``mlp_steps``
    training steps, 400 unless given)."""
    rows_by_category: dict[str, list[dict]] = {}
    for line in Path(prompt_file).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if labels_for(row) and (Path(run_dir) / "prompts" / f"{row['id']}.json").exists():
            rows_by_category.setdefault(row["category"], []).append(row)
    out = []
    for category, rows in rows_by_category.items():
        fit_ids, test_ids = split(rows, cfg["test_share"], cfg["seed"])
        data = last_position_sites(run_dir, fit_ids + test_ids, hidden)
        index = {i: n for n, i in enumerate(data["ids"])}
        labels = {r["id"]: labels_for(r) for r in rows}
        for name in dict.fromkeys(key for r in rows for key in labels[r["id"]]):
            fit = [i for i in fit_ids if i in index and name in labels[i]]
            test = [i for i in test_ids if i in index and name in labels[i]]
            classes = sorted({labels[i][name] for i in fit}, key=str)
            test = [i for i in test if labels[i][name] in classes]
            if len(fit) + len(test) < cfg["min_prompts"] or len(classes) < 2 or not test:
                continue
            y_fit = torch.tensor([classes.index(labels[i][name]) for i in fit])
            y_test = torch.tensor([classes.index(labels[i][name]) for i in test])
            most_common = float(torch.bincount(y_test, minlength=len(classes)).max()) / len(y_test)
            for site, x in data["sites"].items():
                x_fit, x_test = x[[index[i] for i in fit]], x[[index[i] for i in test]]
                g = torch.Generator().manual_seed(cfg["seed"])
                linear = probe_selectivity(x_fit, y_fit, x_test, y_test, len(classes), g, l2=cfg["l2"])
                linear.pop("probe")
                row = {
                    "category": category,
                    "label": name,
                    "site": site,
                    "classes": len(classes),
                    "chance": 1 / len(classes),
                    "most_common_class_share": most_common,
                    "fit_prompts": len(fit),
                    "test_prompts": len(test),
                    "linear": linear,
                }
                best = linear["selectivity"]
                if cfg.get("mlp"):
                    row["mlp"] = mlp_probe_selectivity(x_fit, y_fit, x_test, y_test, len(classes), g, seed=cfg["seed"], steps=cfg.get("mlp_steps", 400))
                    best = max(best, row["mlp"]["selectivity"])
                row["decodable"] = bool(best >= decodable)
                out.append(row)
    return out


def table(rows: list[dict]) -> str:
    header = ["category", "value", "site", "classes", "prompts fit / test", "linear probe: accuracy", "control", "selectivity",
              "one-hidden-layer probe: accuracy", "control", "selectivity", "decodable"]  # fmt: skip
    body = []
    for r in rows:
        mlp = r.get("mlp")
        body.append(
            [r["category"], r["label"], r["site"], r["classes"], f"{r['fit_prompts']} / {r['test_prompts']}"]
            + [fmt(r["linear"][key], 3) for key in ("accuracy", "control_accuracy", "selectivity")]
            + ([fmt(mlp[key], 3) for key in ("accuracy", "control_accuracy", "selectivity")] if mlp else ["–"] * 3)
            + ["yes" if r["decodable"] else "no"]
        )
    return markdown_table(header, body)


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    commit = git_commit()
    out_dir, source = Path(cfg["output_dir"]), Path(cfg["source_run"])
    out_dir.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_cfg = yaml.safe_load(Path(source_manifest["config"]).read_text(encoding="utf-8"))
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    hidden = cfg["hidden_size"]
    t0 = time.time()
    rows = probe_run(source, Path(source_cfg["prompts"]["file"]), hidden, cfg["probe"], frozen["probe_decodable_selectivity"])
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": commit,
        "source_run": {"folder": str(source), "run_id": source_manifest["run_id"], "git_commit": source_manifest["git_commit"]},
        "decodable_means_selectivity_at_least": frozen["probe_decodable_selectivity"],
        "position": "the last position of each prompt",
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    (out_dir / "content.json").write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    text = "# Decodability of intermediate values, by pass\n\n"
    text += f"Generated by `loopmem.runs.inkling_content` from `{source}`. Probes on the last position of each prompt; held-out prompts (held-out cities for two-hop questions). "
    text += f"Decodable: selectivity of at least {frozen['probe_decodable_selectivity']} for either probe. Decodable does not mean used.\n\n"
    (out_dir / "content.md").write_text(text + table(rows), encoding="utf-8", newline="\n")
    log(f"{len(rows)} rows -> {out_dir / 'content.md'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
