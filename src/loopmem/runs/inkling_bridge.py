"""Is the bridge entity of a two-hop question carried between passes and used? (NOTES/decisions.md D123.)

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_bridge configs/<run>.yaml fit   # no model
    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_bridge configs/<run>.yaml

Prediction 3 of the brief: on a prompt of several steps the loop carries an intermediate result from pass to pass.
For "The capital of the country where Marseille is located is" the intermediate result is the country. It can be
read from the state at the last position, more clearly after each pass (0.69 before the loop, 0.98 after three
passes). The transplant of Phase 3 was left inconclusive: six receivers, the last position only, and an answer
measure that scored a first token which is a space for many answers (results/phase3/SUMMARY.md).

Here a receiver prompt and a donor prompt ask the same relation about cities of different countries, on held-out
cities, and have the same number of tokens, so that they differ only in the tokens of the city. Pass k+1 of the
receiver is handed the donor's state of pass k (reader's view) at a set of positions, everything else its own:

- everything from the city on (before the city the two prompts have the same state): the whole message;
- the city's tokens only; the positions between the city and the last; the last position only;
- at the last position, only the subspace in which the class means of the bridge country differ
  (``inkling_transplant.fit_value``), next to the frozen number of matched random subspaces.

And one reference of the other kind: pass k+1 keeps its own message and starts from the donor's prelude output
(the depth-wise input of a pass) from the city on. The embeddings every layer also reads stay the receiver's.

The answer measure is the whole answer under teacher forcing: the log-probability of the donor's answer minus that
of the receiver's own, summed over the answers' tokens. A leading space or colon the model likes to write first
cancels in the difference. Per edit: how far that preference moves from the receiver's own value towards the value
on the donor's prompt, and whether the donor's answer becomes the likelier one.

Everything is at the shipped three passes: in distribution. Outputs: ``fit.json``, ``fit.npz``,
``pairs/<receiver>__<donor>.json`` (resumable), ``summary.json``, ``tables.md``, ``manifest.json``.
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
from loopmem.interventions.batched_tests import edit_rows
from loopmem.interventions.counter_swap import reader_view
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_phase3 import device_of, load_model, to_jsonable
from loopmem.runs.inkling_transplant import fit_value
from loopmem.runs.toy_summary import fmt, table

SETS = ("from_the_city_on", "the_city", "between_the_city_and_the_last", "the_last")
LABEL = "bridge_country"


def two_hop_rows(prompt_file: str) -> list[dict]:
    return [row for row in (json.loads(line) for line in Path(prompt_file).read_text(encoding="utf-8").splitlines()) if row["category"] == "two_hop"]


def fit(cfg: dict, n_controls: int) -> tuple[dict, dict]:
    """The bridge country's subspace at the last position of the states pass 2 and pass 3 read, and its controls,
    from the stored states of the fit cities. Returns the report and the arrays."""
    source = Path(cfg["source_run"])
    rows = [row for row in two_hop_rows(cfg["prompts"]["file"]) if (source / "prompts" / f"{row['id']}.json").exists()]
    with np.load(source / "raw" / f"{rows[0]['id']}.npz") as arrays:
        hidden = arrays["sample/states"].shape[-1] // 2
    fitted = fit_value(source, rows, LABEL, cfg["tests"]["ks"], hidden, cfg["probe"], n_controls)
    stored = {}
    for k, entry in fitted["passes"].items():
        stored[f"basis/pass{k}"] = entry["basis"].numpy()
        stored.update({f"control/pass{k}/{i}": b.numpy() for i, b in enumerate(entry["controls"])})
    report = {
        "hidden": hidden, "classes": len(fitted["classes"]), "fit_prompts": fitted["fit_ids"], "held_out_prompts": fitted["test_ids"], "labels": fitted["labels"],
        "dim": {str(k): int(entry["basis"].shape[0]) for k, entry in fitted["passes"].items()},
        "variance_share": {str(k): entry["variance_share"] for k, entry in fitted["passes"].items()}, "controls_per_subspace": n_controls,
    }  # fmt: skip
    return report, stored


def load_fit(out_dir: Path) -> dict:
    report = json.loads((out_dir / "fit.json").read_text(encoding="utf-8"))
    bases, controls = {}, {}
    with np.load(out_dir / "fit.npz") as arrays:
        for name in arrays.files:
            parts = name.split("/")
            if parts[0] == "basis":
                bases[int(parts[1][4:])] = torch.from_numpy(arrays[name])
            else:
                controls.setdefault(int(parts[1][4:]), {})[int(parts[2])] = torch.from_numpy(arrays[name])
    return {"report": report, "bases": bases, "controls": {k: [found[i] for i in sorted(found)] for k, found in controls.items()}}


def aligned(a: list[int], b: list[int]) -> bool:
    """Same number of tokens, different somewhere, and the same last token: the two prompts then differ in the
    city's tokens alone, at the same positions."""
    return len(a) == len(b) and a != b and a[-1] == b[-1]


def position_sets(a: list[int], b: list[int]) -> dict[str, list[int]]:
    """The positions an edit is made at, for two aligned prompts. The city is the stretch from the first to the
    last position at which the prompts differ."""
    differ = [t for t in range(len(a)) if a[t] != b[t]]
    first, end, last = differ[0], differ[-1] + 1, len(a) - 1
    return dict(zip(SETS, (list(range(first, last + 1)), list(range(first, end)), list(range(end, last)), [last])))


def choose_pairs(rows: dict, report: dict, per_receiver: int, seed: int) -> list[tuple[str, str]]:
    """``(receiver, donor)`` among the held-out prompts: the donor asks the same relation about a city of another
    country, has another answer, and is aligned with the receiver. Up to ``per_receiver`` donors each, drawn with
    ``seed``."""
    labels, rng, pairs = report["labels"], random.Random(seed), []
    held = [i for i in report["held_out_prompts"] if i in rows]
    for i in held:
        a = rows[i]
        donors = [
            j for j in held
            if labels[j] != labels[i] and rows[j]["answer"] != a["answer"] and rows[j]["meta"]["relation"] == a["meta"]["relation"] and aligned(a["input_ids"], rows[j]["input_ids"])
        ]  # fmt: skip
        pairs.extend((i, j) for j in rng.sample(sorted(donors), min(per_receiver, len(donors))))
    return pairs


def whole_swap(state: torch.Tensor, content: torch.Tensor, hidden: int) -> torch.Tensor:
    """The state whose reader's view is ``content``, each block sum at the length the state has there."""
    view = reader_view(state, hidden)
    scales = [
        torch.linalg.vector_norm(block.float(), dim=-1, keepdim=True) / torch.linalg.vector_norm(seen, dim=-1, keepdim=True)
        for block, seen in ((state[..., :hidden], view[..., :hidden]), (state[..., hidden:], view[..., hidden:]))
    ]
    return torch.cat([content[..., :hidden] * scales[0], content[..., hidden:] * scales[1]], dim=-1).to(state.dtype)


@torch.no_grad()
def transplant_pair(model, receiver: dict, donor: dict, fitted: dict, ks: list[int], passes: int) -> dict:
    """Every edit on one receiver with one donor. Log-probabilities are of a whole answer given the prompt."""
    t0 = time.time()
    device, hidden = device_of(model), model.config.hidden_size
    ids_r, ids_d = receiver["input_ids"], donor["input_ids"]
    n = len(ids_r)
    sets = position_sets(ids_r, ids_d)
    answers = {"own": receiver["answer_ids"], "donor": donor["answer_ids"]}

    def bound(prompt_ids: list[int], answer_ids: list[int], rows: int = 1):
        return inkling_loop.bind(model, torch.tensor(prompt_ids + answer_ids, device=device)[None].expand(rows, -1))

    def score(logits: torch.Tensor, answer_ids: list[int]) -> list[float]:
        log_p = torch.log_softmax(logits[:, n - 1 : n - 1 + len(answer_ids)].double(), dim=-1)
        wanted = torch.tensor(answer_ids, device=logits.device)[None, :, None].expand(logits.shape[0], -1, 1)
        return log_p.gather(-1, wanted).sum(dim=(1, 2)).tolist()

    out: dict = {"receiver": receiver["id"], "donor": donor["id"], "relation": receiver["meta"]["relation"], "n_tokens": n, "positions": {k: len(v) for k, v in sets.items()},
                 "clean": {}, "donor_prompt": {}, "edits": {str(k): {} for k in ks}}  # fmt: skip
    donor_states = donor_prelude = None
    for which, answer_ids in answers.items():
        loop = bound(ids_d, answer_ids)
        states = loop.run(passes)
        out["donor_prompt"][which] = score(loop.readout(states[-1]), answer_ids)[0]
        if donor_states is None:  # a causal model: the first n positions are the donor prompt's own, whatever follows
            donor_states, donor_prelude = states[:, :, :n], loop.prelude_output[:, :n]
    for which, answer_ids in answers.items():
        loop = bound(ids_r, answer_ids)
        clean = loop.run(passes)
        out["clean"][which] = score(loop.readout(clean[-1]), answer_ids)[0]
        for k in ks:
            at = clean[k - 1]
            content = reader_view(at, hidden).clone()
            content[:, :n] = reader_view(donor_states[k - 1], hidden)

            def finish(state: torch.Tensor, lp, first_done: bool = False) -> list[float]:
                for _ in range(k + 1 if first_done else k, passes):
                    state = lp.step(state)
                return score(lp.readout(state), answer_ids)

            edited = at.expand(len(sets), -1, -1).clone()
            swapped = whole_swap(at, content, hidden)
            for row, positions in enumerate(sets.values()):
                edited[row, positions] = swapped[0, positions]
            whole = finish(edited, bound(ids_r, answer_ids, len(sets)))
            bases = torch.stack([fitted["bases"][k], *fitted["controls"][k]]).to(device)
            inside = finish(edit_rows(at.expand(bases.shape[0], -1, -1), bases, content, hidden, sets["the_last"]), bound(ids_r, answer_ids, bases.shape[0]))
            mixed = loop.prelude_output.clone()
            mixed[:, sets["from_the_city_on"]] = donor_prelude[:, sets["from_the_city_on"]]
            with loop.reading_prelude(mixed):
                started = loop.step(at)
            out["edits"][str(k)][which] = {"whole_view": dict(zip(sets, whole)), "subspace": inside[0], "controls": inside[1:], "prelude_output": finish(started, loop, first_done=True)[0]}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def preferences(record: dict) -> dict:
    """Log-probability of the donor's answer minus that of the receiver's own: on the receiver's prompt unedited, on
    the donor's prompt, and under every edit."""
    out = {"clean": record["clean"]["donor"] - record["clean"]["own"], "donor_prompt": record["donor_prompt"]["donor"] - record["donor_prompt"]["own"], "edits": {}}
    for k, by in record["edits"].items():
        own, other = by["own"], by["donor"]
        entry = {f"whole_view/{name}": other["whole_view"][name] - own["whole_view"][name] for name in own["whole_view"]}
        entry["subspace"] = other["subspace"] - own["subspace"]
        entry["prelude_output"] = other["prelude_output"] - own["prelude_output"]
        entry["controls"] = [a - b for a, b in zip(other["controls"], own["controls"])]
        out["edits"][k] = entry
    return out


def summarise(records: list[dict]) -> dict:
    """Per edited state and edit: the mean shift of the preference, the share of the way from the receiver's own
    value to the donor prompt's (over all pairs together), and the share of pairs where the donor's answer becomes
    the likelier one. For all pairs and for the pairs where the model prefers the right answer on both prompts."""
    found = [preferences(r) for r in records]

    def over(chosen: list[dict]) -> dict:
        if not chosen:
            return {"pairs": 0}
        clean, target = np.array([p["clean"] for p in chosen]), np.array([p["donor_prompt"] for p in chosen])
        gap = float((target - clean).sum())
        out: dict = {"pairs": len(chosen), "preference_unedited": float(clean.mean()), "preference_on_the_donor_prompt": float(target.mean()), "edited_state_of_pass": {}}
        for k in chosen[0]["edits"]:
            rows = {}
            for name in chosen[0]["edits"][k]:
                if name == "controls":
                    continue
                values = np.array([p["edits"][k][name] for p in chosen])
                rows[name] = {"shift": float((values - clean).mean()), "share_of_the_way": float((values - clean).sum()) / gap, "donor_answer_likelier": float((values > 0).mean())}
            controls = np.array([p["edits"][k]["controls"] for p in chosen])  # [pairs, controls]
            share = (controls - clean[:, None]).sum(0) / gap
            rows["controls"] = {"share_of_the_way": {"min": float(share.min()), "median": float(np.median(share)), "max": float(share.max())},
                                "subspace_above_every_control": bool(rows["subspace"]["share_of_the_way"] > share.max())}  # fmt: skip
            out["edited_state_of_pass"][k] = rows
        return out

    knows = [p for p in found if p["clean"] < 0 < p["donor_prompt"]]
    return {"all_pairs": over(found), "pairs_where_the_model_prefers_the_right_answer_on_both_prompts": over(knows), "donor_answer_likelier_unedited": float(np.mean([p["clean"] > 0 for p in found]))}


NAMES = {
    "whole_view/from_the_city_on": "the whole message, from the city on", "whole_view/the_city": "the message at the city's tokens",
    "whole_view/between_the_city_and_the_last": "the message between the city and the last position", "whole_view/the_last": "the message at the last position",
    "subspace": "the bridge-country subspace at the last position", "prelude_output": "the donor's prelude output instead (own message)",
}  # fmt: skip


def tables(summary: dict, dims: dict) -> str:
    text = (
        "# Is the bridge entity of a two-hop question carried between passes and used?\n\nGenerated by `loopmem.runs.inkling_bridge`. In distribution: the shipped three "
        "passes. A pass of the receiver is handed the donor's state at some positions. Preference: log-probability of the donor's whole answer minus that of the receiver's own, nats. "
        "Share of the way: from the receiver's unedited preference (0) to the preference on the donor's own prompt (1), over all pairs together.\n"
    )
    for title, key in (("All pairs", "all_pairs"), ("Pairs where the model prefers the right answer on both prompts", "pairs_where_the_model_prefers_the_right_answer_on_both_prompts")):
        s = summary[key]
        if not s["pairs"]:
            continue
        text += f"\n## {title} ({s['pairs']})\n\nPreference unedited {fmt(s['preference_unedited'], 2)}; on the donor's prompt {fmt(s['preference_on_the_donor_prompt'], 2)}.\n\n"
        rows = []
        for k, by in s["edited_state_of_pass"].items():
            for name, label in NAMES.items():
                e = by[name]
                controls = "" if name != "subspace" else f"{fmt(by['controls']['share_of_the_way']['min'], 3)} to {fmt(by['controls']['share_of_the_way']['max'], 3)}"
                what = label if name != "subspace" else f"{label} ({dims[k]} dimensions)"
                rows.append([f"pass {int(k) + 1} reads", what, fmt(e["shift"], 2), fmt(e["share_of_the_way"], 3), controls, fmt(100 * e["donor_answer_likelier"], 1)])
        text += table(["edited", "handed from the donor", "shift of the preference", "share of the way", "matched random subspaces", "donor's answer likelier, % of pairs"], rows)
    return text


def main(config_path: str, mode: str = "run") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    (out_dir / "pairs").mkdir(parents=True, exist_ok=True)
    frozen = yaml.safe_load(Path("thresholds.yaml").read_text(encoding="utf-8"))["other_frozen_values"]
    t = cfg["tests"]
    if mode == "fit" or not (out_dir / "fit.npz").exists():
        report, arrays = fit(cfg, frozen["random_controls_per_subspace"])
        report["git_commit"] = git_commit()
        (out_dir / "fit.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        np.savez_compressed(out_dir / "fit.npz", **arrays)
        log(f"fit: {report['classes']} countries, {len(report['fit_prompts'])} fit prompts, {len(report['held_out_prompts'])} held out, dimensions {report['dim']}")
        if mode == "fit":
            return
    fitted = load_fit(out_dir)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    model, tokenizer, loaded_as = load_model(cfg)
    rows = {}
    for row in two_hop_rows(cfg["prompts"]["file"]):
        row["input_ids"] = tokenizer.encode(row["text"], add_special_tokens=True)
        row["answer_ids"] = tokenizer.encode(row["answer"], add_special_tokens=False)
        rows[row["id"]] = row
    pairs = choose_pairs(rows, fitted["report"], t["donors_per_receiver"], t["seed"])
    passes = cfg["model"]["shipped_passes"]
    manifest = {
        "run_id": cfg["run_id"], "config": config_path, "config_sha256": file_sha256(Path(config_path)), "git_commit": git_commit(), "fit_git_commit": fitted["report"].get("git_commit"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "model": cfg["model"], "loaded_as": loaded_as, "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "pairs": pairs, "in_distribution": f"every run here has the shipped {passes} passes", "frozen_controls_per_subspace": frozen["random_controls_per_subspace"],
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device_of(model)), "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None},
    }  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(pairs)} pairs from {len(fitted['report']['held_out_prompts'])} held-out prompts")
    for index, (receiver, donor) in enumerate(pairs):
        target = out_dir / "pairs" / f"{receiver}__{donor}.json"
        if not target.exists():
            record = transplant_pair(model, rows[receiver], rows[donor], fitted, t["ks"], passes)
            target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
            if index % 20 == 0:
                log(f"[{index + 1}/{len(pairs)}] {receiver} <- {donor}: {record['seconds']:.1f}s")
    records = [json.loads((out_dir / "pairs" / f"{receiver}__{donor}.json").read_text(encoding="utf-8")) for receiver, donor in pairs]
    summary = summarise(records)
    (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, fitted["report"]["dim"]), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
