"""Phase 2 follow-up: does the end state depend on the initial state?

    uv run python -m loopmem.runs.huginn_seeds configs/phase2_huginn_seeds.yaml

The full run started every eighth prompt from a second initial state. In one prompt of 214 the two runs settled,
from one position on, to states far apart (NOTES/decisions.md, D63). This runner starts each prompt from several
seeded initial states, follows all of them, and compares the end states position by position.

For each prompt, for every start and position: the relative step of the last recurrence, the top-1 token the coda
reads from the end state, and the group of the end state. A start is settled at a position when its last step is
at most ``floor``. Two settled end states are in one group when they are within ``same_tolerance`` of each other
(relative to the state's length). A position where the settled end states fall into more than one group is a
split.

For a prompt with a split, at the first split position, between the first start of each of the two largest
groups (called a and b):

- the leading eigenvalues of the one-position map at each end state: does each of them attract;
- starts on the straight line from one end state to the other: where does the outcome change;
- starts mixed from the two initial states, which say what part of the initial state decides. Huginn is causal, so
  the initial state after the split position cannot change what happens at it: the two mixed starts that differ
  only there have to end alike, which checks the procedure.

Resumable: one JSON per prompt under ``<output_dir>/prompts/``. The two end states of a split are kept under
``<output_dir>/states/``.
"""

import json
import platform
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import huginn
from loopmem.jacobian.operator import jacobian_operator
from loopmem.jacobian.passes import arnoldi
from loopmem.loop import PassLoop
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.huginn_phase2 import device_of, select_prompts, to_jsonable

Bind = Callable[
    ..., PassLoop
]  # bind(starts, forward_ad=False): the loop on this prompt for a batch of starts


def relative_distance(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """``|x - reference| / |reference|`` over the last dimension."""
    return torch.linalg.vector_norm(x - reference, dim=-1) / torch.linalg.vector_norm(
        reference, dim=-1
    )


@torch.no_grad()
def follow(
    bind: Bind, starts: torch.Tensor, recurrences: int, batch: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """End states ``[starts, positions, dim]`` and the relative step of the last recurrence ``[starts, positions]``.
    Only the last two states of a run are held, so a batch costs little memory."""
    if starts.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"end states are compared in float32 or float64, not {starts.dtype}"
        )
    ends, last = [], []
    for i in range(0, starts.shape[0], batch):
        state = starts[i : i + batch]
        loop = bind(state)
        previous = state
        for _ in range(recurrences):
            previous, state = state, loop.step(state)
        ends.append(state)
        last.append(relative_distance(state, previous))
    return torch.cat(ends), torch.cat(last)


def group_states(
    ends: torch.Tensor, settled: torch.Tensor, tolerance: float
) -> list[int]:
    """Groups of the end states of one position, ``ends [starts, dim]``. A settled state joins the first group
    whose first member is within ``tolerance`` of it, or opens a new group. A state that is not settled gets -1."""
    firsts: list[torch.Tensor] = []
    out = []
    for state, done in zip(ends, settled.tolist()):
        if not done:
            out.append(-1)
            continue
        for g, first in enumerate(firsts):
            if float(relative_distance(state, first)) < tolerance:
                out.append(g)
                break
        else:
            firsts.append(state)
            out.append(len(firsts) - 1)
    return out


def side(
    state: torch.Tensor, a: torch.Tensor, b: torch.Tensor, tolerance: float
) -> dict:
    """Which of two end states a state at one position is at."""
    to_a, to_b = float(relative_distance(state, a)), float(relative_distance(state, b))
    return {
        "ends_at": "a" if to_a < tolerance else "b" if to_b < tolerance else "neither",
        "distance_to_a": to_a,
        "distance_to_b": to_b,
    }


def split_details(
    bind: Bind,
    starts: torch.Tensor,
    ends: torch.Tensor,
    groups_at: list[int],
    position: int,
    cfg: dict,
) -> tuple[dict, dict]:
    """What is measured at the first split position (module docstring). Returns the record and the two end states."""
    c = cfg["seeds"]
    sizes = Counter(g for g in groups_at if g >= 0)
    (ga, _), (gb, _) = sizes.most_common(2)
    ka, kb = groups_at.index(ga), groups_at.index(gb)
    a, b = ends[ka], ends[kb]
    out: dict = {
        "position": position,
        "group_sizes": [sizes[g] for g in sorted(sizes)],
        "groups_compared": [ga, gb],
        "start_index": {"a": ka, "b": kb},
        "distance_between": relative_distance(b, a).double().cpu().numpy(),
        "eigenvalues": {},
    }
    j = cfg["jacobian"]
    for name, end in (("a", a), ("b", b)):
        t0 = time.time()
        base = end[None]
        op = jacobian_operator(
            bind(base, forward_ad=True).position_map(base, position),
            base[0, position].clone(),
        )
        result = arnoldi(
            op,
            j["k"],
            ncv=j["ncv"],
            tol=j["tol"],
            maxiter=j["maxiter"],
            seed=j.get("seed", 0),
        )
        result["seconds"] = round(time.time() - t0, 1)
        out["eigenvalues"][name] = result

    def outcomes(given: torch.Tensor, recurrences: int) -> list[dict]:
        reached, last = follow(bind, given, recurrences, c["batch"])
        rows = []
        for state, step in zip(reached[:, position], last[:, position]):
            rows.append(
                {
                    **side(state, a[position], b[position], c["same_tolerance"]),
                    "last_step": float(step),
                    "settled": bool(step <= c["floor"]),
                }
            )
        return rows

    shares = cfg["line"]["shares"]
    on_line = torch.stack([(1 - t) * a + t * b for t in shares])
    out["line"] = [
        {"share": t, **row}
        for t, row in zip(shares, outcomes(on_line, cfg["line"]["recurrences"]))
    ]

    xa, xb = starts[ka], starts[kb]
    mixes = {}
    for name, (own, other) in {"a": (xa, xb), "b": (xb, xa)}.items():
        other_name = "b" if name == "a" else "a"
        at = own.clone()
        at[position] = other[position]
        onward = own.clone()
        onward[position:] = other[position:]
        mixes[f"{name}_with_{other_name}_at_position"] = at
        mixes[f"{name}_with_{other_name}_from_position"] = onward
    out["mixed_starts"] = dict(
        zip(mixes, outcomes(torch.stack(list(mixes.values())), c["recurrences"]))
    )
    return out, {"a": a.cpu().numpy(), "b": b.cpu().numpy()}


def analyse_starts(
    bind: Bind, starts: torch.Tensor, cfg: dict
) -> tuple[dict, dict | None]:
    """Everything recorded for one prompt from its starts ``[starts, positions, dim]``. Returns the record and, when
    there is a split, the two end states compared."""
    c = cfg["seeds"]
    t0 = time.time()
    ends, last = follow(bind, starts, c["recurrences"], c["batch"])
    settled = last <= c["floor"]
    with torch.no_grad():
        top1 = torch.stack(
            [bind(end[None]).readout(end[None])[0].argmax(-1) for end in ends]
        )
    groups = [
        group_states(ends[:, p], settled[:, p], c["same_tolerance"])
        for p in range(ends.shape[1])
    ]
    n_groups = [len(set(g) - {-1}) for g in groups]
    first_split = next((p for p, n in enumerate(n_groups) if n > 1), None)
    record: dict = {
        "recurrences": c["recurrences"],
        "floor": c["floor"],
        "same_tolerance": c["same_tolerance"],
        "last_step": last.double().cpu().numpy(),
        "distance_to_first": relative_distance(ends, ends[:1]).double().cpu().numpy(),
        "top1": top1.cpu().numpy(),
        "groups": groups,
        "n_groups": n_groups,
        "first_split": first_split,
        "seconds": {"starts": round(time.time() - t0, 1)},
    }
    kept = None
    if first_split is not None:
        t0 = time.time()
        record["split"], kept = split_details(
            bind, starts, ends, groups[first_split], first_split, cfg
        )
        record["seconds"]["split"] = round(time.time() - t0, 1)
    return record, kept


def analyse_prompt(
    model, prompt: dict, seeds: list[int], cfg: dict
) -> tuple[dict, dict | None]:
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))
    injected = huginn.embed(model, ids[None])

    def bind(starts: torch.Tensor, forward_ad: bool = False) -> PassLoop:
        return huginn.HuginnLoop(
            model,
            injected.expand(starts.shape[0], -1, -1),
            starts,
            forward_ad=forward_ad,
        )

    starts = torch.cat([huginn.initial_state(model, injected, seed) for seed in seeds])
    record, kept = analyse_starts(bind, starts, cfg)
    return {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": len(prompt["input_ids"]),
        "seeds": seeds,
        **record,
    }, kept


# ---------------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------------


def moving_positions(record: dict, moving: float) -> dict:
    """Positions (the first left out) by how the starts end there: ``all_settled``, ``none_settled``, ``mixed`` (some
    starts settled and some still moving by more than ``moving``), ``slow`` (the rest: some start between the two)."""
    last = np.asarray(record["last_step"])[:, 1:]
    settled, still = last <= record["floor"], last > moving
    kinds = np.where(
        settled.all(0),
        "all_settled",
        np.where(
            settled.any(0) & still.any(0),
            "mixed",
            np.where(still.all(0), "none_settled", "slow"),
        ),
    )
    return {
        k: [int(p) + 1 for p in np.flatnonzero(kinds == k)]
        for k in ("all_settled", "none_settled", "mixed", "slow")
    }


def leading_modulus(result: dict) -> str:
    if not result["n_returned"]:
        return "–"
    top = max(abs(complex(r, i)) for r, i in zip(result["real"], result["imag"]))
    return f"{top:.3f}" + ("" if result["converged"] else " (not converged)")


def tables(records: list[dict], moving: float) -> str:
    n = len(records)
    split = [r for r in records if r["first_split"] is not None]
    kinds = {r["id"]: moving_positions(r, moving) for r in records}
    mixed = [r for r in records if kinds[r["id"]]["mixed"]]
    never = [r for r in records if kinds[r["id"]]["none_settled"]]
    one_state = [
        r
        for r in records
        if r["first_split"] is None
        and not any(kinds[r["id"]][k] for k in ("none_settled", "mixed", "slow"))
    ]
    counts = Counter(len(r["seeds"]) for r in records)
    text = "# Several initial states per prompt\n\nGenerated by `loopmem.runs.huginn_seeds`. `[measured]`\n\n"
    text += (
        f"{n} prompts; starts per prompt: "
        + ", ".join(f"{k} ({v} prompts)" for k, v in sorted(counts.items()))
        + ".\n"
    )
    if records:
        r = records[0]
        text += (
            f"{r['recurrences']} recurrences. Settled: last relative step at most {r['floor']:g}. Same end state: within "
            f"{r['same_tolerance']:g} of the state's length. Still moving: last step above {moving:g}. The first position is left out of the counts.\n"
        )
    text += "\n## Counts\n\n| | Prompts |\n|---|---|\n"
    text += f"| Every start settles at every position, to one end state | {len(one_state)} of {n} |\n"
    text += (
        f"| More than one settled end state at some position | {len(split)} of {n} |\n"
    )
    text += f"| At some position some starts settle and others keep moving | {len(mixed)} of {n} |\n"
    text += f"| At some position no start settles and all keep moving | {len(never)} of {n} |\n"
    categories = sorted({r["category"] for r in records})
    text += "\n| Category | Prompts | More than one settled end state | Some settle, some keep moving | None settles |\n|---|---|---|---|---|\n"
    ids = [{r["id"] for r in group} for group in (split, mixed, never)]
    for cat in categories:
        rows = [r["id"] for r in records if r["category"] == cat]
        text += (
            f"| {cat} | {len(rows)} | "
            + " | ".join(str(sum(i in group for i in rows)) for group in ids)
            + " |\n"
        )

    text += "\n## Prompts with more than one settled end state\n\n"
    if not split:
        text += "None.\n"
    for r in split:
        s = r["split"]
        p = s["position"]
        between = np.asarray(s["distance_between"])
        top1 = np.asarray(r["top1"])
        differs = [
            int(q) for q in range(top1.shape[1]) if len(set(top1[:, q].tolist())) > 1
        ]
        text += f"### `{r['id']}` ({r['category']}, {r['n_tokens']} tokens, {len(r['seeds'])} starts)\n\n"
        text += (
            f"- First split at position {p}"
            + (
                f" (token `{r['token_at_split']!r}`)"
                if r.get("token_at_split") is not None
                else ""
            )
            + ".\n"
        )
        text += f"- Settled end states there: {len(s['group_sizes'])}, reached by {', '.join(str(v) for v in s['group_sizes'])} starts"
        text += f"; {sum(g == -1 for g in r['groups'][p])} starts not settled there.\n"
        text += f"- Distance between end states a and b: {between[p]:.3f} at position {p}, {between[-1]:.3f} at the last position; below the tolerance at every position before {p}: {'yes' if (between[:p] < r['same_tolerance']).all() else 'NO'}.\n"
        text += (
            f"- Starts disagree on the top-1 token at {len(differs)} positions"
            + (f" (first {differs[0]}, last {differs[-1]})" if differs else "")
            + ".\n"
        )
        text += f"- Leading eigenvalue modulus of the one-position map at position {p}: {leading_modulus(s['eigenvalues']['a'])} at a, {leading_modulus(s['eigenvalues']['b'])} at b.\n"
        text += "\n| Start on the line from a to b, share of the way | Ends at | Distance to a | Distance to b | Settled |\n|---|---|---|---|---|\n"
        for row in s["line"]:
            text += f"| {row['share']:g} | {row['ends_at']} | {row['distance_to_a']:.2e} | {row['distance_to_b']:.2e} | {'yes' if row['settled'] else 'no'} |\n"
        text += "\n| Mixed start | Ends at | Settled |\n|---|---|---|\n"
        names = {
            "a_with_b_at_position": "a's initial state, b's at the split position only",
            "a_with_b_from_position": "a's initial state, b's from the split position on",
            "b_with_a_at_position": "b's initial state, a's at the split position only",
            "b_with_a_from_position": "b's initial state, a's from the split position on",
        }
        for key, label in names.items():
            row = s["mixed_starts"][key]
            text += f"| {label} | {row['ends_at']} | {'yes' if row['settled'] else 'no'} |\n"
        text += "\n"

    text += "\n## Prompts where some starts settle and others keep moving\n\n"
    if not mixed:
        text += "None.\n"
    else:
        text += "| Prompt | Category | Tokens | Starts | Positions where this happens | First | Settled starts there | Largest last step there |\n|---|---|---|---|---|---|---|---|\n"
        for r in mixed:
            where = kinds[r["id"]]["mixed"]
            last = np.asarray(r["last_step"])[:, where[0]]
            text += f"| `{r['id']}` | {r['category']} | {r['n_tokens']} | {len(r['seeds'])} | {len(where)} | {where[0]} | {int((last <= r['floor']).sum())} | {last.max():.2e} |\n"
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    raw_dir, states_dir = out_dir / "prompts", out_dir / "states"
    raw_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    c = cfg["seeds"]

    snapshot = huginn.snapshot_dir()
    t0 = time.time()
    model = huginn.load_model(
        snapshot,
        dtype=getattr(torch, cfg["model"]["dtype"]),
        device=cfg["model"]["device"],
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    log(f"model loaded in {time.time() - t0:.0f}s")
    limit = cfg["prompts"].pop("limit", None)
    ordered = select_prompts(cfg, tokenizer)  # the full run's order
    by_id = {p["id"]: p for p in ordered}
    first = [by_id[i] for i in cfg["prompts"].get("first", [])]
    prompts = first + [p for p in ordered[:limit] if p not in first]
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_revision": huginn.HUGINN_REVISION,
        "reviewed_code_sha256": huginn.REVIEWED_SHA256,
        "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "prompts": [
            {"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])}
            for p in prompts
        ],
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
        },
        "host": {
            "platform": platform.platform(),
            "device": str(device_of(model)),
            "gpu": torch.cuda.get_device_name(0)
            if device_of(model).type == "cuda"
            else None,
        },
        "precision": f"weights {cfg['model']['dtype']}, forward {cfg['model']['dtype']}, Jacobian products {cfg['model']['dtype']}, Arnoldi float64",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8", newline="\n"
    )
    log(
        f"{len(prompts)} prompts, {c['count']} starts each, {c['recurrences']} recurrences"
    )

    def write_tables() -> None:
        done = [
            json.loads((raw_dir / f"{p['id']}.json").read_text(encoding="utf-8"))
            for p in prompts
            if (raw_dir / f"{p['id']}.json").exists()
        ]
        (out_dir / "tables.md").write_text(
            tables(done, c["moving"]), encoding="utf-8", newline="\n"
        )

    for index, prompt in enumerate(prompts):
        target = raw_dir / f"{prompt['id']}.json"
        if target.exists():
            continue
        t0 = time.time()
        count = c.get("count_for", {}).get(prompt["id"], c["count"])
        record, kept = analyse_prompt(
            model, prompt, list(range(c["first"], c["first"] + count)), cfg
        )
        if kept is not None:
            record["token_at_split"] = tokenizer.decode(
                [prompt["input_ids"][record["first_split"]]]
            )
            states_dir.mkdir(exist_ok=True)
            np.savez_compressed(states_dir / f"{prompt['id']}.npz", **kept)
        target.write_text(
            json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n"
        )
        note = (
            f"split at position {record['first_split']}"
            if kept is not None
            else "no split"
        )
        log(
            f"[{index + 1}/{len(prompts)}] {prompt['id']} ({len(prompt['input_ids'])} tokens, {count} starts): {note}; {time.time() - t0:.0f}s"
        )
        if kept is not None or (index + 1) % c.get("tables_every", 50) == 0:
            write_tables()
    write_tables()
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
