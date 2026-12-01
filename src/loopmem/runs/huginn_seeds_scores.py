"""The numbers the predictions of NOTES/decisions.md D63 are scored on, from the files of the run from several
initial states.

    uv run python -m loopmem.runs.huginn_seeds_scores results/phase2/seeds_v1 results/phase2/gpu_v1 data/prompts_v1.jsonl

No model is loaded. Reads the per-prompt records and the saved end states of ``loopmem.runs.huginn_seeds``, and
the per-prompt records of the full run (which followed the first of the starts to 512 recurrences). Writes
``d63_scores.json`` and ``d63_scores.md`` into the first directory. With a prompt file and the Huginn tokenizer on
this machine, the tokens each end state predicts are decoded; without them the token ids are given.

- How the starts of each prompt end, with an interval for each share of prompts.
- For each prompt with two settled end states: where they first differ, how far apart, the leading eigenvalues,
  what each predicts, where the outcome changes on the line between them, and what mixed starts end at.
- Whether the differences between the two end states point the same way in different prompts.
- What the full run says about the same prompts at recurrence 512.
"""

import json
import sys
from pathlib import Path

import numpy as np

from loopmem.runs.huginn_gpu_scores import load, wilson
from loopmem.runs.huginn_seeds import moving_positions

MOVING = (
    1e-3  # a start keeps moving at a position when its last relative step is above this
)
ROWS = (
    ("one", "Every start settles at every position, all to one end state"),
    ("two", "At some position the starts settle to two or more different states"),
    ("mixed", "At some position some starts settle and others keep moving"),
    ("none", "At some position no start settles and all keep moving"),
    ("slow", "None of these: at some position a start is between settled and moving"),
)


def row_of(record: dict, moving: float = MOVING) -> str:
    """The one row of the counts table a prompt is in. Checked in the order of ``ROWS`` after the first."""
    kinds = moving_positions(record, moving)
    if record["first_split"] is not None:
        return "two"
    if kinds["mixed"]:
        return "mixed"
    if kinds["none_settled"]:
        return "none"
    return "slow" if kinds["slow"] else "one"


def also_in(record: dict, moving: float = MOVING) -> list[str]:
    """Every row whose condition the prompt meets, to show that no prompt meets two."""
    kinds = moving_positions(record, moving)
    met = [
        name
        for name, hit in (
            ("two", record["first_split"] is not None),
            ("mixed", bool(kinds["mixed"])),
            ("none", bool(kinds["none_settled"])),
        )
        if hit
    ]
    return met


def moduli(result: dict) -> list[float]:
    return sorted(
        (abs(complex(r, i)) for r, i in zip(result["real"], result["imag"])),
        reverse=True,
    )


def boundary(line: list[dict]) -> dict:
    """Between which shares of the way from a to b the outcome changes, and whether it changes once."""
    ends = [row["ends_at"] for row in line]
    changes = [i for i in range(1, len(ends)) if ends[i] != ends[i - 1]]
    return {
        "changes": len(changes),
        "between": [line[changes[0] - 1]["share"], line[changes[0]]["share"]]
        if changes
        else None,
        "outcomes": sorted(set(ends)),
        "all_settled": all(row["settled"] for row in line),
    }


def split_row(record: dict, decode=None, input_ids: list[int] | None = None) -> dict:
    s = record["split"]
    ia, ib = s["start_index"]["a"], s["start_index"]["b"]
    top1 = np.asarray(record["top1"])
    last = np.asarray(record["last_step"])[:, 1:]
    differ = []
    for p in np.flatnonzero(top1[ia] != top1[ib]):
        entry = {"position": int(p), "a": int(top1[ia, p]), "b": int(top1[ib, p])}
        if decode is not None:
            entry["a_token"], entry["b_token"] = decode(entry["a"]), decode(entry["b"])
            if input_ids is not None:
                entry["after"] = decode(input_ids[p])
                entry["text_continues"] = (
                    decode(input_ids[p + 1]) if p + 1 < len(input_ids) else None
                )
        differ.append(entry)
    pos = s["position"]
    return {
        "id": record["id"],
        "category": record["category"],
        "n_tokens": record["n_tokens"],
        "starts": len(record["seeds"]),
        "position": pos,
        "token_at_split": record.get("token_at_split"),
        "group_sizes": [
            s["group_sizes"][g] for g in s["groups_compared"]
        ],  # at a, at b
        "first_start_ends_at": "a" if ia == 0 else ("b" if ib == 0 else None),
        "starts_0_and_1_end_apart": bool(
            record["groups"][pos][0] != record["groups"][pos][1]
        ),
        "distance_at_split": s["distance_between"][pos],
        "distance_at_last": s["distance_between"][-1],
        "alike_before": bool(
            max(s["distance_between"][1:pos], default=0.0) <= record["same_tolerance"]
        ),
        "positions_with_two": int(sum(1 for g in record["n_groups"][1:] if g > 1)),
        "largest_last_step": float(last.max()),
        "eigenvalues": {
            k: {
                "leading_modulus": moduli(e)[0],
                "leading_is_complex": bool(
                    abs(e["imag"][int(np.argmax(np.hypot(e["real"], e["imag"])))]) > 0
                ),
                "converged": e["converged"],
            }
            for k, e in s["eigenvalues"].items()
        },
        "top1_differs": differ,
        "line": boundary(s["line"]),
        "mixed_starts": {k: v["ends_at"] for k, v in s["mixed_starts"].items()},
    }


def difference_cosines(states_dir: Path, rows: list[dict]) -> dict:
    """Cosines between the differences a - b at each prompt's split position, and how spread each one is."""
    diffs = {}
    for row in rows:
        path = states_dir / f"{row['id']}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        diffs[row["id"]] = z["a"][row["position"]].astype(np.float64) - z["b"][
            row["position"]
        ].astype(np.float64)
    names = list(diffs)
    unit = {k: v / np.linalg.norm(v) for k, v in diffs.items()}
    return {
        "prompts": names,
        "cosine": [[float(unit[x] @ unit[y]) for y in names] for x in names],
        "width": int(len(next(iter(diffs.values())))) if diffs else None,
        "share_in_largest_100": {
            k: float(np.sort(v**2)[::-1][:100].sum() / (v**2).sum())
            for k, v in diffs.items()
        },
    }


def full_run_view(record: dict | None) -> dict | None:
    """What the full run (the first start, 512 recurrences) has for a prompt: the largest step late in the run,
    and whether its classifier leaves a position unsettled at the last window."""
    if record is None:
        return None
    step = np.asarray(record["relative_step"])[:, 1:]
    last_window = list(record["labels"])[-1]
    return {
        "largest_step": {
            int(n): float(step[i].max())
            for i, n in enumerate(record["report_steps"])
            if n >= 256
        },
        "last_recurrence": int(record["report_steps"][-1]),
        "largest_last_step": float(step[-1].max()),
        "unsettled_positions": int(
            sum(1 for x in record["labels"][last_window][1:] if x != "converged")
        ),
    }


def scores(
    seeds_dir: Path, full_dir: Path | None, decode=None, input_ids: dict | None = None
) -> dict:
    records = load(seeds_dir)
    full = load(full_dir) if full_dir else {}
    n = len(records)
    rows = {name: [] for name, _ in ROWS}
    overlaps = []
    for pid, r in records.items():
        rows[row_of(r)].append(pid)
        if len(also_in(r)) > 1:
            overlaps.append(pid)
    kinds = {pid: moving_positions(r, MOVING) for pid, r in records.items()}
    counts = {
        name: {"prompts": len(ids), "of": n, "interval": wilson(len(ids), n)}
        for name, ids in rows.items()
    }
    others = [
        pid for pid in rows["two"] if len(records[pid]["seeds"]) == 4
    ]  # the prompts not chosen for having a split
    n_others = sum(1 for r in records.values() if len(r["seeds"]) == 4)
    one = [records[pid] for pid in rows["one"]]
    far = [float(np.asarray(r["distance_to_first"])[:, 1:].max()) for r in one]
    splits = [
        split_row(records[pid], decode, (input_ids or {}).get(pid))
        for pid in rows["two"]
    ]
    mixed = []
    for pid in rows["mixed"]:
        r = records[pid]
        last = np.asarray(r["last_step"])
        settled_everywhere = [
            int(s)
            for s, row in zip(r["seeds"], last[:, 1:])
            if (row <= r["floor"]).all()
        ]
        distance = np.asarray(r["distance_to_first"])[:, 1:].max(axis=1)
        mixed.append(
            {
                "id": pid,
                "category": r["category"],
                "n_tokens": r["n_tokens"],
                "positions": len(kinds[pid]["mixed"]),
                "starts_settled_everywhere": settled_everywhere,
                "largest_last_step_by_start": [
                    float(v) for v in last[:, 1:].max(axis=1)
                ],
                "largest_distance_to_first_start": [float(v) for v in distance],
                "full_run": full_run_view(full.get(pid)),
            }
        )
    against_full = {}
    for name, ids in rows.items():
        views = [full_run_view(full.get(pid)) for pid in ids if pid in full]
        against_full[name] = {
            "prompts_in_full_run": len(views),
            "step_above_1e-5_at_last": sum(
                1 for v in views if v["largest_last_step"] > 1e-5
            ),
            "step_above_1e-3_at_last": sum(
                1 for v in views if v["largest_last_step"] > 1e-3
            ),
            "labelled_unsettled": sum(1 for v in views if v["unsettled_positions"] > 0),
        }
    slow_steps = [
        float(np.asarray(records[pid]["last_step"])[:, 1:].max())
        for pid in rows["slow"]
    ]
    return {
        "prompts": n,
        "positions": int(sum(r["n_tokens"] - 1 for r in records.values())),
        "positions_by_kind": {
            k: int(sum(len(v[k]) for v in kinds.values()))
            for k in ("all_settled", "none_settled", "mixed", "slow")
        },
        "moving": MOVING,
        "counts": counts,
        "rows": rows,
        "prompts_meeting_two_conditions": overlaps,
        "others_with_two_end_states": {
            "prompts": len(others),
            "of": n_others,
            "interval": wilson(len(others), n_others),
        },
        "by_category": {
            name: {
                c: sum(1 for pid in ids if records[pid]["category"] == c)
                for c in sorted({r["category"] for r in records.values()})
            }
            for name, ids in rows.items()
        },
        "one_end_state": {
            "largest_distance_to_first_start": max(far, default=float("nan")),
            "same_top1_everywhere": sum(
                1
                for r in one
                if all(len(set(col)) == 1 for col in np.asarray(r["top1"]).T.tolist())
            ),
        },
        "two_end_states": splits,
        "positions_with_two_end_states": int(
            sum(s["positions_with_two"] for s in splits)
        ),
        "differences": difference_cosines(seeds_dir / "states", splits),
        "mixed": mixed,
        "slow": {
            "smallest_largest_step": min(slow_steps, default=float("nan")),
            "largest_largest_step": max(slow_steps, default=float("nan")),
        },
        "against_full_run": against_full if full else None,
    }


def percent(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "–"


def token(entry: dict, side: str) -> str:
    return (
        f"`{entry[side + '_token']!r}`"
        if side + "_token" in entry
        else str(entry[side])
    )


def tables(s: dict) -> str:
    text = "# Several initial states per prompt: the numbers for D63\n\n"
    text += "Generated by `loopmem.runs.huginn_seeds_scores`. `[measured]`\n\n"
    text += (
        f"{s['prompts']} prompts, {s['positions']} positions (the first of each prompt left out). A start has "
        f"settled at a position when its last relative step is at most 1e-5, and keeps moving when it is above "
        f"{s['moving']:g}.\n\n"
    )
    text += "## How the starts end\n\n| | Prompts | Share | 95% interval |\n|---|---|---|---|\n"
    for name, label in ROWS:
        c = s["counts"][name]
        lo, hi = c["interval"]
        text += f"| {label} | {c['prompts']} of {c['of']} | {percent(c['prompts'], c['of'])} | {100 * lo:.1f} to {100 * hi:.1f}% |\n"
    o = s["others_with_two_end_states"]
    text += (
        f"\nPrompts meeting more than one of the conditions of rows 2 to 4: {len(s['prompts_meeting_two_conditions'])}.\n"
        f"Among the prompts started from four initial states, with two or more settled end states: {o['prompts']} of "
        f"{o['of']} ({percent(o['prompts'], o['of'])}; {100 * o['interval'][0]:.2f} to {100 * o['interval'][1]:.2f}%).\n"
        f"Positions by kind: "
        + ", ".join(f"{k} {v}" for k, v in s["positions_by_kind"].items())
        + f". Positions with two or more settled end states: {s['positions_with_two_end_states']}.\n"
        f"Where every start settles to one end state: largest distance from any start to the first, over all "
        f"positions and prompts, {s['one_end_state']['largest_distance_to_first_start']:.2e}; the same top-1 token "
        f"from every start at every position in {s['one_end_state']['same_top1_everywhere']} of "
        f"{s['counts']['one']['prompts']} prompts.\n\n"
    )
    categories = list(next(iter(s["by_category"].values())))
    text += (
        "| | " + " | ".join(categories) + " |\n|---|" + "---|" * len(categories) + "\n"
    )
    for name, label in ROWS:
        text += (
            f"| {label} | "
            + " | ".join(str(s["by_category"][name][c]) for c in categories)
            + " |\n"
        )

    text += "\n## Prompts with two settled end states\n\n"
    text += "| Prompt | Starts | First position that differs | Starts at a, b | The first start ends at | Starts 0 and 1 end apart | Distance there | At the last position | Alike before | Positions with two | Largest last step | Leading modulus at a | At b | Outcome on the line changes between | Times |\n"
    text += "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    for r in s["two_end_states"]:
        e = r["eigenvalues"]
        shown = {
            k: f"{e[k]['leading_modulus']:.3f}"
            + (" (complex pair)" if e[k]["leading_is_complex"] else " (real)")
            + ("" if e[k]["converged"] else ", not converged")
            for k in ("a", "b")
        }
        line = r["line"]
        text += (
            f"| `{r['id']}` ({r['n_tokens']} tokens) | {r['starts']} | {r['position']} (`{r['token_at_split']!r}`) | "
            f"{r['group_sizes'][0]}, {r['group_sizes'][1]} | {r['first_start_ends_at']} | "
            f"{'yes' if r['starts_0_and_1_end_apart'] else 'no'} | {r['distance_at_split']:.4f} | "
            f"{r['distance_at_last']:.3f} | {'yes' if r['alike_before'] else 'no'} | {r['positions_with_two']} | "
            f"{r['largest_last_step']:.2e} | {shown['a']} | {shown['b']} | "
            f"{line['between'][0]:g} and {line['between'][1]:g} | {line['changes']} |\n"
        )
    text += "\nMixed starts (the first named supplies the initial state; the second replaces it at the split position only, or from it on):\n\n"
    text += "| Prompt | a, with b's at the position | a, with b's from it on | b, with a's at the position | b, with a's from it on |\n|---|---|---|---|---|\n"
    for r in s["two_end_states"]:
        m = r["mixed_starts"]
        text += (
            f"| `{r['id']}` | {m['a_with_b_at_position']} | {m['a_with_b_from_position']} | "
            f"{m['b_with_a_at_position']} | {m['b_with_a_from_position']} |\n"
        )
    text += "\nWhere the two end states predict a different top-1 token:\n\n"
    text += "| Prompt | Position | After | End state a predicts | End state b predicts | The text continues |\n|---|---|---|---|---|---|\n"
    for r in s["two_end_states"]:
        if not r["top1_differs"]:
            text += f"| `{r['id']}` | none | | | | |\n"
        for d in r["top1_differs"]:
            after = f"`{d['after']!r}`" if "after" in d else ""
            then = (
                f"`{d['text_continues']!r}`"
                if d.get("text_continues") is not None
                else "(end)"
            )
            text += f"| `{r['id']}` | {d['position']} | {after} | {token(d, 'a')} | {token(d, 'b')} | {then if 'after' in d else ''} |\n"

    d = s["differences"]
    if d["prompts"]:
        text += (
            f"\n## Do the differences point the same way?\n\nCosine between the differences a − b at each prompt's "
            f"first differing position. Random directions in {d['width']} dimensions give about "
            f"{1 / np.sqrt(d['width']):.3f}.\n\n"
        )
        text += (
            "| | "
            + " | ".join(f"`{x}`" for x in d["prompts"])
            + " |\n|---|"
            + "---|" * len(d["prompts"])
            + "\n"
        )
        for x, row in zip(d["prompts"], d["cosine"]):
            text += f"| `{x}` | " + " | ".join(f"{v:.3f}" for v in row) + " |\n"
        text += (
            "\nShare of each squared difference held by its 100 largest coordinates: "
            + ", ".join(f"`{k}` {v:.3f}" for k, v in d["share_in_largest_100"].items())
            + ".\n"
        )

    text += "\n## Prompts where some starts settle and others keep moving\n\n"
    text += "| Prompt | Positions | Starts settled at every position | Largest last step, by start | Largest distance to the first start, by start | The first start in the full run: largest step at recurrence 256, 384, 512 | Positions the full run leaves unsettled |\n|---|---|---|---|---|---|---|\n"
    for m in s["mixed"]:
        f = m["full_run"]
        late = (
            ", ".join(f"{v:.2e}" for v in f["largest_step"].values())
            if f
            else "not in the full run"
        )
        text += (
            f"| `{m['id']}` ({m['n_tokens']} tokens) | {m['positions']} | {m['starts_settled_everywhere']} | "
            + ", ".join(f"{v:.2e}" for v in m["largest_last_step_by_start"])
            + " | "
            + ", ".join(f"{v:.3f}" for v in m["largest_distance_to_first_start"])
            + f" | {late} | {f['unsettled_positions'] if f else ''} |\n"
        )

    if s["against_full_run"]:
        text += "\n## The same prompts in the full run (the first start, followed to its last recurrence)\n\n"
        text += "| | Prompts | Step above 1e-5 at the last recurrence | Above 1e-3 | A position our classifier leaves unsettled |\n|---|---|---|---|---|\n"
        for name, label in ROWS:
            a = s["against_full_run"][name]
            text += f"| {label} | {a['prompts_in_full_run']} | {a['step_above_1e-5_at_last']} | {a['step_above_1e-3_at_last']} | {a['labelled_unsettled']} |\n"
    text += (
        f"\nIn the prompts of the last row of the first table, the largest last step is between "
        f"{s['slow']['smallest_largest_step']:.2e} and {s['slow']['largest_largest_step']:.2e}.\n"
    )
    return text


def main(seeds: str, full: str | None = None, prompt_file: str | None = None) -> None:
    directory = Path(seeds)
    decode, input_ids = None, None
    if prompt_file:
        try:
            from transformers import AutoTokenizer

            from loopmem.hooks import huginn

            tokenizer = AutoTokenizer.from_pretrained(
                str(huginn.snapshot_dir()), local_files_only=True
            )
        except (
            Exception
        ) as error:  # no tokenizer on this machine: token ids are given instead
            print(f"tokens not decoded ({type(error).__name__})")
        else:
            decode = lambda i: tokenizer.decode([int(i)])  # noqa: E731
            rows = (
                json.loads(line)
                for line in Path(prompt_file).read_text(encoding="utf-8").splitlines()
            )
            wanted = {p.stem for p in (directory / "states").glob("*.npz")}
            input_ids = {
                row["id"]: tokenizer.encode(row["text"], add_special_tokens=True)
                for row in rows
                if row["id"] in wanted
            }
    result = scores(directory, Path(full) if full else None, decode, input_ids)
    (directory / "d63_scores.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8", newline="\n"
    )
    text = tables(result)
    (directory / "d63_scores.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:4])
