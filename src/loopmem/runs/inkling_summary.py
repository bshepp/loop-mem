"""Tables for a Phase 3 run on Inkling: ``tables.md`` in the run's folder.

    uv run python -m loopmem.runs.inkling_summary results/phase3/<run>

Reads the manifest, the per-prompt records (``prompts/*.json``) and the per-position arrays (``raw/*.npz``) written by
``loopmem.runs.inkling_phase3``. Needs no model. Statistics are pooled over token positions with the first position
of every prompt left out, unless a table says otherwise.

The checkpoint was trained at one pass count. Every table that shows the model at another pass count says
EXTRAPOLATION in its title.
"""

import json
import sys
from pathlib import Path

import numpy as np

from loopmem.runs.toy_summary import fmt, table

READERS = ("query", "key", "value", "mlp")


def load(out_dir: Path) -> tuple[dict, list[dict], dict]:
    """Manifest, records sorted by prompt id, and the arrays of each prompt (read from disk key by key)."""
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out_dir / "prompts").glob("*.json"))]
    arrays = {r["id"]: np.load(out_dir / "raw" / f"{r['id']}.npz") for r in records}
    return manifest, records, arrays


def pooled(arrays: dict, key: str, axis: int = -1, only: set | None = None):
    """The arrays stored under ``key`` joined along the position axis, first position of every prompt left out.
    Prompts without the key are skipped; None if no prompt has it. ``only`` restricts to some prompt ids."""
    parts = [np.delete(np.asarray(a[key]), 0, axis=axis) for i, a in arrays.items() if key in a and (only is None or i in only)]
    return np.concatenate(parts, axis=axis) if parts else None


def spread(x, digits: int = 3) -> str:
    """Median with the 10th and 90th percentiles."""
    if x is None or np.size(x) == 0:
        return "–"
    low, mid, high = np.quantile(np.asarray(x, dtype=float), [0.1, 0.5, 0.9])
    return f"{fmt(float(mid), digits)} ({fmt(float(low), digits)}–{fmt(float(high), digits)})"


def passes_label(k: int) -> str:
    return "1 pass" if k == 1 else f"{k} passes"


def mean(x, digits: int = 3) -> str:
    return "–" if x is None or np.size(x) == 0 else fmt(float(np.mean(x)), digits)


def routing_statistics(experts: dict, top1: dict) -> list[dict]:
    """How much routing differs between passes, next to two chance baselines.

    ``experts[id]`` is ``[passes, layers, positions, top_k]`` and ``top1[id]`` ``[passes, layers, positions]``. For
    every pair of passes j < k: the share of pass k's experts that pass j also chose at the same layer and position,
    and how often the first choice differs. Baselines compare pass k with pass j at another position of the same
    prompt (half the prompt away) and with pass j of the next prompt at the same position: what two routings have in
    common when they do not belong to the same token. The first position of every prompt is left out.
    """
    ids = sorted(experts)
    n_passes = experts[ids[0]].shape[0]

    def overlap(a, b):  # per layer: sums over positions and the number of entries
        return (a[..., :, None] == b[..., None, :]).any(-1).mean(-1).sum(-1), a.shape[1]

    def switches(a, b):
        return (a != b).sum(-1), a.shape[1]

    rows = []
    for k in range(1, n_passes):
        for j in range(k - 1, -1, -1):
            sums = {name: 0.0 for name in ("overlap", "overlap_position", "overlap_prompt", "switch", "switch_position", "switch_prompt")}
            counts = dict.fromkeys(sums, 0)

            def add(name, result):
                sums[name] = sums[name] + result[0]
                counts[name] += result[1]

            for index, i in enumerate(ids):
                e, t = experts[i][:, :, 1:], top1[i][:, :, 1:]
                add("overlap", overlap(e[k], e[j]))
                add("switch", switches(t[k], t[j]))
                shift = max(1, e.shape[2] // 2)
                if e.shape[2] > 1:
                    add("overlap_position", overlap(e[k], np.roll(e[j], shift, axis=1)))
                    add("switch_position", switches(t[k], np.roll(t[j], shift, axis=1)))
                other = ids[(index + 1) % len(ids)]
                if other != i:
                    m = min(e.shape[2], experts[other].shape[2] - 1)
                    add("overlap_prompt", overlap(e[k][:, :m], experts[other][j][:, 1 : m + 1]))
                    add("switch_prompt", switches(t[k][:, :m], top1[other][j][:, 1 : m + 1]))

            def rate(name):
                return float(np.sum(sums[name]) / (counts[name] * np.size(sums[name]))) if counts[name] else None

            rows.append(
                {
                    "passes": f"{j + 1} -> {k + 1}",
                    "positions": counts["overlap"],
                    "top_k_overlap": rate("overlap"),
                    "top_k_overlap_other_position": rate("overlap_position"),
                    "top_k_overlap_other_prompt": rate("overlap_prompt"),
                    "top1_switch_rate": rate("switch"),
                    "top1_switch_rate_other_position": rate("switch_position"),
                    "top1_switch_rate_other_prompt": rate("switch_prompt"),
                    "top_k_overlap_by_layer": (np.asarray(sums["overlap"]) / counts["overlap"]).tolist(),
                }
            )
    order = {f"{j + 1} -> {k + 1}": (k - j, k) for k in range(n_passes) for j in range(k)}
    return sorted(rows, key=lambda r: order[r["passes"]])


# --- tables -------------------------------------------------------------------------------------------------------


def run_table(manifest: dict, records: list[dict]) -> str:
    planned: dict[str, int] = {}
    for p in manifest["prompts"]:
        planned[p["category"]] = planned.get(p["category"], 0) + 1
    rows = []
    for category, n in planned.items():
        rs = [r for r in records if r["category"] == category]
        differences = [r["library_forward_max_abs_logit_difference"] for r in rs if "library_forward_max_abs_logit_difference" in r]
        rows.append(
            [
                category,
                f"{len(rs)}/{n}",
                sum(r["n_tokens"] - 1 for r in rs),
                sum("necessity" in r for r in rs),
                sum("routing" in r for r in rs),
                fmt(max(differences), 2) if differences else "–",
                fmt(sum(sum(r["seconds"].values()) for r in rs) / 60, 1),
            ]
        )
    header = ["category", "prompts done", "positions (first left out)", "with necessity test", "with routing tests", "largest logit difference from the library's forward", "minutes"]
    return table(header, rows)


def reader_tables(arrays: dict) -> str:
    beta = pooled(arrays, "channel/beta3")  # [reading passes, layers, readers, positions]
    if beta is None:
        return "_not recorded_\n"
    header = ["reader"] + [c for k in range(beta.shape[0]) for c in (f"read by pass {k + 2}: mean weight on block 3", "share of entries above 0.5")]
    rows = [[name] + [c for k in range(beta.shape[0]) for c in (mean(beta[k, :, r]), mean(beta[k, :, r] > 0.5))] for r, name in enumerate(READERS)]
    out = table(header, rows)
    out += f"\nBy core layer, read by pass {beta.shape[0] + 1} (mean weight on block 3):\n\n"
    out += table(["core layer"] + list(READERS), [[layer] + [mean(beta[-1, layer, r]) for r in range(len(READERS))] for layer in range(beta.shape[1])])
    return out


def coordinate_table(manifest: dict, arrays: dict) -> str:
    b1 = pooled(arrays, "coordinate/b1", axis=0)  # [positions, coordinates]
    if b1 is None or b1.shape[-1] == 0:
        return "_none tracked_\n"
    names = manifest.get("capture", {}).get("coordinates") or [f"#{i}" for i in range(b1.shape[-1])]
    blocks = {"b2": pooled(arrays, "coordinate/b2", axis=1), "b3": pooled(arrays, "coordinate/b3", axis=1)}  # [passes, positions, coordinates]
    rows = []
    for c, name in enumerate(names):
        rows.append([name, "block 1 (prelude output)", mean(b1[:, c]), spread(b1[:, c]), mean(b1[:, c] > 0)])
        for block, values in blocks.items():
            for k in range(values.shape[0]):
                x = values[k, :, c]
                rows.append([name, f"block {block[1]} after pass {k + 1}", mean(x), spread(x), mean(x > 0)])
    return table(["coordinate", "where", "mean of the normalised value", "median (10th–90th percentile)", "share of positions where it is positive"], rows)


def steps_table(arrays: dict) -> str:
    rows = []
    for part, label in (("state", "state (both blocks)"), ("b2", "block 2"), ("b3", "block 3")):
        relative, angular = pooled(arrays, f"metric/{part}_relative_step"), pooled(arrays, f"metric/{part}_angular_step")
        cosine = pooled(arrays, f"metric/{part}_update_cosine")
        for k in range(relative.shape[0]):
            rows.append([label, f"{k + 1} -> {k + 2}", spread(relative[k]), spread(angular[k]), spread(cosine[k - 1]) if cosine is not None and k >= 1 else "–"])
    return table(["part", "passes", "relative step: median (10th–90th)", "angular step 1 − cos: median (10th–90th)", "cosine with the previous update"], rows)


def output_tables(records: list[dict], arrays: dict, shipped: int) -> str:
    from_previous, to_last = pooled(arrays, "decode/kl_from_previous_pass_count"), pooled(arrays, "decode/kl_to_last_pass_count")
    top1, entropy = pooled(arrays, "decode/top1"), pooled(arrays, "decode/entropy")
    nll = pooled(arrays, "decode/next_token_nll")  # position 0 predicts the second token; dropped like the rest
    n = top1.shape[0]
    rows = []
    for k in range(n):
        rows.append(
            [
                f"{k + 1}" + ("" if k + 1 == shipped else " (extrapolation)"),
                mean(from_previous[k - 1]) if k else "–",
                spread(from_previous[k - 1]) if k else "–",
                mean(to_last[k]) if k < n - 1 else "0",
                mean(top1[k] == top1[-1]),
                mean(nll[k]),
                mean(entropy[k]),
            ]
        )
    header = ["pass count", "KL from one pass fewer: mean", "median (10th–90th)", f"KL from {n} passes: mean", f"top-1 same as at {n} passes", "next-token loss (nats)", "entropy (nats)"]
    out = table(header, rows)
    categories = list(dict.fromkeys(r["category"] for r in records))
    out += "\nNext-token loss by category (nats, mean over positions):\n\n"
    rows = []
    for category in categories:
        only = {r["id"] for r in records if r["category"] == category}
        x = pooled(arrays, "decode/next_token_nll", only=only)
        rows.append([category, x.shape[1]] + [mean(x[k]) for k in range(n)])
    out += table(["category", "positions"] + [passes_label(k + 1) for k in range(n)], rows)
    return out


def answers_table(records: list[dict]) -> str:
    rows = []
    for category in dict.fromkeys(r["category"] for r in records):
        rs = [r for r in records if r["category"] == category and "answer_is_top1_by_pass_count" in r]
        if not rs:
            continue
        correct = np.array([r["answer_is_top1_by_pass_count"] for r in rs], dtype=float)
        probability = np.array([r["answer_probability_by_pass_count"] for r in rs], dtype=float)
        rows.append([category, len(rs), "top-1 accuracy"] + [fmt(float(v), 2) for v in correct.mean(0)])
        rows.append([category, len(rs), "mean probability"] + [fmt(float(v), 3) for v in probability.mean(0)])
    if not rows:
        return "_no prompt with a recorded answer_\n"
    return table(["category", "prompts", "first answer token"] + [passes_label(k + 1) for k in range(len(rows[0]) - 3)], rows)


def necessity_tables(records: list[dict], arrays: dict) -> str:
    tested = [r for r in records if "necessity" in r]
    if not tested:
        return "_not run_\n"
    n = tested[0]["passes"]
    variants = list(dict.fromkeys(v for r in tested for v in r["necessity"]))
    rows = []
    for variant in variants:
        for k in range(2, n + 1):
            kl = pooled(arrays, f"necessity/{variant}/read_by_pass{k}/kl")
            same = pooled(arrays, f"necessity/{variant}/read_by_pass{k}/top1_same")
            if kl is not None:
                rows.append([variant, k, kl.shape[0], mean(kl, 4), spread(kl, 4), mean(same)])
    out = table(["what replaces the message", "read by pass", "positions", "KL from the clean output: mean", "median (10th–90th)", "top-1 unchanged"], rows)
    out += "\nMean KL by category, all four readers given the mean message:\n\n"
    rows = []
    for category in dict.fromkeys(r["category"] for r in tested):
        only = {r["id"] for r in tested if r["category"] == category}
        cells = [mean(pooled(arrays, f"necessity/mean_all/read_by_pass{k}/kl", only=only), 4) for k in range(2, n + 1)]
        rows.append([category, len(only)] + cells)
    out += table(["category", "prompts"] + [f"read by pass {k}" for k in range(2, n + 1)], rows)
    return out


def depth_table(records: list[dict], arrays: dict) -> str:
    tested = [r for r in records if "depth_reference" in r]
    if not tested:
        return "_not run_\n"
    rows = []
    for k in range(1, tested[0]["passes"] + 1):
        depth = pooled(arrays, f"depth/mean/read_by_pass{k}/kl")
        if depth is None:
            continue
        message = pooled(arrays, f"necessity/mean_all/read_by_pass{k}/kl", only={r["id"] for r in tested})
        share = "–" if message is None else fmt(float(np.mean(message) / np.mean(depth)), 4)
        rows.append([k, depth.shape[0], mean(depth, 4), spread(depth, 4), mean(pooled(arrays, f"depth/mean/read_by_pass{k}/top1_same")), mean(message, 4), share])
    header = ["pass that reads the replacement", "positions", "prelude output replaced by its mean: KL from the clean output, mean", "median (10th–90th)",
              "top-1 unchanged", "messages replaced by their mean: KL, mean", "message effect over prelude effect"]  # fmt: skip
    return table(header, rows)


def share_table(arrays: dict) -> str:
    share = pooled(arrays, "channel/message_share")  # [reading passes, layers, readers, positions]
    if share is None:
        return "_not recorded_\n"
    gain, keep = pooled(arrays, "channel/gain"), pooled(arrays, "channel/keep")
    rows = []
    for r, name in enumerate(READERS):
        for k in range(share.shape[0]):
            rows.append([name, k + 2, mean(share[k, :, r]), spread(share[k, :, r]), mean(gain[k, :, r]), mean(keep[k, :, r])])
    return table(["reader", "pass", "message share of the gate output: mean", "median (10th–90th)", "mean gain on the message", "mean keep on the layer input"], rows)


def routing_tables(records: list[dict], arrays: dict) -> tuple[str, str, str]:
    experts = {i: np.asarray(a["experts"]) for i, a in arrays.items()}
    if all("experts_top1" in a for a in arrays.values()):
        top1 = {i: np.asarray(a["experts_top1"]) for i, a in arrays.items()}
    else:  # runs recorded before the first choice was kept
        top1 = {i: e[..., 0] for i, e in experts.items()}
    statistics = routing_statistics(experts, top1)
    header = ["passes", "positions", "share of experts in common", "other position, same prompt", "other prompt, same position",
              "first choice differs", "other position, same prompt", "other prompt, same position"]  # fmt: skip
    keys = ("top_k_overlap", "top_k_overlap_other_position", "top_k_overlap_other_prompt", "top1_switch_rate", "top1_switch_rate_other_position", "top1_switch_rate_other_prompt")
    between = table(header, [[r["passes"], r["positions"]] + [fmt(r[key], 3) for key in keys] for r in statistics])
    between += "\nShare of experts in common, by core layer:\n\n"
    layers = len(statistics[0]["top_k_overlap_by_layer"])
    between += table(["passes"] + [str(layer) for layer in range(layers)], [[r["passes"]] + [fmt(v, 2) for v in r["top_k_overlap_by_layer"]] for r in statistics])

    tested = [r for r in records if "routing" in r]
    if not tested:
        return between, "_not run_\n", "_not run_\n"
    rows = []
    for variant in tested[0]["routing"]["forced"]:
        kl, same = pooled(arrays, f"routing/forced/{variant}/kl"), pooled(arrays, f"routing/forced/{variant}/top1_same")
        rows.append([variant.replace("_", " "), kl.shape[0], mean(kl, 4), spread(kl, 4), mean(same)])
    forced = table(["every pass after the first uses", "positions", "KL from the clean output: mean", "median (10th–90th)", "top-1 unchanged"], rows)
    rows = []
    n = tested[0]["passes"]
    for variant in tested[0]["routing"]["message"]:
        for k in range(2, n + 1):
            with_first = pooled(arrays, f"routing/message/{variant}/read_by_pass{k}/shared_with_pass1")
            with_clean = pooled(arrays, f"routing/message/{variant}/read_by_pass{k}/shared_with_clean")
            if with_first is not None:
                rows.append([variant.replace("_", " "), k, mean(with_clean), mean(with_first)])
    message = table(["message read", "by pass", "share of experts the unedited pass also chose", "share that pass 1 chose"], rows)
    return between, forced, message


def positions_table(records: list[dict]) -> str:
    tested = [r for r in records if r.get("positions")]
    if not tested:
        return "_not run_\n"
    rows = []
    for name in dict.fromkeys(name for r in tested for name in r["positions"]):
        for reading in dict.fromkeys(key for r in tested for key in r["positions"].get(name, {})):
            entries = [r["positions"][name][reading] for r in tested if reading in r["positions"].get(name, {})]
            entries = [e for e in entries if e["candidate"]["kl_mean"] is not None]
            if not entries:
                continue
            with_controls = [e for e in entries if e["controls"] and all(c["kl_mean"] is not None for c in e["controls"])]
            control_means = [float(np.mean([c["kl_mean"] for c in e["controls"]])) for e in with_controls]
            above = sum(e["candidate"]["kl_mean"] > max(c["kl_mean"] for c in e["controls"]) for e in with_controls)
            rows.append(
                [
                    name, reading.removeprefix("read_by_pass"), len(entries), fmt(float(np.mean([len(e["candidate"]["positions"]) for e in entries])), 1),
                    fmt(float(np.mean([e["candidate"]["kl_mean"] for e in entries])), 4),
                    fmt(float(np.mean(control_means)), 4) if control_means else "–",
                    f"{above}/{len(with_controls)}" if with_controls else "–",
                    fmt(float(np.mean([e["candidate"]["top1_same"] for e in entries])), 3),
                ]
            )  # fmt: skip
    header = ["positions given the mean message", "read by pass", "prompts", "positions per prompt", "KL at later positions: mean over prompts",
              "same for random sets of as many other positions", "prompts where it exceeds every random set", "top-1 unchanged"]  # fmt: skip
    return table(header, rows)


def main(out_dir: str) -> None:
    folder = Path(out_dir)
    manifest, records, arrays = load(folder)
    shipped = manifest["model"]["shipped_passes"]
    n = records[0]["passes"]
    other = [k for k in range(1, n + 1) if k != shipped]
    label = f" — pass counts {', '.join(map(str, other))}: EXTRAPOLATION (the checkpoint was trained at {shipped})" if other else ""
    between, forced, message = routing_tables(records, arrays)
    sections = [
        ("Run", run_table(manifest, records)),
        ("Weight of the cross-pass readers on block 3", reader_tables(arrays)),
        ("Tracked coordinates (RMS-normalised block sums)", coordinate_table(manifest, arrays)),
        ("Steps between passes", steps_table(arrays)),
        (f"Output by pass count{label}", output_tables(records, arrays, shipped)),
        (f"First answer token{label}", answers_table(records)),
        (
            "Message necessity",
            "Pass k reads, instead of its own messages, the mean message of each reader (all four, or one alone), or the "
            "messages another prompt produces at the same positions. `no_message` makes the pass a repeat of pass 1, so its "
            f"row is the model at a smaller pass count: EXTRAPOLATION (trained at {shipped}).\n\n" + necessity_tables(records, arrays),
        ),
        (
            "Depth-wise channel as the reference",
            "The same replacement made to what a pass reads from the prelude: the pass starts from the mean prelude output at every "
            "position after the first, and the other passes and the output layers read the real one. A pass reads the prompt through "
            "this channel alone, so this is how much output there is to lose at one pass; the last column is the part of it lost when "
            "the messages are replaced instead.\n\n" + depth_table(records, arrays),
        ),
        ("Share of each layer input that comes from the message", share_table(arrays)),
        (
            "Low-information positions",
            "The messages at these positions alone are replaced by the mean message; the output is scored at the later positions "
            "that were not touched. The state at the first position depends on the first token alone (the model is causal and its "
            "tokenizer adds no start token): an effect there is not storage of anything about the rest of the prompt.\n\n"
            + positions_table(records),
        ),
        ("Routing between passes", between),
        ("Forced routing", forced),
        ("Routing under a replaced message", "With no message at all a pass repeats pass 1 and routes exactly as pass 1 did.\n\n" + message),
    ]
    text = "# Phase 3 tables\n\n"
    text += f"Generated by `loopmem.runs.inkling_summary` from the manifest, the per-prompt records and the per-position arrays in this folder. Run `{manifest['run_id']}`, commit `{manifest['git_commit']}`. "
    text += f"{len(records)} of {len(manifest['prompts'])} prompts done. Positions are pooled with the first position of every prompt left out.\n\n"
    text += "\n".join(f"## {title}\n\n{body}" for title, body in sections)
    (folder / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {folder / 'tables.md'} ({len(text):,} characters)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
