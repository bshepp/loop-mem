"""One pass more than trained, on the message-passing toys (NOTES/decisions.md D81, item B).

    uv run python -m loopmem.runs.toy_extra_pass results/phase1 [output folder]

On Inkling 2 Mini, trained at three passes, a fourth pass did not repeat the last one: it wrote the marker of the
earlier passes back, read differently, and the loss rose (results/phase3/SUMMARY.md; extrapolation there). The toys
allow the question with a comparison the real model does not give: the same task and architecture trained at a
fixed pass count n, and trained with the count sampled. For each message-passing toy of the pointer, parity and
addition tasks, run to n + 2 passes on fresh prompts (n is the fixed-count toy's count, also for its sampled-count
twin, for which n + 1 and n + 2 are inside the trained range):

- accuracy and loss when the output layers read the state of each pass;
- the relative step from each state to the next;
- a probe for the pass index fitted on the states of passes 1 to n: where it puts the states of passes n + 1 and
  n + 2;
- the signature of the last pass: the direction from the mean state of pass n - 1 to the mean state of pass n, and
  where the mean state of every pass lies along it (0 at pass n - 1, 1 at pass n);
- which earlier state the state of pass n + 1 is most like, and the readers' weight on block 3 by pass.

Probe and signature are fitted on one half of the prompts and everything is reported on the other half, at the
scored positions. One json per model, then ``summary.json`` and ``tables.md``.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from loopmem.probes.linear import fit_probe
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.toy_battery import rounded, scored_positions
from loopmem.runs.toy_summary import fmt, table
from loopmem.toy.analysis import Loaded, generator, load
from loopmem.toy.loops import bind
from loopmem.toy.tasks import IGNORE

TASKS = ("ptr", "par", "add")
N_PROMPTS, SEED, EXTRA = 2048, 580000, 2


@torch.no_grad()
def model_report(loaded: Loaded, n_prompts: int = N_PROMPTS, seed: int = SEED, extra: int = EXTRA) -> dict:
    """Everything above for one message-passing toy. ``n`` is the fixed count of its task."""
    spec, task, model = loaded.spec, loaded.task, loaded.model
    n, last = spec.n_fixed, spec.n_fixed + extra
    positions = scored_positions(loaded)
    batch = task.sample(n_prompts, generator(seed))
    loop = bind(model, batch.fields, seed=seed)
    states, betas, state = [loop.start], [], loop.start
    for _ in range(1, last):
        state, info = model.step(state, loop.context, return_info=True)
        states.append(state)
        betas.append(info["beta"][..., 1][:, :, positions].mean(dim=(1, 2)))  # weight on block 3, one number per core layer
    states = torch.stack(states)  # passes 1..n+extra
    half = n_prompts // 2
    fit, test = slice(0, half), slice(half, n_prompts)
    at = lambda k, rows: states[k - 1, rows][:, positions]  # noqa: E731  [prompts, scored positions, dim]

    targets = task.targets(batch, n)[test][:, positions]
    scored = targets != IGNORE
    accuracy, loss, log_probs = [], [], []
    for k in range(1, last + 1):
        logits = loop.readout(states[k - 1])[test][:, positions].double()
        accuracy.append(float((logits.argmax(-1) == targets)[scored].float().mean()))
        loss.append(float(F.cross_entropy(logits[scored], targets[scored])))
        log_probs.append(torch.log_softmax(logits, dim=-1)[scored])
    kl = lambda a, b: float((log_probs[a - 1].exp() * (log_probs[a - 1] - log_probs[b - 1])).sum(-1).mean())  # noqa: E731

    step = [
        float((torch.linalg.vector_norm(at(k + 1, test) - at(k, test), dim=-1) / torch.linalg.vector_norm(at(k, test), dim=-1)).median())
        for k in range(1, last)
    ]

    # a probe for the pass index on passes 1..n, and where it puts the passes after
    x_fit = torch.cat([at(k, fit).flatten(0, 1) for k in range(1, n + 1)]).double()
    y_fit = torch.cat([torch.full((at(k, fit).flatten(0, 1).shape[0],), k - 1) for k in range(1, n + 1)])
    probe = fit_probe(x_fit, y_fit, n)
    placed = {}
    for k in range(1, last + 1):
        counts = torch.bincount(probe.predict(at(k, test).flatten(0, 1).double()), minlength=n).double()
        placed[k] = (counts / counts.sum()).tolist()  # share put at pass 1, 2, .., n

    # the signature of the last pass
    mean = lambda k, rows: at(k, rows).double().mean(dim=(0, 1))  # noqa: E731
    direction = mean(n, fit) - mean(n - 1, fit)
    gap = float(torch.linalg.vector_norm(direction))
    unit = direction / gap
    low, high = float(mean(n - 1, test) @ unit), float(mean(n, test) @ unit)
    along = [(float(mean(k, test) @ unit) - low) / (high - low) for k in range(1, last + 1)]  # 0 at pass n - 1, 1 at pass n

    # which earlier state the state of pass n + 1 is most like, position by position
    after = at(n + 1, test).double()
    cosines = [float(F.cosine_similarity(after, at(k, test).double(), dim=-1).mean()) for k in range(1, n + 1)]
    distances = [float((torch.linalg.vector_norm(after - at(k, test).double(), dim=-1) / torch.linalg.vector_norm(at(k, test).double(), dim=-1)).median()) for k in range(1, n + 1)]

    return {
        "id": spec.id,
        "task": spec.task,
        "variant": spec.variant,
        "seed": spec.seed,
        "n": n,
        "trained_passes": [spec.n_fixed] if spec.variant == "fixed" else [spec.n_min, spec.n_max],
        "prompts_reported_on": n_prompts - half,
        "scored_positions": len(positions),
        "accuracy_by_passes": accuracy,
        "loss_by_passes": loss,
        "kl_n_to_n_plus_1": kl(n, n + 1),
        "kl_n_minus_1_to_n": kl(n - 1, n),
        "relative_step": step,  # entry k - 1: from the state of pass k to that of pass k + 1
        "pass_probe": {
            "accuracy_on_trained_passes": float(np.mean([placed[k][k - 1] for k in range(1, n + 1)])),
            "placed": placed,
            "share_of_pass_n_plus_1_put_before_n": float(sum(placed[n + 1][: n - 1])),
            "share_of_pass_n_plus_1_put_at_n": float(placed[n + 1][n - 1]),
        },
        "signature": {
            "size_over_state": gap / float(torch.linalg.vector_norm(mean(n, fit))),
            "along": along,
            "reversion": 1 - along[n],  # 0: pass n + 1 stays where pass n is; 1: it is back where pass n - 1 was
        },
        "state_of_pass_n_plus_1": {"cosine_with_pass": cosines, "distance_to_pass": distances, "nearest_pass": int(np.argmin(distances)) + 1},
        "weight_on_block3_by_reading_pass": {str(k + 2): b.tolist() for k, b in enumerate(betas)},
    }


def summarise(reports: dict) -> dict:
    """The counts the predictions of D81 (B1 to B5) are scored on."""
    fixed = [r for r in reports.values() if r["variant"] == "fixed"]
    sampled = [r for r in reports.values() if r["variant"] == "sampled"]
    drop = lambda r: r["accuracy_by_passes"][r["n"] - 1] - r["accuracy_by_passes"][r["n"]]  # noqa: E731
    step_up = lambda r: r["relative_step"][r["n"] - 1] > r["relative_step"][r["n"] - 2]  # noqa: E731
    found = {
        "fixed": len(fixed),
        "sampled": len(sampled),
        "B1": {
            "fixed_with_a_drop_of_5_points_or_more": sum(drop(r) >= 0.05 for r in fixed),
            "sampled_within_1_point": sum(abs(drop(r)) <= 0.01 for r in sampled),
            "drop_fixed": {r["id"]: drop(r) for r in fixed},
            "drop_sampled": {r["id"]: drop(r) for r in sampled},
        },
        "B2": {
            "fixed_with_most_of_pass_n_plus_1_put_before_n": sum(r["pass_probe"]["share_of_pass_n_plus_1_put_before_n"] > 0.5 for r in fixed),
            "share_put_before_n": {r["id"]: r["pass_probe"]["share_of_pass_n_plus_1_put_before_n"] for r in reports.values()},
        },
        "B3": {
            "fixed_nearer_pass_n_minus_1": sum(r["signature"]["reversion"] > 0.5 for r in fixed),
            "reversion": {r["id"]: r["signature"]["reversion"] for r in reports.values()},
        },
        "B4": {
            "median_reversion_fixed": float(np.median([r["signature"]["reversion"] for r in fixed])) if fixed else None,
            "median_reversion_sampled": float(np.median([r["signature"]["reversion"] for r in sampled])) if sampled else None,
        },
        "B5": {"fixed_with_a_larger_step_after_the_last_trained_pass": sum(step_up(r) for r in fixed), "sampled": sum(step_up(r) for r in sampled)},
    }
    return rounded(json.loads(json.dumps(found, default=lambda x: x.item())), 6)


def tables(reports: dict, summary: dict) -> str:
    rows, profile = [], []
    for r in reports.values():
        n, acc, loss, p = r["n"], r["accuracy_by_passes"], r["loss_by_passes"], r["pass_probe"]
        trained = str(r["trained_passes"][0]) if r["variant"] == "fixed" else f"{r['trained_passes'][0]} to {r['trained_passes'][1]}"
        rows.append(
            [
                r["id"], trained, n, " ".join(fmt(a, 3) for a in acc[n - 2 : n + 2]), " ".join(fmt(x, 3) for x in loss[n - 2 : n + 2]),
                f"{fmt(r['kl_n_minus_1_to_n'], 3)}, {fmt(r['kl_n_to_n_plus_1'], 3)}", " ".join(fmt(s, 2) for s in r["relative_step"][n - 2 : n + 1]),
                fmt(p["accuracy_on_trained_passes"], 3), f"{fmt(p['share_of_pass_n_plus_1_put_at_n'], 2)}, {fmt(p['share_of_pass_n_plus_1_put_before_n'], 2)}",
                fmt(r["signature"]["reversion"], 2), r["state_of_pass_n_plus_1"]["nearest_pass"],
            ]
        )  # fmt: skip
        profile.append([r["id"], n, fmt(r["signature"]["size_over_state"], 2), " ".join(fmt(a, 2) for a in r["signature"]["along"])])
    text = (
        "# One pass more than trained: the message-passing toys\n\nGenerated by `loopmem.runs.toy_extra_pass`. n is the pass count the fixed-count toy "
        "of the task was trained with. Everything is on prompts held out from the probe and the signature, at the scored positions. For a toy trained "
        "at a fixed count, passes n + 1 and n + 2 are outside what it was trained on.\n\n"
    )
    text += table(
        ["model", "trained at", "n", "accuracy with n-1, n, n+1, n+2 passes", "loss with n-1, n, n+1, n+2 passes", "KL of the output: n-1 to n, n to n+1",
         "relative step n-2 to n-1, n-1 to n, n to n+1", "pass probe: accuracy on passes 1 to n", "state of pass n+1: share put at pass n, before n",
         "reversion along the signature of the last pass", "earlier state nearest to that of pass n+1"],
        rows,
    )  # fmt: skip
    text += (
        "\n## The signature of the last pass\n\nThe direction from the mean state of pass n-1 to the mean state of pass n. Its size is given over the "
        "length of the mean state of pass n; the profile is where the mean state of each pass lies along it (0 at pass n-1, 1 at pass n), from pass 1 "
        "to pass n+2.\n\n"
    )
    text += table(["model", "n", "size", "profile, pass 1 to n+2"], profile)
    s = summary
    text += "\n## Against the predictions\n\n"
    text += table(
        ["", "Number"],
        [
            ["B1: fixed-count toys losing 5 points or more of accuracy at n+1", f"{s['B1']['fixed_with_a_drop_of_5_points_or_more']} of {s['fixed']}"],
            ["B1: sampled-count toys within 1 point at n+1", f"{s['B1']['sampled_within_1_point']} of {s['sampled']}"],
            ["B2: fixed-count toys whose state of pass n+1 the probe mostly puts before pass n", f"{s['B2']['fixed_with_most_of_pass_n_plus_1_put_before_n']} of {s['fixed']}"],
            ["B3: fixed-count toys whose state of pass n+1 lies nearer pass n-1 than pass n along the signature", f"{s['B3']['fixed_nearer_pass_n_minus_1']} of {s['fixed']}"],
            ["B4: median reversion, fixed against sampled", f"{fmt(s['B4']['median_reversion_fixed'], 2)} against {fmt(s['B4']['median_reversion_sampled'], 2)}"],
            ["B5: toys whose step from n to n+1 is larger than from n-1 to n: fixed, sampled", f"{s['B5']['fixed_with_a_larger_step_after_the_last_trained_pass']} of {s['fixed']}, {s['B5']['sampled']} of {s['sampled']}"],
        ],
    )  # fmt: skip
    return text


def main(base: str, output: str | None = None) -> None:
    base_dir = Path(base)
    out = Path(output) if output else base_dir / "extra_pass_v1"
    (out / "models").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    manifest = json.loads((base_dir / "train_manifest.json").read_text(encoding="utf-8"))["models"]
    commit = git_commit()
    reports = {}
    for model_id, entry in manifest.items():
        spec = entry["spec"]
        if spec["arch"] != "msg" or spec["task"] not in TASKS:
            continue
        target = out / "models" / f"{model_id}.json"
        if not target.exists():
            t0 = time.time()
            report = rounded(model_report(load(Path(entry["checkpoint"]))), 8)
            report.update(git_commit=commit, checkpoint_sha256=file_sha256(Path(entry["checkpoint"])), prompts=N_PROMPTS, seed=SEED, seconds=round(time.time() - t0, 1))
            target.write_text(json.dumps(report), encoding="utf-8", newline="\n")
            log(f"{model_id}: accuracy by passes {[round(a, 3) for a in report['accuracy_by_passes']]}, {report['seconds']:.0f}s")
        reports[model_id] = json.loads(target.read_text(encoding="utf-8"))
    summary = summarise(reports)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out / "tables.md").write_text(tables(reports, summary), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
