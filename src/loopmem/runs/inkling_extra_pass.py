"""Where the state of a pass beyond the trained count lies, from stored states (NOTES/decisions.md D83).

    uv run python -m loopmem.runs.inkling_extra_pass results/phase3/gpu_pass4_v1 results/phase3/gpu_v1
    uv run python -m loopmem.runs.inkling_extra_pass results/phase4/research_pass6_v1        # no second capture

No model is loaded. The first folder is a capture at more passes than the checkpoint was trained with (its states
are EXTRAPOLATION beyond the trained count); the second a capture at the trained count on more prompts. The
toy models that were trained at a fixed count on a task of distinct steps go back, one pass after the last
trained one, to where the pass before the last had been (``loopmem.runs.toy_extra_pass``). The same three
measurements here, in the reader's view of the state (each block sum normalised), first positions left out:

- a probe for the pass index, fitted on the trained passes of the second folder's prompts that the first folder
  does not have, and applied to every state of the first folder: its accuracy on the trained passes there, and
  where it puts the later ones;
- the signature of the last trained pass: the direction from the mean state of the pass before it to its own mean
  state (from the fit prompts), and where the mean state of every pass of the first folder lies along it (0 at the
  pass before the last trained one, 1 at the last trained one);
- which trained-pass state each later state is nearest, position by position.

Without a second folder (a checkpoint that has no other capture), the probe and the signature are fitted on
every other prompt of the first folder and everything is reported on the rest.

Writes ``extra_pass.json`` and ``extra_pass.md`` into the first folder.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from loopmem.interventions.counter_swap import reader_view
from loopmem.probes.linear import fit_probe
from loopmem.runs.toy_summary import fmt, table


def stored_views(folder: Path, hidden: int, skip: set | None = None, only: set | None = None) -> tuple[torch.Tensor, list[str]]:
    """Reader's views of the stored states of a capture, ``[passes, positions, 2 * hidden]``, first positions left
    out, and the prompt each position belongs to."""
    views, owners = [], []
    for path in sorted((folder / "raw").glob("*.npz")):
        if path.stem == "message_means" or (skip and path.stem in skip) or (only is not None and path.stem not in only):
            continue
        with np.load(path) as arrays:
            positions, states = arrays["sample/positions"], arrays["sample/states"]
        keep = positions != 0
        if keep.any():
            views.append(reader_view(torch.from_numpy(states[:, keep]).float(), hidden))
            owners += [path.stem] * int(keep.sum())
    return torch.cat(views, dim=1), owners


def analyse(extra: torch.Tensor, fit: torch.Tensor, trained: int, per_pass: int = 20000, seed: int = 0) -> dict:
    """``extra``: views at more than ``trained`` passes, ``[passes, positions, dim]``; ``fit``: views at the trained
    passes on other prompts."""
    passes = extra.shape[0]
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(fit.shape[1], generator=g)[:per_pass]
    x = torch.cat([fit[k, pick] for k in range(trained)])
    y = torch.cat([torch.full((len(pick),), k) for k in range(trained)])
    probe = fit_probe(x, y, trained)
    placed = {}
    for k in range(passes):
        counts = torch.bincount(probe.predict(extra[k]), minlength=trained).double()
        placed[k + 1] = (counts / counts.sum()).tolist()
    direction = (fit[trained - 1].double().mean(0) - fit[trained - 2].double().mean(0))
    size = float(direction.norm())
    unit = direction / size
    low, high = float(extra[trained - 2].double().mean(0) @ unit), float(extra[trained - 1].double().mean(0) @ unit)
    along = [(float(extra[k].double().mean(0) @ unit) - low) / (high - low) for k in range(passes)]
    later = {}
    for k in range(trained, passes):
        cosines = [float(F.cosine_similarity(extra[k], extra[j], dim=-1).mean()) for j in range(trained)]
        distances = torch.stack([torch.linalg.vector_norm(extra[k] - extra[j], dim=-1) / torch.linalg.vector_norm(extra[j], dim=-1) for j in range(trained)])
        nearest = torch.bincount(distances.argmin(0), minlength=trained).double()
        later[k + 1] = {
            "cosine_with_pass": cosines,
            "median_distance_to_pass": distances.median(dim=1).values.tolist(),
            "share_of_positions_nearest_pass": (nearest / nearest.sum()).tolist(),
            "placed_by_the_probe": placed[k + 1],
            "along_the_signature": along[k],
            "reversion": 1 - along[k],
        }
    return {
        "trained_passes": trained,
        "passes": passes,
        "positions": int(extra.shape[1]),
        "fit_positions_per_pass": int(len(pick)),
        "probe_accuracy_on_trained_passes": float(np.mean([placed[k + 1][k] for k in range(trained)])),
        "placed": placed,
        "signature": {"size_over_state": size / float(fit[trained - 1].double().mean(0).norm()), "along": along},
        "later_passes": later,
    }


def tables(result: dict) -> str:
    t = result["trained_passes"]
    text = (
        "# Where the states beyond the trained pass count lie\n\nGenerated by `loopmem.runs.inkling_extra_pass`. No model was run: stored states, in the "
        f"reader's view, first positions left out. The checkpoint's trained (or last trained) pass count is {t}. **EXTRAPOLATION:** "
        f"{result.get('extrapolation') or 'everything about a later pass is out of distribution'}. "
        f"{result['positions']} positions on {result['prompts']} prompts; the probe and the signature are fitted on {result['fit_prompts']} other prompts "
        f"({result['fit_positions_per_pass']} positions per pass). The probe's accuracy on passes 1 to {t} of the prompts reported on: "
        f"{fmt(result['probe_accuracy_on_trained_passes'], 3)}.\n\n"
    )
    text += table(
        ["state of pass", *(f"share the probe puts at pass {j + 1}" for j in range(t)), f"along the signature of pass {t} (0 at pass {t - 1}, 1 at pass {t})"],
        [[k, *(fmt(x, 3) for x in result["placed"][str(k)]), fmt(result["signature"]["along"][k - 1], 2)] for k in range(1, result["passes"] + 1)],
    )
    text += "\n"
    for k, later in result["later_passes"].items():
        text += f"\nState of pass {k} against the states of passes 1 to {t}, position by position:\n\n"
        text += table(
            ["", *(f"pass {j + 1}" for j in range(t))],
            [
                ["mean cosine", *(fmt(x, 3) for x in later["cosine_with_pass"])],
                ["median distance, relative to that state", *(fmt(x, 3) for x in later["median_distance_to_pass"])],
                ["share of positions nearest to it", *(fmt(x, 3) for x in later["share_of_positions_nearest_pass"])],
            ],
        )
    return text


def main(extra_dir: str, fit_dir: str | None = None) -> None:
    extra_path = Path(extra_dir)
    manifest = json.loads((extra_path / "manifest.json").read_text(encoding="utf-8"))
    trained = manifest["model"]["shipped_passes"]
    first = next(p for p in sorted((extra_path / "raw").glob("*.npz")) if p.stem != "message_means")
    with np.load(first) as arrays:
        hidden = arrays["sample/states"].shape[-1] // 2
    if fit_dir is None:  # fit on every other prompt of the same capture, report on the rest
        names = sorted(p.stem for p in (extra_path / "raw").glob("*.npz") if p.stem != "message_means")
        fit, fit_owners = stored_views(extra_path, hidden, only=set(names[0::2]))
        extra, owners = stored_views(extra_path, hidden, only=set(names[1::2]))
    else:
        extra, owners = stored_views(extra_path, hidden)
        fit, fit_owners = stored_views(Path(fit_dir), hidden, skip=set(owners))
    result = analyse(extra, fit[:trained], trained)
    result.update(prompts=len(set(owners)), fit_prompts=len(set(fit_owners)), extra_run=manifest["run_id"], extrapolation=manifest.get("extrapolation"))
    result = json.loads(json.dumps(result))  # keys as text, as they are read back
    (extra_path / "extra_pass.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    text = tables(result)
    (extra_path / "extra_pass.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
