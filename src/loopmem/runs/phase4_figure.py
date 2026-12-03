"""The Phase 4 figure: loss, step size and trajectory classes against the number of passes, both checkpoints.

    uv run python -m loopmem.runs.phase4_figure results/phase4

No model is loaded. Reads, for Inkling 2 Mini and for the research model, the scores and the stored arrays of the
sweep (``<name>_pass33_v1``: next-token loss by pass count, relative and angular step by pass) and the summary of
the twin run (``<name>_twin33_v1/summary.json``: the frozen classifier's class of every position, by the number of
passes it sees). Writes ``figures/passes.png``, ``figures/passes.svg`` and the numbers behind them,
``figures/passes.json``, into the folder given.

The brief asks for accuracy against the loop count. The answer measure of Phase 3 scores the first token of the
answer, which is often not the token that carries it (results/phase3/SUMMARY.md, "Content"), so the task measure
here is the next-token loss on the prompt itself, over every position.

Every pass count other than the trained ones is EXTRAPOLATION; the figure's title says so, and the pass counts
the research model saw in training are shaded.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = (("inkling", "Inkling 2 Mini", "#257de0"), ("research", "Research model", "#f47230"))  # checked for colour-vision deficiency on white
CLASSES = ("converged", "cyclic", "chaotic", "unclassified")
INK, MUTED, RULE, SHADE = "#18212b", "#5a6877", "#d7dde4", "#eef1f5"


def median_by_pass(folder: Path, name: str) -> list:
    """Median over positions (the first of every prompt left out) of a stored per-pass array, ``[steps, positions]``."""
    rows = []
    for path in sorted((folder / "raw").glob("*.npz")):
        if path.stem == "message_means":
            continue
        with np.load(path) as arrays:
            rows.append(arrays[name][:, 1:])
    return np.median(np.concatenate(rows, axis=1), axis=1).tolist()


def collect(folder: Path, form: str = "state") -> dict:
    out = {}
    for key, name, _ in SERIES:
        sweep = folder / f"{key}_pass33_v1"
        scores = json.loads((sweep / "d93_scores.json").read_text(encoding="utf-8"))
        entry = {
            "name": name,
            "prompts": scores["prompts"],
            "positions": scores["positions"],
            "next_token_loss_by_pass_count": [v["mean"] for v in scores["next_token_loss"]["all"].values()],
            "median_relative_step_by_pass": [None, *median_by_pass(sweep, "metric/state_relative_step")],
            "median_angular_step_by_pass": [None, *median_by_pass(sweep, "metric/state_angular_step")],
        }
        twin = folder / f"{key}_twin33_v1" / "summary.json"
        if twin.exists():
            summary = json.loads(twin.read_text(encoding="utf-8"))
            entry["class_share_by_passes_seen"] = {w: e["share"] for w, e in summary["forms"][form]["windows"].items()}
            entry["twin_positions"] = summary["positions"]
        out[key] = entry
    return out


def draw(data: dict, shipped: int, trained: tuple[int, int], title: str):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 9.5})
    fig = plt.figure(figsize=(7.2, 7.4), dpi=200)
    grid = fig.add_gridspec(3, 4, height_ratios=[1.15, 1.0, 0.8], hspace=0.62, wspace=0.38, left=0.085, right=0.985, top=0.875, bottom=0.065)
    loss_ax = fig.add_subplot(grid[0, :])
    step_axes = [fig.add_subplot(grid[1, :2]), fig.add_subplot(grid[1, 2:])]
    class_axes = [fig.add_subplot(grid[2, i]) for i in range(4)]
    n = max(len(d["next_token_loss_by_pass_count"]) for d in data.values())
    for ax in (loss_ax, *step_axes, *class_axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=RULE, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=0.6)
    for ax in (loss_ax, *step_axes):
        ax.axvspan(trained[0] - 0.5, trained[1] + 0.5, color=SHADE, linewidth=0, zorder=0)
        ax.axvline(shipped, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xticks([1, *range(3, n + 1, 3)])
        ax.set_xlim(0.5, n + 0.5)
        ax.set_xlabel("number of passes")
    for key, _, colour in SERIES:
        d = data[key]
        loss = d["next_token_loss_by_pass_count"]
        loss_ax.plot(range(1, len(loss) + 1), loss, color=colour, linewidth=1.6, solid_joinstyle="round")
        for ax, field in zip(step_axes, ("median_relative_step_by_pass", "median_angular_step_by_pass")):
            ax.plot(range(2, len(d[field]) + 1), d[field][1:], color=colour, linewidth=1.6, solid_joinstyle="round")
    loss_ax.set_title("Next-token loss with this many passes, nats", loc="left", color=INK)
    low, high = loss_ax.get_ylim()
    loss_ax.set_ylim(low - 0.06 * (high - low), high)
    loss_ax.text(shipped + 0.25, high, f"{shipped} passes: the shipped count", color=MUTED, fontsize=8, va="top")
    loss_ax.text(trained[1] + 0.7, low - 0.03 * (high - low), f"shaded: the pass counts the research model saw in training ({trained[0]} to {trained[1]})", color=MUTED, fontsize=7.5, va="center")
    a, b = data["inkling"]["next_token_loss_by_pass_count"], data["research"]["next_token_loss_by_pass_count"]
    loss_ax.text(n * 0.6, max(a[3:]) + 0.035 * (high - low), "Inkling 2 Mini", color=INK, fontsize=8.5, ha="center", va="bottom")
    loss_ax.text(n * 0.6, max(b[3:]) + 0.035 * (high - low), "Research model", color=INK, fontsize=8.5, ha="center", va="bottom")
    step_axes[0].set_title("Median relative step from the pass before", loc="left", color=INK)
    step_axes[1].set_title("Median angular step (1 - cosine)", loc="left", color=INK)
    for ax in step_axes:
        ax.set_yscale("log")
    step_axes[0].axhline(0.01, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
    step_axes[0].text(n + 0.3, 0.0108, "frozen threshold for converged", color=MUTED, fontsize=7.5, ha="right", va="bottom")
    for ax, name in zip(class_axes, CLASSES):
        for key, _, colour in SERIES:
            shares = data[key].get("class_share_by_passes_seen")
            if shares:
                xs = sorted(int(w) for w in shares)
                ax.plot(xs, [100 * shares[str(w)][name] for w in xs], color=colour, linewidth=1.6, marker="o", markersize=3.8, markeredgecolor="white", markeredgewidth=0.6, clip_on=False)
        ax.set_title(f"{name}, %", loc="left", color=INK)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
        ax.set_xticks([4, 12, 24, 32])
        ax.set_xlim(2.5, n + 0.8)
        ax.set_xlabel("passes seen")
    fig.text(0.085, 0.259, "Class of every position by the frozen thresholds, against the number of passes the classifier sees", fontsize=9.5, color=INK, ha="left", va="bottom")
    handles = [plt.Line2D([], [], color=colour, linewidth=1.8, label=name) for _, name, colour in SERIES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.942), ncols=2, frameon=False, fontsize=9, handlelength=1.6)
    fig.suptitle(title, x=0.085, y=0.988, ha="left", va="top", fontsize=10, fontweight="bold", color=INK)
    return fig


def main(folder: str) -> None:
    path = Path(folder)
    data = collect(path)
    (path / "figures").mkdir(exist_ok=True)
    title = "Loss, step size and trajectory classes against the number of passes\nEXTRAPOLATION beyond 3 passes (Inkling 2 Mini) and beyond 5 (research model)"
    fig = draw(data, 3, (1, 5), title)
    for suffix in ("png", "svg"):
        fig.savefig(path / "figures" / f"passes.{suffix}")
    plt.close(fig)
    (path / "figures" / "passes.json").write_text(json.dumps({"title": title, "shipped_passes": 3, "research_model_trained_passes": [1, 5], "checkpoints": data}, indent=1), encoding="utf-8", newline="\n")
    print(f"written: {path / 'figures' / 'passes.png'}")


if __name__ == "__main__":
    main(sys.argv[1])
