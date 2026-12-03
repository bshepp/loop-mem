"""The Phase 4 figure: loss, step size and trajectory classes against the number of passes, both checkpoints.

    uv run python -m loopmem.runs.phase4_figure results/phase4

No model is loaded. Reads, for Inkling 2 Mini and for the research model, the scores of the sweep
(``<name>_pass33_v1/d93_scores.json``: next-token loss and median relative step by pass count) and the summary of
the twin run (``<name>_twin33_v1/summary.json``: the frozen classifier's class of every position, by the number of
passes it sees). Writes ``figures/passes.png``, ``figures/passes.svg`` and the numbers behind them,
``figures/passes.json``, into the folder given.

The brief asks for accuracy against the loop count. The answer measure of Phase 3 scores the first token of the
answer, which is often not the token that carries it (results/phase3/SUMMARY.md, "Content"), so the task measure
here is the next-token loss on the prompt itself, over every position.

Every pass count other than the trained ones is EXTRAPOLATION; the figure's title says so.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = (("inkling", "Inkling 2 Mini", "#257de0"), ("research", "Research model", "#f47230"))  # checked for colour-vision deficiency on white
CLASSES = ("converged", "cyclic", "chaotic", "unclassified")
INK, MUTED, RULE = "#18212b", "#5a6877", "#d7dde4"


def collect(folder: Path, form: str = "state") -> dict:
    out = {}
    for key, name, _ in SERIES:
        scores = json.loads((folder / f"{key}_pass33_v1" / "d93_scores.json").read_text(encoding="utf-8"))
        entry = {
            "name": name,
            "prompts": scores["prompts"],
            "positions": scores["positions"],
            "next_token_loss_by_pass_count": [v["mean"] for v in scores["next_token_loss"]["all"].values()],
            "median_relative_step_by_pass": [None, *(v["median"] for v in scores["C3"]["overall"]["all"].values())],
        }
        twin = folder / f"{key}_twin33_v1" / "summary.json"
        if twin.exists():
            summary = json.loads(twin.read_text(encoding="utf-8"))
            windows = summary["forms"][form]["windows"]
            entry["class_share_by_passes_seen"] = {w: e["share"] for w, e in windows.items()}
            entry["twin_positions"] = summary["positions"]
        out[key] = entry
    return out


def draw(data: dict, shipped: int, title: str):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 9.5})
    fig = plt.figure(figsize=(7.2, 6.0), dpi=200)
    grid = fig.add_gridspec(2, 4, height_ratios=[1.25, 1.0], hspace=0.5, wspace=0.35, left=0.08, right=0.985, top=0.86, bottom=0.085)
    top = [fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[0, 2:])]
    bottom = [fig.add_subplot(grid[1, i]) for i in range(4)]
    n = max(len(d["next_token_loss_by_pass_count"]) for d in data.values())
    for ax in (*top, *bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=RULE, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=0.6)
    for key, _, colour in SERIES:
        d = data[key]
        loss, step = d["next_token_loss_by_pass_count"], d["median_relative_step_by_pass"]
        top[0].plot(range(1, len(loss) + 1), loss, color=colour, linewidth=1.6, solid_joinstyle="round")
        top[1].plot(range(2, len(step) + 1), step[1:], color=colour, linewidth=1.6, solid_joinstyle="round")
    for ax, label in zip(top, ("Next-token loss with this many passes, nats", "Median relative step from the pass before")):
        ax.set_title(label, loc="left", color=INK)
        ax.axvline(shipped, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xticks([1, *range(3, n + 1, 3)])
        ax.set_xlim(0.5, n + 0.5)
        ax.set_xlabel("number of passes")
    low, high = top[0].get_ylim()
    top[0].text(shipped + 0.4, high, f"{shipped} passes: the shipped count", color=MUTED, fontsize=8, va="top")
    a, b = data["inkling"]["next_token_loss_by_pass_count"], data["research"]["next_token_loss_by_pass_count"]
    k = n // 2
    top[0].text(k, max(a[3:]) + 0.03 * (high - low), "Inkling 2 Mini", color=INK, fontsize=8.5, ha="center", va="bottom")
    top[0].text(k, min(b[3:]) - 0.03 * (high - low), "Research model", color=INK, fontsize=8.5, ha="center", va="top")
    top[1].set_yscale("log")
    top[1].axhline(0.01, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
    top[1].text(n + 0.3, 0.0108, "frozen threshold for converged", color=MUTED, fontsize=7.5, ha="right", va="bottom")
    for ax, name in zip(bottom, CLASSES):
        for key, _, colour in SERIES:
            shares = data[key].get("class_share_by_passes_seen")
            if shares:
                xs = sorted(int(w) for w in shares)
                ax.plot(xs, [100 * shares[str(w)][name] for w in xs], color=colour, linewidth=1.6, marker="o", markersize=3.6, markeredgecolor="white", markeredgewidth=0.6, clip_on=False)
        ax.set_title(f"{name}, % of positions", loc="left", color=INK)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
        ax.set_xticks([4, 12, 24, 32])
        ax.set_xlim(2.5, n + 0.8)
        ax.set_xlabel("passes seen")
    handles = [plt.Line2D([], [], color=colour, linewidth=1.8, label=name) for _, name, colour in SERIES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 0.925), ncols=2, frameon=False, fontsize=9, handlelength=1.6)
    fig.suptitle(title, x=0.08, y=0.985, ha="left", va="top", fontsize=10.5, fontweight="bold", color=INK, wrap=True)
    return fig


def main(folder: str) -> None:
    path = Path(folder)
    data = collect(path)
    (path / "figures").mkdir(exist_ok=True)
    title = "Loss, step size and trajectory classes against the number of passes\nEXTRAPOLATION beyond 3 passes for Inkling 2 Mini and beyond 5 for the research model"
    fig = draw(data, 3, title)
    for suffix in ("png", "svg"):
        fig.savefig(path / "figures" / f"passes.{suffix}")
    plt.close(fig)
    (path / "figures" / "passes.json").write_text(json.dumps({"title": title, "shipped_passes": 3, "checkpoints": data}, indent=1), encoding="utf-8", newline="\n")
    print(f"written: {path / 'figures' / 'passes.png'}")


if __name__ == "__main__":
    main(sys.argv[1])
