"""Figure for the Inkling first-light run: the marker coordinate across passes, and which layers write it.

Usage: python -m loopmem.runs.plot_inkling_first_light results/first_light/first_light_inkling_v1

Reads only ``metrics.json`` (committed), writes ``marker_coordinate.png`` next to it. Colour encodes the block
(blue: block 2, orange: block 3) in every panel; passes are separated by position, not colour.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLOCK2, BLOCK3 = "#257de0", "#f47230"  # categorical slots 1 and 2 of the reference palette (validated as a pair)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def main(run_dir: str) -> None:
    run = Path(run_dir)
    prompts = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["prompts"]
    weights = np.array([p["n_tokens"] for p in prompts.values()], dtype=float)
    coord = next(iter(prompts.values()))["coordinate"]["index"]
    passes = (1, 2, 3)

    def per_prompt(block):  # [prompts, passes]
        return np.array([[p["coordinate"][f"{block}_pass{k}"]["mean"] for k in passes] for p in prompts.values()])

    b2, b3 = per_prompt("b2"), per_prompt("b3")
    pooled2, pooled3 = (weights[:, None] * b2).sum(0) / weights.sum(), (weights[:, None] * b3).sum(0) / weights.sum()
    writes_key = "write_to_coordinate_per_core_layer_in_block_rms_units"
    layers = next(iter(prompts.values()))[writes_key]["layers"]
    writes = np.array([[p[writes_key][f"pass{k}"] for k in passes] for p in prompts.values()]).mean(0)  # [pass, layer]

    fig = plt.figure(figsize=(12.0, 4.6), dpi=160, facecolor=SURFACE)
    grid = fig.add_gridspec(1, 4, width_ratios=[1.25, 1, 1, 1], wspace=0.28, left=0.06, right=0.985, top=0.71, bottom=0.21)

    # --- panel A: value of the coordinate in each block sum after each pass -----------------------------------
    ax = fig.add_subplot(grid[0, 0])
    style(ax)
    for values, per, colour, name in ((pooled2, b2, BLOCK2, "block 2"), (pooled3, b3, BLOCK3, "block 3")):
        for k, x in enumerate(passes):  # one faint dot per prompt shows the spread
            ax.scatter(np.full(len(per), x), per[:, k], s=14, color=colour, alpha=0.28, linewidths=0, zorder=2)
        ax.plot(passes, values, color=colour, linewidth=2, solid_capstyle="round", zorder=3, label=name)
        ax.scatter(passes, values, s=64, color=colour, edgecolors=SURFACE, linewidths=2, zorder=4)
    for x, v in zip(passes, pooled3):  # the story is block 3: label its three values
        ax.annotate(f"{v:+.1f}", (x, v), textcoords="offset points", xytext=(0, 9 if v > 5 else -15), ha="center",
                    fontsize=9, color=TEXT)  # fmt: skip
    ax.annotate("block 2", (3, pooled2[-1]), textcoords="offset points", xytext=(10, -3), fontsize=9, color=TEXT)
    ax.annotate("block 3", (3, pooled3[-1]), textcoords="offset points", xytext=(10, -3), fontsize=9, color=TEXT)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set_xlim(0.7, 3.75)
    ax.set_xticks(passes, [f"after\npass {k}" for k in passes])
    ax.set_ylim(-14, 40)
    ax.set_ylabel("value in the block sum (RMS units)", fontsize=9, color=TEXT_2)
    ax.set_title("Value after each pass", fontsize=10.5, color=TEXT, loc="left", pad=8)

    # --- panels B: what each core layer writes to the coordinate, one panel per pass ---------------------------
    colours = [BLOCK2 if layer < layers[len(layers) // 2] else BLOCK3 for layer in layers]
    first = None
    for i, k in enumerate(passes):
        ax = fig.add_subplot(grid[0, i + 1], sharey=first)
        first = first or ax
        style(ax)
        ax.bar(layers, writes[i], width=0.62, color=colours, edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.axhline(0, color=TEXT_2, linewidth=1, zorder=4)
        last = writes[i][-1]
        ax.annotate(f"{last:+.1f}", (layers[-1], last), textcoords="offset points", xytext=(0, 5 if last > 0 else -12),
                    ha="center", fontsize=9, color=TEXT)  # fmt: skip
        ax.set_xticks(layers, [str(layer) for layer in layers], fontsize=7.5)
        ax.set_xlabel("core layer", fontsize=9, color=TEXT_2)
        ax.set_ylim(-18, 26)
        ax.set_title(f"What each layer writes, pass {k}", fontsize=10.5, color=TEXT, loc="left", pad=8)
        if i == 0:
            ax.set_ylabel("write (units of the block's RMS)", fontsize=9, color=TEXT_2)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=8, color=c) for c in (BLOCK2, BLOCK3)]
    fig.legend(handles, ["block 2 (layers 6-11)", "block 3 (layers 12-17)"], loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=2, frameon=False, fontsize=9, labelcolor=TEXT, handletextpad=0.3, columnspacing=1.4)  # fmt: skip
    fig.text(0.06, 0.955, f"Coordinate {coord} of Inkling 2 Mini's block sums: large after passes 1 and 2, cleared from block 3 by pass 3",
             fontsize=12.5, color=TEXT, ha="left", va="center")  # fmt: skip
    subtitle = (
        f"First light at the shipped 3 passes: {len(prompts)} short prompts, {int(weights.sum())} token positions; "
        "faint dots are single prompts.\n"
        "Descriptive only. The pattern was first reported by Goodfire and is reproduced here."
    )
    fig.text(0.06, 0.865, subtitle, fontsize=9, color=TEXT_2, ha="left", va="center", linespacing=1.5)
    out = run / "marker_coordinate.png"
    fig.savefig(out, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
