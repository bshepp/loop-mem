"""Figure for the Phase 2 note: the size of the step by recurrence in float32 and in bf16, on the same prompts.

Usage: python -m loopmem.runs.plot_huginn_precision results/phase2/gpu_v1 results/phase2/gpu_bf16_v1

Reads the kept series of both runs (``series/<prompt>.npz``, the relative step at every recurrence and position)
for the prompts both runs have, and writes ``step_by_precision.png`` into the second directory. One line per
precision: the median over positions, with the band from the 10th to the 90th percentile. The first position of
every prompt is left out, as everywhere in Phase 2.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
FLOAT32, BF16 = (
    "#257de0",
    "#f47230",
)  # categorical slots 1 and 2 of the reference palette (validated as a pair)
PUBLISHED = (
    32,
    0.019,
)  # arXiv 2609.19934: the relative update "from 0.92 to 0.019" over 32 steps
CONVERGED = 0.01  # thresholds.yaml, converged_step


def steps_by_recurrence(run: Path, names: list[str]) -> np.ndarray:
    """``[recurrences, positions of all the prompts]``."""
    return np.concatenate(
        [
            np.load(run / "series" / f"{name}.npz")["relative_step"][:, 1:]
            for name in names
        ],
        axis=1,
    ).astype(float)


def summary(steps: np.ndarray) -> dict:
    low, median, high = np.quantile(steps, [0.1, 0.5, 0.9], axis=1)
    return {"low": low, "median": median, "high": high, "mean": steps.mean(axis=1)}


def main(float32_dir: str, bf16_dir: str) -> None:
    first, second = Path(float32_dir), Path(bf16_dir)
    names = sorted(
        {p.stem for p in (first / "series").glob("*.npz")}
        & {p.stem for p in (second / "series").glob("*.npz")}
    )
    wide, half = steps_by_recurrence(first, names), steps_by_recurrence(second, names)
    recurrences = np.arange(1, wide.shape[0] + 1)
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=160, facecolor=SURFACE)
    fig.subplots_adjust(left=0.085, right=0.86, top=0.77, bottom=0.11)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ends = {}
    for label, steps, colour in (("float32", wide, FLOAT32), ("bf16", half, BF16)):
        s = summary(steps)
        ax.fill_between(
            recurrences,
            s["low"],
            s["high"],
            color=colour,
            alpha=0.16,
            linewidth=0,
            zorder=2,
        )
        ax.plot(
            recurrences,
            s["median"],
            color=colour,
            linewidth=2,
            solid_capstyle="round",
            zorder=3,
            label=label,
        )
        ends[label] = s
    ax.axhline(CONVERGED, color=TEXT_2, linewidth=1, linestyle=(0, (2, 3)), zorder=1)
    ax.annotate(
        "frozen threshold for “converged”: 0.01",
        (1.15, CONVERGED),
        textcoords="offset points",
        xytext=(0, 4),
        fontsize=8,
        color=TEXT_2,
    )
    ax.plot(
        *PUBLISHED,
        marker="o",
        markersize=8,
        markerfacecolor=SURFACE,
        markeredgecolor=TEXT,
        markeredgewidth=1.6,
        linestyle="none",
        zorder=5,
    )
    ax.annotate(
        "published mean\nat step 32: 0.019",
        PUBLISHED,
        textcoords="offset points",
        xytext=(9, 9),
        fontsize=8.5,
        color=TEXT,
        linespacing=1.4,
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(1, 512)
    ax.set_ylim(3e-7, 3)
    ax.set_xticks(
        [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"],
    )
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("recurrence", fontsize=9, color=TEXT_2)
    ax.set_ylabel(
        "step into a recurrence, relative to the state", fontsize=9, color=TEXT_2
    )
    for label, colour in (("float32", FLOAT32), ("bf16", BF16)):
        last = ends[label]["median"][-1]
        mantissa, exponent = f"{last:.1e}".split("e")
        value = (
            f"{last:.3f}"
            if last >= 1e-3
            else f"${mantissa}\\times10^{{{int(exponent)}}}$"
        )
        ax.annotate(
            f"{label}\n{value} at 512",
            (512, last),
            textcoords="offset points",
            xytext=(8, 0),
            fontsize=9,
            color=TEXT,
            va="center",
            linespacing=1.4,
            annotation_clip=False,
        )
        ax.plot(
            [512],
            [last],
            marker="o",
            markersize=5,
            color=colour,
            zorder=4,
            clip_on=False,
        )
    ax.legend(
        loc="upper right",
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
        handlelength=1.6,
        borderaxespad=0.6,
    )
    at32 = {label: s["mean"][31] for label, s in ends.items()}
    fig.text(
        0.085,
        0.95,
        "Huginn-0125: in bf16 the step stops near 0.013; in float32 it falls to rounding noise",
        fontsize=12,
        color=TEXT,
        ha="left",
        va="center",
    )
    fig.text(
        0.085,
        0.86,
        f"The same {len(names)} prompts ({wide.shape[1]:,} token positions) in both precisions, 512 recurrences from the same seeded state.\n"
        "Line: median over positions. Band: 10th to 90th percentile.\n"
        f"Means at recurrence 32, to set against the published one: {at32['bf16']:.4f} in bf16, {at32['float32']:.4f} in float32.",
        fontsize=9,
        color=TEXT_2,
        ha="left",
        va="center",
        linespacing=1.5,
    )
    out = second / "step_by_precision.png"
    fig.savefig(out, facecolor=SURFACE)
    print(f"wrote {out} ({len(names)} prompts, {wide.shape[1]} positions)")


if __name__ == "__main__":
    main(*sys.argv[1:])
