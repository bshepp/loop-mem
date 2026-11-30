"""Figure for the Phase 2 note: the size of the step by recurrence, position by position, for three kinds of prompt.

Usage: python -m loopmem.runs.plot_huginn_phase2 results/phase2/local_v1

Reads the per-prompt records (committed), writes ``step_by_recurrence.png`` next to them. One panel per prompt: one
that settles at the usual rate, the settled prompt with the slowest late decay, and one that never settles (if the
run has one). One line per position; in the last two panels colour picks out the positions from the first slow one
on (the model is causal: a position that is slow to settle keeps every later one moving).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

from loopmem.runs.huginn_summary import late_decay_rows  # noqa: E402

SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
EARLY, LATE = "#257de0", "#f47230"  # categorical slots 1 and 2 of the reference palette (validated as a pair)
FLOOR = 1e-5


def choose(records: list[dict]) -> list[tuple[str, dict, int | None]]:
    """``(title, record, first slow position)`` for up to three prompts: the settled prompt with the median late
    rate (no position picked out), the settled prompt with the slowest, and the unsettled prompt with the largest
    step at the end."""
    rows = late_decay_rows(records, floor=FLOOR)
    by_id = {r["id"]: r for r in records}
    settled = sorted((r for r in rows if r["settled"]), key=lambda r: r["rate"])
    moving = sorted((r for r in rows if not r["settled"]), key=lambda r: -r["last_step"])
    chosen = []
    if settled:
        typical = settled[(len(settled) - 1) // 2]
        chosen.append((f"Settles at the usual rate|late step \u00d7{typical['rate']:.2f} per recurrence", by_id[typical["prompt"]], None))
        if settled[-1] is not typical:
            slow = settled[-1]
            chosen.append((f"Settles slowly|late step \u00d7{slow['rate']:.2f} per recurrence", by_id[slow["prompt"]], slow["first_moving"]))
    if moving:
        last = moving[0]["last_recurrence"]
        chosen.append((f"Does not settle|still moving at recurrence {last}", by_id[moving[0]["prompt"]], moving[0]["first_moving"]))
    return chosen


def main(run_dir: str) -> None:
    run = Path(run_dir)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "prompts").glob("*.json"))]
    chosen = choose(records)
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.1 * len(chosen), 4.7), dpi=160, facecolor=SURFACE, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.74, bottom=0.2, wspace=0.08)
    for ax, (title, record, first_slow) in zip(axes[0], chosen):
        steps = np.array(record["relative_step"], dtype=float)  # [reported recurrences, positions]
        recurrences = np.array(record["report_steps"])
        picked = first_slow is not None
        first_slow = first_slow if picked else steps.shape[1]
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for position in range(1, steps.shape[1]):  # the first position does not depend on the prompt
            late = position >= first_slow
            ax.plot(recurrences, steps[:, position], color=LATE if late else EARLY, linewidth=1.3 if late else 0.9, alpha=0.9 if late else 0.45,
                    solid_capstyle="round", zorder=3 if late else 2)  # fmt: skip
        ax.axhline(1e-6, color=TEXT_2, linewidth=1, linestyle=(0, (2, 3)), zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(1, 560)
        ax.set_ylim(2e-7, 3)
        ax.set_xticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("recurrence", fontsize=9, color=TEXT_2)
        kind, detail = title.split("|")
        # two texts on fixed baselines: a two-line title sits higher in a panel whose first line has a descender
        ax.text(0.0, 1.135, kind, transform=ax.transAxes, fontsize=10, color=TEXT, ha="left", va="baseline")
        ax.text(0.0, 1.045, f"{record['id']}, {record['n_tokens']} tokens", transform=ax.transAxes, fontsize=10, color=TEXT, ha="left", va="baseline")
        if picked:
            n_late = steps.shape[1] - first_slow
            detail = (f"positions {first_slow} to {steps.shape[1] - 1}" if n_late > 1 else f"position {first_slow}") + "\n" + detail
        ax.annotate(detail, (0.97, 0.955), xycoords="axes fraction", ha="right", va="top", fontsize=8.5, color=TEXT, linespacing=1.5,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 2.0}, zorder=5)  # fmt: skip
    axes[0][0].set_ylabel("step into a recurrence, relative to the state", fontsize=9, color=TEXT_2)
    axes[0][0].annotate("float32 noise", (1.15, 1e-6), textcoords="offset points", xytext=(0, 4), fontsize=8, color=TEXT_2)
    handles = [plt.Line2D([], [], color=EARLY, linewidth=2, alpha=0.6), plt.Line2D([], [], color=LATE, linewidth=2)]
    fig.legend(handles, ["earlier positions", "from the first position that is slow or still moving at the end (named in the panel)"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9, labelcolor=TEXT, columnspacing=2.0)  # fmt: skip
    positions = sum(r["n_tokens"] - 1 for r in records)
    fig.text(0.075, 0.955, "Huginn-0125: most positions reach a fixed point within about 100 recurrences; a few take hundreds, or have not by 512",
             fontsize=12, color=TEXT, ha="left", va="center")  # fmt: skip
    fig.text(0.075, 0.885, f"One line per token position, 512 recurrences from a seeded random state. Three of the {len(records)} prompts "
             f"({positions} positions) of the pilot run.", fontsize=9, color=TEXT_2, ha="left", va="center")  # fmt: skip
    out = run / "step_by_recurrence.png"
    fig.savefig(out, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
