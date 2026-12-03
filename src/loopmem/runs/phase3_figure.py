"""The Jacobian figure: leading eigenvalues of the whole-sequence pass maps in the complex plane.

    uv run python -m loopmem.runs.phase3_figure results/phase3/jacobian_whole_gpu_v1

No model is loaded. Reads the stored spectra of a whole-sequence Jacobian run (``loopmem.runs.inkling_jacobian``):
for every prompt and for each of the two operating points inside the shipped three passes (the state pass 2 reads
and the state pass 3 reads), the leading eigenvalues that the Arnoldi iteration returned. Writes
``figures/eigenvalues.png``, ``figures/eigenvalues.svg`` and the numbers, ``figures/eigenvalues.json``, into the
folder given.

Everything here is at the shipped pass count: in distribution. Only the eigenvalues of largest modulus are
computed (six per map), so the figure shows the edge of each spectrum, not its bulk.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, RULE, BLUE = "#18212b", "#5a6877", "#d7dde4", "#257de0"
POINTS = (("S1", "the state pass 2 reads"), ("S2", "the state pass 3 reads"))


def collect(folder: Path) -> dict:
    out = {key: [] for key, _ in POINTS}
    for path in sorted((folder / "prompts").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for key, _ in POINTS:
            spectrum = record["operating_points"][key]["full_sequence"]
            out[key].append({
                "prompt": record["id"], "category": record["category"], "tokens": record["n_tokens"], "converged": spectrum["converged"],
                "real": spectrum["real"], "imag": spectrum["imag"],
            })  # fmt: skip
    return out


def draw(data: dict, title: str):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 9.5})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), dpi=200, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.78, bottom=0.14, wspace=0.06)
    circle = np.exp(1j * np.linspace(0, 2 * np.pi, 400))
    every = [abs(complex(a, b)) for entries in data.values() for e in entries for a, b in zip(e["real"], e["imag"])]
    right = max(1.3, max(every) * 1.08)
    for ax, (key, label) in zip(axes, POINTS):
        real = np.array([a for e in data[key] for a in e["real"]])
        imag = np.array([b for e in data[key] for b in e["imag"]])
        modulus = np.hypot(real, imag)
        ax.plot(circle.real, circle.imag, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.axhline(0, color=RULE, linewidth=0.6)
        ax.axvline(0, color=RULE, linewidth=0.6)
        ax.scatter(real, imag, s=26, color=BLUE, edgecolor="white", linewidth=0.7, zorder=3)
        ax.set_title(f"At {label}", loc="left", color=INK)
        ax.text(0.98, 0.97, f"{len(real)} eigenvalues, {int((modulus > 1).sum())} outside the unit circle\nlargest modulus {modulus.max():.2f}",
                transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top", ha="right")  # fmt: skip
        ax.set_aspect("equal")
        ax.set_xlim(-1.3, right)
        ax.set_ylim(-1.3, 1.3)
        ax.set_xlabel("real part")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)
    axes[0].set_ylabel("imaginary part")
    axes[0].text(np.cos(2.2), np.sin(2.2) + 0.06, "unit circle", color=MUTED, fontsize=7.5, ha="right", va="bottom")
    fig.suptitle(title, x=0.085, y=0.975, ha="left", va="top", fontsize=9.5, fontweight="bold", color=INK)
    return fig


def main(folder: str) -> None:
    path = Path(folder)
    data = collect(path)
    (path / "figures").mkdir(exist_ok=True)
    title = "Leading eigenvalues of one pass of Inkling 2 Mini, as a map of the whole sequence\nShipped three passes, in distribution. Eight prompts, the six of largest modulus for each"
    fig = draw(data, title)
    for suffix in ("png", "svg"):
        fig.savefig(path / "figures" / f"eigenvalues.{suffix}")
    plt.close(fig)
    (path / "figures" / "eigenvalues.json").write_text(json.dumps({"title": title, "operating_points": dict(POINTS), "spectra": data}, indent=1), encoding="utf-8", newline="\n")
    print(f"written: {path / 'figures' / 'eigenvalues.png'}")


if __name__ == "__main__":
    main(sys.argv[1])
