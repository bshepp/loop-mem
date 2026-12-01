"""The limiting-behaviour detector of Blayney et al. (arXiv 2604.11791, App. D, Alg. 1), for comparison with ours.

Re-implemented from the authors' code (github.com/HughBlayney/looped-mechanistic-analysis, MIT licence,
``src/looped_internals/analysis/behaviors.py`` and ``experiments/limiting_behaviour.ipynb`` at commit 3429a8d), so
that it can be applied to the series this project keeps. It reads one number per token and recurrence: the cosine
between the token's state after that recurrence and its state after the last one. Over the ``lookback`` recurrences
before the last, in this order:

- **fixed point**: at least ``round(fixed_point_fraction * lookback)`` of the cosines are ``1 - closeness`` or more;
- **orbit**: after removing a fitted line and applying a Hann window, the largest non-constant Fourier amplitude is
  at least ``closeness / 2`` and its frequency is at least two cycles in the window;
- **slider**: the fitted line rises by more than ``closeness`` over the window;
- **unknown** otherwise.

The paper gives ``closeness`` 0.05; the notebook in the repository uses 0.01. Both use a lookback of 32 out of 128
recurrences and a fraction of 0.9. The arithmetic is float32, as theirs is.

What differs from ours (``loopmem.metrics.classify``): it looks at the direction of the state only, against the
state at one later recurrence, and a token counts as a fixed point while it stays within a cosine of 0.95 (or
0.99) of that state. A two-state cycle whose states are 10% of the state's length apart has a cosine of 0.995
between them and is a fixed point by this rule.
"""

import numpy as np

LABELS = ("fixed_point", "orbit", "slider", "unknown")


def classify_cosine_series(
    cosine: np.ndarray, closeness: float, fixed_point_fraction: float = 0.9, slider_gradient: float | None = None
) -> dict:
    """``cosine``: ``[lookback, tokens]``, the cosine to the last state over the recurrences before the last one
    (the last one's cosine with itself left out). Returns arrays over tokens: ``label`` (one of ``LABELS``),
    ``n_close``, ``amplitude`` and ``frequency`` of the largest non-constant Fourier component (cycles per
    recurrence), and ``gradient`` of the fitted line (cosine per recurrence).
    """
    series = np.asarray(cosine, dtype=np.float32)
    n, tokens = series.shape
    if n == 0:
        raise ValueError("at least one recurrence before the last is needed")
    if slider_gradient is None:
        slider_gradient = closeness / n

    n_close = (series >= np.float32(1.0 - closeness)).sum(axis=0)
    needed = round(fixed_point_fraction * n)

    design = np.stack([np.arange(n, dtype=np.float32), np.ones(n, dtype=np.float32)], axis=1)  # [n, 2]
    coefficients = np.linalg.lstsq(design, series, rcond=None)[0].astype(np.float32)  # [2, tokens]
    gradient = coefficients[0]
    windowed = (series - design @ coefficients) * np.hanning(n).astype(np.float32)[:, None]
    magnitudes = np.abs(np.fft.rfft(windowed, axis=0))[1:]  # the constant term left out
    if magnitudes.shape[0]:
        dominant = magnitudes.argmax(axis=0)
        amplitude = 4.0 * magnitudes[dominant, np.arange(tokens)] / n  # corrected for the Hann window
        frequency = (dominant + 1) / n
    else:
        amplitude, frequency = np.zeros(tokens), np.zeros(tokens)

    fixed = n_close >= needed
    orbit = ~fixed & (amplitude >= closeness / 2.0) & (frequency >= 2.0 / n)
    slider = ~fixed & ~orbit & (gradient > slider_gradient)
    label = np.full(tokens, "unknown", dtype=object)
    label[slider], label[orbit], label[fixed] = "slider", "orbit", "fixed_point"
    return {"label": label, "n_close": n_close, "amplitude": amplitude, "frequency": frequency, "gradient": gradient}


def window_before(one_minus_cosine: np.ndarray, lookback: int) -> np.ndarray:
    """The detector's input from a kept series. ``one_minus_cosine``: ``[n, tokens]``, one minus the cosine of the
    states after 0 to n - 1 recurrences to the state after n (``huginn_phase2.step_and_cosine_series``). Returns the
    cosine over the last ``lookback`` of them."""
    if not 1 <= lookback <= one_minus_cosine.shape[0]:
        raise ValueError(f"lookback {lookback} does not fit a series of {one_minus_cosine.shape[0]}")
    return (1.0 - one_minus_cosine[-lookback:].astype(np.float64)).astype(np.float32)
