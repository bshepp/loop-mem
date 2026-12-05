# First light — Huginn-0125, local, 2026-11-25

**What this is.** A first run on the real model to check that the step-by-step driver computes what the model
computes, and a first look at per-step dynamics: seven short prompts, two seeded initial states each, 128 recurrence
steps, CPU, float32. Positions are pooled over prompts and seeds with the begin-text position left out: 208 in all.

**What this is not.** The Phase 2 replication. The prompt set is tiny, the sweep stops at 128 steps rather than 512,
nothing is classified (`thresholds.yaml` is unset), and the Jacobian results are for one position in each of two
prompts.

Tags: `[measured]` computed in this run; `[replicated]` a published number or pattern reproduced here; `[inferred]`
interpretation. Published figures quoted for comparison come from full-text digests in `NOTES/research_notes/` and
have not been re-checked against the PDFs.

Provenance: config `configs/first_light_huginn.yaml`; commit `d4f8816` (clean); weights and code at revision
`bb6621b6…`, code SHA-256 checked against the reviewed files before import; transformers 4.53.3, torch 2.11.0.
Per-step summaries in `metrics.json`; per-position arrays in `raw/states_metrics.npz` (not in git).

## 1. The driver computes what the model computes

| Check | Result |
|---|---|
| Driver's final logits vs `model.forward(num_steps=8, input_states=…)` from the same initial state | bitwise identical on both prompts tested `[measured]` |
| Generates | "The capital of France is Paris. It is the largest city in France and the second" (16 steps, greedy) `[measured]` |
| Unique parameters | 3,564,976,800 — the paper's "3.5B"; the 3.91B in the file counts the tied output head twice `[measured]` |
| State norm | pinned at 76.38 (76.35–76.41) at every step after the first, by the block's final norm `[measured]` |
| Speed on this CPU | 128 steps in about 33 s for 9–28 tokens; decoding every step costs about the same again `[measured]` |

## 2. Convergence

Relative step `‖h_k − h_{k−1}‖ / ‖h_{k−1}‖`, pooled over the 208 positions:

| Step | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| median | 1.81 | 0.86 | 0.53 | 0.22 | 0.040 | 1.4e-3 | 1.9e-6 | 7.6e-7 |
| 90th percentile | 1.84 | 0.94 | 0.66 | 0.33 | 0.068 | 7.7e-3 | 2.8e-3 | 3.3e-4 |
| maximum | 1.88 | 1.02 | 0.89 | 0.40 | 0.127 | 5.3e-2 | 2.2e-2 | 2.7e-3 |

- No position moves by more than 0.3% per step at step 128, and the slowest are still shrinking (section 4); the
  median reached float32 round-off by step 64. `[measured]`
- The pooled mean falls below 0.03 at step 18 and the pooled maximum at step 47. A published analysis reports
  Huginn's update magnitude below 0.03 beyond iteration 16 (arXiv 2609.19934). `[replicated]`, loosely: different
  prompts, and that paper's aggregation is not stated.
- Between steps 8 and 40 the median step shrinks by a steady factor of 0.81 per step (0.809, 0.813, 0.805, 0.811
  over successive eight-step windows). `[measured]`
- Output distributions settle sooner than states: the median KL between consecutive coda-lens distributions is below
  5e-4 (the threshold in the model card's example) from step 16, and the maximum over all positions from step 34.
  The last-position top-1 token is final by step 12 in every prompt, by step 6 in six of seven. `[measured]`
- The next-token loss on the prompt's own tokens is not lowest at convergence: in six of seven prompts it is
  slightly lower at an earlier step (4, 8 or 16) than at the fixed point (for example 3.84 at step 8 against 3.88 at
  step 128). `[measured]` Small differences, small sample.

## 3. Path independence

Two initial states per prompt start a relative distance of 1.4 apart (independent noise). The two trajectories meet:
median relative distance 1e-2 to 4e-2 at step 16, 2e-4 to 4e-3 at step 32, and at round-off (about 1e-6) by step 128
in six of seven prompts. The code prompt is at 8.5e-5 and still closing. Both seeds give the same final top-1 token
in every prompt. `[measured]` The Huginn paper shows path independence qualitatively. `[replicated]`

## 4. One slowly decaying oscillation

All eight of the slowest positions at step 128 are in the code prompt. Their steps shrink by only 0.963–0.973 per
step between steps 64 and 128, and consecutive updates point in nearly opposite directions (cosine −0.79 to −0.96
over the last 16 steps; corrected 2026-12-05, this said 0.966 and −0.86). `[measured]` That is the signature of a mode of the full-sequence map with an eigenvalue
near −0.97: a flip that dies out slowly, not a persistent orbit. `[inferred]` No position in this sample shows a
persistent orbit or a slider. With 208 positions, and published rates of 0.05–0.14% for non-fixed-point tokens
(arXiv 2604.11791), none was to be expected, so this says nothing either way about whether they exist.

## 5. Perturbation growth

- **One step.** Gaussian perturbation of the whole sequence state at 10% and at 1% of each position's norm, one
  recurrence: output difference over input difference is 0.60–0.68 for every prompt at every step from 4 to 128, the
  same at both sizes to within 0.01 (0.52–0.65 at step 1). `[measured]`
- **Followed for 16 steps** after a 10% perturbation at step 16: 0.60–0.67 after one step, 0.07–0.15 after eight,
  0.008–0.067 after sixteen. Geometric mean per step over the sixteen: **0.79** (0.74–0.85 by prompt); over steps 9–16
  alone it is 0.76–0.90. `[measured]`
- Published: a "per-iteration noise ratio" of 0.892 for Huginn at 32 steps (arXiv 2609.19934). Same kind of quantity,
  same side of 1; the number depends on the horizon, which that paper does not state, so this is a comparison and not
  a replication. `[measured]` A random perturbation decays fast at first and then at the rate of the slowest modes,
  so longer horizons give larger per-step ratios. `[inferred]`

## 6. Jacobian of the one-step map at one position

Map: the last position's state, all other positions held fixed (5,280 dimensions). Twelve leading eigenvalues by
Arnoldi on Jacobian-vector products, in float32.

| Prompt | Step | Converged | Leading moduli | Leading angles |
|---|---|---|---|---|
| arithmetic | 4 | no (7 of 12) | 0.785, 0.763, 0.758 (and one real, 0.777) | 30°, 4°, 16° |
| arithmetic | 16 | yes | 0.758, 0.753, 0.750, 0.739 | 75°, 106°, 49°, 22° |
| arithmetic | 64 | yes | 0.760, 0.755, 0.748, 0.740 | 108°, 75°, 49°, 21° |
| prose | 4 | no (10 of 12) | 0.757, 0.751, 0.725, 0.721 | 34°, 44°, 36°, 76° |
| prose | 16 | yes | 0.752, 0.750, 0.731, 0.728 | 72°, 30°, 60°, 48° |
| prose | 64 | no (10 of 12) | 0.752, 0.752, 0.731, 0.731 | 72°, 30°, 60°, 48° |

- No leading eigenvalue is near +1 and none exceeds 1: at these positions the map is a contraction with leading
  modulus about 0.76. `[measured]`
- All but one of the eigenvalues returned belong to complex pairs, with rotation periods mostly between 3 and 22
  steps: the leading modes are decaying spirals, not monotone decays. `[measured]`
- The spectrum at step 16 and step 64 is the same to two or three digits; by step 16 the state is close enough to
  its fixed point that this is the Jacobian there. `[inferred]`
- Half the Arnoldi runs hit their restart limit unconverged (5–7 minutes each on CPU) and returned 7 or 10 of the
  12 eigenvalues. `[measured]` The leading moduli are tightly clustered, which is what makes them slow to separate.
  `[inferred]` Remedy in `NOTES/decisions.md`, D19.
- The one-position map understates the slowest modes of the whole sequence: its leading modulus is 0.76, the typical
  position's observed decay is 0.81 per step, and the code prompt has a mode near 0.97. The full-sequence spectrum
  is the next thing to compute. `[inferred]`

## 7. Coda lens against logit lens

The two lenses rarely pick the same top token: at 6% of positions at step 1 and at 16–18% from step 8 on, including
at convergence. `[measured]` Their step-to-step KL curves, by contrast, are similar after step 8. So the logit lens
tracks *when* the state stops changing but not *what* the model will output; the two coda blocks do real work.
`[inferred]` Consistent with the lens disagreements reported in arXiv 2507.02199.

## 8. Against the brief's hypothesis table

| Object | Signature | Seen here |
|---|---|---|
| Fixed point (held value) | eigenvalue near +1 | not among the leading eigenvalues at the two positions examined |
| Cycle | complex eigenvalues near the unit circle; recurrence | complex pairs yes, but at modulus 0.76; no recurrence without decay |
| Slow direction | modulus a little below 1 | one decaying flip near −0.97 in one prompt |
| Fast direction | modulus well below 1 | the bulk |
| Unstable direction | modulus above 1 | none |

Read plainly: on this sample Huginn's recurrence is a contraction to a fixed point that does not depend on the
initial state, which is the picture the literature gives and the opposite of a loop that holds state. `[inferred]`
That is what makes it a good harness check and a poor place to look for stored memory.
