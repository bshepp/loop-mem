# LOOPMEM — memory and stability in looped language models

Project brief for a local Claude Code agent. Interlocutor: Brian. Written 2026-11-24.

Read this whole file before doing anything. Work the phases in order. Stop at every point marked **ASK**.

## 1. What this project is for

Looped (weight-tied, recurrent-depth) language models run the same block of layers several times per token. Two questions:

- **Q1, stability.** What does the latent state do as loop count grows: settle, cycle, drift, or blow up? Is the shipped loop count on a plateau, a peak, or one phase of a cycle?
- **Q2, memory.** Does the loop carry state that it wrote for itself and reads back, and if so, in what form? Can more of it be induced?

The target model is Thinking Machines' **Inkling 2 Mini**. The end product is a short, checkable result to send to Tim Li, a researcher there.

## 2. Working hypothesis

In a weight-tied loop, every pass reads the whole state with the same weights. Memory therefore cannot be an address that some passes leave alone. It has to be a dynamical object of the pass map F (state after a pass as a function of state before it):

| Object | What it stores | Signature |
|---|---|---|
| Fixed point in a subspace | a held value | Jacobian eigenvalue near +1 |
| Cycle | a counter or phase | complex eigenvalues near the unit circle; state recurs with period k |
| Slow direction | a value that decays over many passes | eigenvalue magnitude a little below 1 |
| Fast direction | nothing; forgotten | magnitude well below 1 |
| Unstable direction | nothing reliable | magnitude above 1 |

So Q1 and Q2 are the same measurement taken two ways: the spectrum of the pass-map Jacobian, and causal interventions on the subspaces it points to.

Idle "unused dimensions" are not expected. Under residual-stream bandwidth pressure, freed directions get reused. The realistic target is a subspace that is in use, weakly read by the output layers, and read by the next pass.

Expected forms of memory in the shipped model, most to least likely. Treat these as predictions to test, and report which were wrong:

1. Pass-phase state (which pass am I in)
2. Routing state (expert selection differing by pass)
3. Carried intermediate results on multi-step prompts
4. Storage in low-information token positions, read later through attention
5. A latched scratch register held across passes

## 3. What is known, and how well

Tags: `[excerpt]` = seen only as a search excerpt or abstract, `[secondary]` = from press coverage, `[unverified]` = nobody has checked. **Verify every item against a primary source before relying on it, and record what you found in `NOTES/verification.md`.**

**Inkling 2 Mini**
- `[secondary]` Released 2026-11-20, Apache 2.0, weights on Hugging Face. Repo id unknown; find it on the Thinking Machines org page.
- `[secondary]` 24 layers. First 6 run once, middle 12 run three times with shared weights, last 6 run once.
- `[secondary]` Mixture-of-experts. 26.4B total parameters, 3.4B active, about 20 GB.
- `[secondary]` The lab has an internal variable-loop research model. Not known to be released.
- `[secondary]` Goodfire published early interpretability work: later loops read more from the third block than the second, and the third block tends to read its own previous-loop output. Reported URL: goodfire.com/research/interpreting-inkling-2-mini `[unverified]`.

**Huginn-0125** (validation model)
- `[excerpt]` `tomg-group-umd/huginn-0125`, 3.5B parameters, Apache 2.0. Paper: arXiv 2502.05171. Training code: github.com/seal-rg/recurrent-pretraining.
- `[excerpt]` 2 prelude blocks, 4 recurrent blocks, 2 coda blocks. Loop count set with `num_steps` on the forward call or `generate`. Initial recurrent state is random noise.
- `[excerpt]` Trained with a randomly sampled iteration count, so long loops are in-distribution. Model card says gains run to about 64 steps.
- `[excerpt]` Authors report trajectories that converge, orbit, or drift along a direction ("sliders").
- `[excerpt]` Needs its own KV cache class; inference code is `raven_modeling_minimal.py`. Loads with `trust_remote_code=True`.
- `[excerpt]` Eight intermediate training checkpoints are published.

**Reading list.** Read in this order before Phase 3. All `[excerpt]`.
1. arXiv 2609.01924 — Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence? (virtual-unrolling adapter for weight-tied models)
2. arXiv 2604.11791 — A Mechanistic Analysis of Looped Reasoning Language Models (attention patterns stabilise across recurrences; cyclic fixed points)
3. arXiv 2610.18174 — Looped Reasoning Finishes Earlier Than You Think (an orbit may be functional or just a slowly decaying mode)
4. arXiv 2609.19934 — Beyond Depth Truncation (perturbation ratio 0.892 for Huginn at 32 steps; relative update magnitude metric)
5. arXiv 2610.24135 — Inside the Loop (permutation traversal with ground-truth intermediates; staircase)
6. arXiv 2602.10097 — Step-resolved data attribution for looped transformers (period-4 cycle on parity)
7. arXiv 2610.23036 — Towards Looped Models Done Right (expert selection varies by iteration in looped MoE)
8. arXiv 2507.02199 — Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer (negative probing result on Huginn; logit lens vs coda lens)
9. arXiv 2406.16254 — Confidence Regulation Neurons (training preserves an effective null space of the unembedding)
10. arXiv 2310.07325 — Memory Management in GELU-4L (components erase earlier outputs; freed subspace reused)
11. arXiv 2605.30757 — Chain-of-Thought and Compressed Looped Transformers: A Memory-Budget Separation (theory)

If any of these turns out to have already run an experiment below on a comparable model, say so in `NOTES/prior_art.md` and adjust the plan instead of duplicating it.

## 4. Ground rules

- **Security.** Both models execute repository code. Read the model code before running it. Do not pass `trust_remote_code=True` until you have read the file and summarised it in `NOTES/`. Pin revisions by commit hash.
- **Precision.** Full-precision weights only. No GGUF or other quantised builds: quantisation can flatten exactly the low-variance directions under study. Capture and analyse in float32 even if the forward pass runs in bf16; compute Jacobian products in float32 or float64.
- **Ablation.** Use mean ablation or resample ablation. Never zero ablation as the headline result.
- **Controls.** Every subspace intervention is reported next to a random subspace of matched dimension and matched variance.
- **Thresholds are fixed before the target run.** Set all classification thresholds on the toy model (Phase 1), write them to `thresholds.yaml`, commit, and do not change them after seeing Inkling data. If a change is needed, record why and report both versions.
- **Reproducibility.** Fixed seeds, pinned package versions, one config file per run, raw per-run outputs saved as parquet or npz with a JSON manifest.
- **Reporting.** Tag every claim in a results file as `[measured]`, `[replicated]`, or `[inferred]`. Report null results and failed predictions with the same prominence as positive ones.
- **Scope of claims.** Write-ups stay mechanistic: state, subspaces, eigenvalues, ablation effects. No statements about experience or sentience. Brian adds interpretation himself.
- **Extrapolation is labelled.** Any Inkling run at a loop count other than the shipped one is out-of-distribution and must say so in the figure title.
- **ASK before:** any download over 30 GB, any cloud spend, any fine-tuning run, any change to this file's phase order.

## 5. Shared definitions

State `h_k`: the residual stream at the loop boundary. `h_0` enters the first pass; `h_k` is the output of pass k. Shape: positions × width.

Per-pass metrics, logged for every prompt, position, and pass:
- relative step size: `‖h_k − h_{k−1}‖ / ‖h_{k−1}‖`
- cosine between consecutive states, and between consecutive updates
- state norm
- decoded KL: run the output layers on each `h_k` ("coda lens") and take KL between consecutive next-token distributions. Also record logit-lens KL and note where the two disagree.
- recurrence: `cos(h_k, h_{k−j})` for j = 1..8
- task loss or accuracy when decoding from `h_k`

Trajectory classes (thresholds from Phase 1):
- **converged** — step size decays towards zero
- **cyclic** — recurrence at some period j stays high while step size does not decay
- **drifting** — steady movement along a stable direction; norm or projection grows roughly linearly
- **chaotic** — two runs from states differing by a tiny perturbation separate exponentially
- **unclassified** — report the fraction; do not force a label

Perturbation growth: add a small random perturbation to `h_k`, run one pass, report the ratio of output difference to input difference. Below 1 is contraction.

Scratch-subspace test. A subspace S qualifies if all four hold, and the size of each effect beats the matched random control:
1. low variance in `h_0` (the input layers do not write it)
2. variance appears after pass 1 or 2 (the loop writes it)
3. ablating S between passes changes the final output (the next pass reads it)
4. ablating S after the last pass changes the output much less (the output layers do not read it directly)

Stored versus recomputed. This is the distinction that matters most:
- **Clear test.** Ablate S after pass k. If pass k+1 rewrites the same content, S was recomputable, not stored.
- **Swap test.** Patch S from prompt A into prompt B after pass k. If B's S stays A-like through later passes and B's output shifts towards A, the content was held. If it snaps back to B's own value, it was recomputed.
- **Latch test.** Compare the size of the update's component in S when S is intact versus cleared. A larger restoring update when cleared means an attractor.

## 6. Phases

### Phase 0 — setup and inventory

1. Record the machine: CPU, RAM, GPUs and VRAM, free disk. **ASK** Brian which machine and which GPU budget to plan around before choosing batch sizes.
2. Create the repo layout in section 7.
3. Locate and download Huginn-0125 and Inkling 2 Mini. Verify every `[secondary]` and `[excerpt]` fact in section 3.
4. Read both models' inference code. Write `NOTES/architecture_huginn.md` and `NOTES/architecture_inkling.md` covering: exact layer counts and which repeat; where the loop is implemented; whether loop count is a config value, an argument, or hard-coded; normalisation at the loop boundary; whether each pass keeps its own KV cache and whether a pass can attend to keys from an earlier pass; how expert routing works and whether routing is recomputed per pass; hidden width.
5. Build the capture hook for each model and confirm that capturing does not change outputs (bitwise or to float tolerance).
6. Read the Goodfire write-up and the reading list. Fill in `NOTES/prior_art.md`.

Exit: both models load and generate; hooks verified; architecture notes written.

### Phase 1 — toy model with known answers

Purpose: prove every probe finds memory when memory is known to exist, and set thresholds.

1. Build a small looped transformer with the same input / loop / output structure (a few million parameters).
2. Tasks with ground-truth intermediate values at every step:
   - permutation or pointer traversal with H hops, H larger than one pass can resolve
   - running parity
   - multi-digit addition with carries
3. Train variants: fixed loop count; randomly sampled loop count; an untied (unlooped) model of equal effective depth as baseline.
4. Run the full section 5 battery plus the Jacobian spectrum (Phase 3, step 5). Confirm the probes recover the known intermediate values, the parity cycle, and held carries.
5. Write `thresholds.yaml` and commit it.

Exit: a table showing each probe against ground truth, with failure cases.

### Phase 2 — Huginn replication

1. Sweep `num_steps` over 4, 8, 16, 32, 64, 128, 256, 512 on the prompt set (section 8).
2. Reproduce the published trajectory picture: convergence on most tokens, orbits and sliders on some. Reproduce the perturbation ratio and compare with the published 0.892.
3. Run the Jacobian spectrum at several loop depths.
4. Optional: repeat on two or three intermediate checkpoints to see when the structures appear in training.

Exit: a short replication note stating what matched, what did not, and what that implies for trusting the harness.

### Phase 3 — Inkling 2 Mini as shipped

All at the shipped loop count. This phase is in-distribution and is the core result.

1. **Capture** `h_0..h_3` over the prompt set. Target at least 200k token positions; store a random subsample of full states plus running statistics for the rest.
2. **Geometry.** PCA of `h_0`. Fraction of each pass's update lying outside the `h_0` subspace. Effective rank (participation ratio) per pass.
3. **Pass-phase probe.** Train a linear probe to classify which pass a state came from, with held-out prompts. Find the subspace that carries it. Ablate it between passes and test whether later passes then behave like earlier ones (compare attention patterns and routing against the unablated run). This is the first experiment to run; it needs nothing beyond the shipped model.
4. **Routing.** Log expert selection per pass per position. Measure how often selection changes between passes. Force passes 2 and 3 to reuse pass 1's expert identities and measure the accuracy change.
5. **Jacobian spectrum.** Using Jacobian-vector products (`torch.func.jvp` or equivalent) wrapped as a linear operator, run Arnoldi (for example `scipy.sparse.linalg.eigs`) for the leading eigenvalues of the one-pass map at the `h_1` and `h_2` operating points.
   - Do it two ways: per position with other positions frozen, and for the full sequence state on short prompts.
   - Routing is discrete, so the map is piecewise. Hold routing fixed at the observed selection, say so, and report routing flips separately.
   - Also compute singular values of the two-pass product (finite-time growth), since neither operating point is a fixed point.
   - Plot eigenvalues in the complex plane. Report counts with magnitude above 0.9, complex pairs near the unit circle, and anything above 1.
6. **Scratch-subspace test.** Candidates for S: leading Jacobian eigenvectors; update directions outside the `h_0` subspace; the pass-phase subspace; directions in the weak-singular-value tail of the output layers' linearisation. Run the four-condition test on each, then clear, swap, and latch tests on any that pass.
7. **Positions.** Per-position norm across passes. Identify high-norm, low-information positions (BOS, punctuation, repeated filler). Ablate their loop-written content and measure the effect on later tokens.
8. **Content.** On two-hop and carry-arithmetic prompts, probe candidate subspaces for the intermediate value. Compare decodability from `h_0`, `h_1`, `h_2`, `h_3`.
9. **Unlooped baseline.** Run steps 2 and 6 on an open dense model of similar active size, treating consecutive groups of layers as pseudo-passes. The dissociation in step 6 only counts as loop memory to the extent it exceeds this.

Exit: `results/phase3/SUMMARY.md` with one line per prediction in section 2 saying confirmed, refuted, or inconclusive.

### Phase 4 — Inkling beyond the shipped loop count

Out-of-distribution. Label every figure accordingly.

1. If the loop count is not adjustable, patch the forward pass to repeat the middle block n times. Confirm n = 3 reproduces shipped outputs exactly.
2. Sweep n over 1, 2, 3, 4, 6, 8, 12, 16, 24, 32.
3. Log the section 5 metrics. Classify trajectories. Report accuracy and class fractions against n.
4. Answer directly: at n = 3, is the state near a fixed point, mid-trajectory, or at one phase of a cycle?

Exit: the main figure for Tim (section 9).

### Phase 5 — inducing memory

**ASK** before starting. Do the toy model first; only move to Inkling if the toy result is clear.

1. **Protected register.** Reserve r residual dimensions (start with r = 16, 32, 64) that are projected out of the input layers' output and projected out before the output layers, so only the loop can write and read them. Train or fine-tune, then measure: does the loop use them (variance, ablation effect), does accuracy improve at fixed loop count, and do the eigenvalues in that subspace move towards 1?
2. **Randomised loop count** during fine-tuning, to force state that stays meaningful at any depth.
3. **Explicit carry.** A gated residual between passes. Compare stability at high n.
4. For Inkling, use LoRA on the loop block only, with the register hook. Keep the base model's shipped behaviour as the comparison.

Report induced results separately from Phase 3 and 4. They show what the architecture can support, not what the shipped model does.

## 7. Repo layout

```
loopmem/
  LOOPMEM.md            this file
  NOTES/                verification.md, prior_art.md, architecture_*.md, decisions.md
  configs/              one yaml per run
  thresholds.yaml       frozen after Phase 1
  src/
    hooks/              per-model state capture and intervention
    metrics/            section 5 metrics, trajectory classifier
    jacobian/           jvp operator, Arnoldi, plotting
    probes/             linear probes, subspace finders
    interventions/      ablate, patch, clear, swap, latch
    toy/                toy model and tasks
    data/               prompt set builders
  results/phaseN/       raw outputs, figures, SUMMARY.md
  report/               the write-up for Tim Li
```

Keep `NOTES/decisions.md` as a dated log of every judgement call.

## 8. Prompt set

A few hundred prompts per category, fixed and versioned:
- multi-digit arithmetic with carries
- two-hop factual questions
- in-context pointer chasing (synthetic, known intermediate values)
- plain prose continuation
- code continuation
- controls: repeated single token, shuffled tokens

Chain-of-thought suppressed for the probing categories, so the intermediate value is not written out in tokens.

## 9. Deliverable for Tim Li

A two-page note plus a figures folder and a link to the code:
1. One figure: accuracy, relative step size, and trajectory-class fractions against loop count, with the shipped count marked.
2. One figure: Jacobian eigenvalues in the complex plane at the shipped operating points.
3. One table: the section 2 predictions and what happened to each.
4. A plain statement of what was in-distribution and what was extrapolation.
5. Methods in enough detail to rerun, including the Huginn replication as evidence the harness works.

Draft it in neutral third person. Brian edits and sends it.

## 10. First session checklist

- [ ] Read this file
- [ ] Phase 0 steps 1 and 2, then **ASK** about hardware
- [ ] Verify section 3 facts; write `NOTES/verification.md`
- [ ] Read model code; write architecture notes
- [ ] Report back with: anything in section 3 that was wrong, whether Inkling's loop count is adjustable, whether passes share or separate KV caches, and a compute estimate per phase
