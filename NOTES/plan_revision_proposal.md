# Revision of the experiment plan

Status: **approved by Brian on 2026-11-29** ("go with your recommendations on all 5"; `decisions.md`, D20). Written
2026-11-25 after reading the model code. `LOOPMEM.md` is unchanged and still governs wherever this file is silent. The
phase order stays 0 → 1 → 2 → 3 → 4 → 5; what changes is what Phases 1, 3, 4 and 5 measure, because Inkling 2 Mini's
loop is not the loop the brief assumed. Background: `architecture_inkling.md`, `prior_art.md`, `verification.md`.
(The file keeps its original name so that earlier notes and summaries still point at it.)

> **Status on 2026-12-05.** The plan was carried out; this file is kept as approved. The four predictions of
> section 4a have been scored: 1 held (Phase 3 note, the fourth pass), 2 held (run on 2026-12-04; Phase 4 note,
> "The marker and the output layers"), 3 held in a stronger form (the research model has no marker), 4 is
> partly supported (Phase 3 note, "The transplant repeated"). The item listed as still open at the end, the
> baseline for step 10, was settled as the internal control (`decisions.md`, D48).

## 1. Why a revision is needed

The brief models a looped transformer as one residual stream `h` passed through the same block several times:
`h_k = F(h_{k−1})`. Huginn is exactly that. Inkling 2 Mini is not:

- every pass restarts from the first block's output;
- the only thing passed from pass k−1 to pass k is the pair of block sums `S_{k−1} = (b2[k−1], b3[k−1])`, read at the
  same token position as 48 learned "messages" and merged into each core layer's inputs by a learned rank-64 gate;
- pass 1 runs with no message and no gates; passes 2, 3, … are identical in weights and differ only through `S`.

So for Inkling the questions become:

- **Q1, stability.** What does `S_k` do under `S_{k+1} = G(S_k)` as k grows, and where on that trajectory is k = 3?
- **Q2, memory.** What does the message channel carry that pass k+1 could not rebuild from the prelude output alone, in
  what subspace, and is it held or rewritten?

Three public facts sharpen the plan:

1. The variable-loop sibling is public and was trained with 1–5 passes. Pass-count sweeps on it are in-distribution up
   to 5, and Thinking Machines has already published its benchmark scores at 1–5 passes and no-CoT results at 10.
2. Goodfire reports one coordinate (2027) written positive at the end of passes 1 and 2 and negative at the end of
   pass 3. Passes 2 and 3 have the same weights and the same non-message inputs, so the model is distinguishing them
   through the message. That is a pass counter in all but name, and nobody has tested it causally.
3. A third party is already capturing per-pass activations to 16 passes and training pass classifiers, from
   re-quantised weights and without interventions. Descriptive pass-resolved geometry will not be new for long;
   interventions and spectra will.

## 2. Restated definitions (replacing section 5 for Inkling; section 5 stands as written for Huginn)

**State.** `S_k = (b2[k], b3[k])` for k = 1..n, per position 2 × 2304 numbers. `b1` (prelude output) plays the role the
brief gave `h_0` in the variance comparison only; it is not a point on the trajectory.

**Per-pass metrics**, logged per prompt, position and pass, separately for `b2` and `b3` and jointly:

- relative step `‖S_k − S_{k−1}‖ / ‖S_{k−1}‖` and **angular step** `1 − cos(S_k, S_{k−1})`. The next pass reads only the
  RMS-normalised state, so the angular quantity is the one the model can act on; both are reported.
- cosine between consecutive updates; state norm.
- recurrence `cos(S_k, S_{k−j})`, j = 1..8.
- **decoded distribution at pass k.** In Inkling the coda reads only the last pass's state, so "apply the output
  layers to `S_k`" is *exactly* "run the model with n = k passes". The coda lens is therefore not an approximation
  here: KL between consecutive decoded distributions is KL between the model at n = k and at n = k−1. The logit lens is
  recorded only to note disagreement; Goodfire found it uninformative in the core.
- task loss or accuracy at n = k.
- **channel quantities** (new): mixing weights β for the 48 message readers; gate statistics κ and γ; the share of each
  core-layer input that comes from the message versus the current pass (Goodfire's decomposition).

**Trajectory classes** are unchanged, with thresholds from Phase 1, but are only meaningful where there are enough
passes: on the research model for n up to at least 8, not at the shipped n = 3 (three states, two steps).

**Perturbation growth.** Perturb `S_k` as read by the next pass, run one pass, report output difference over input
difference, with the perturbation projected onto the tangent of the normalisation (radial perturbations are annihilated
by construction and would bias the ratio down).

**Scratch-subspace test, restated.** For a subspace V of the 2304-dimensional block space:

1. low variance of `b1` in V (the prelude does not write it);
2. variance appears in `b2[k]` or `b3[k]` (the core writes it);
3. ablating V in `S_k` *as read by the message readers of pass k+1* changes the final output;
4. ablating V in `S_n` *as read by the coda and final readout* changes the output much less, measured on the full output
   path (readout → norm → unembedding → soft-cap), not on the unembedding matrix alone.

For k < n, conditions 1, 2 and 4 hold for all of `S_k` by construction, since nothing but the next pass reads it. The
informative versions are therefore: condition 3 on states of passes 1..n−1, and all four on the last pass's state, where
the coda can read directly.

**Stored versus recomputed.** The message channel gives the cleanest possible version:

- **Message-necessity test (new, top level).** Run pass k+1 with the message replaced by (a) the corpus-mean message per
  reader, (b) the message from a different prompt at the same position, (c) no message at all, i.e. a repeat of pass 1.
  If the output is unchanged, pass k+1 recomputes everything it needs from the prelude and nothing is carried.
- **Clear test.** Ablate V in `S_k` as read by pass k+1; measure whether `S_{k+1}` contains the same content in V again.
- **Swap test.** Give pass k+1 of prompt B the V-component of prompt A's `S_k`. Held content: B's `S_{k+1}`, `S_{k+2}`
  stay A-like in V and B's output moves towards A's. Recomputed content: B's state snaps back.
- **Latch test.** Compare the V-component written by pass k+1 with V intact versus cleared in its input.

All with mean or resample ablation and a random subspace of matched dimension and matched variance, as the brief
requires.

## 3. Predictions restated (section 2's list, with what each now means)

| # | Brief | Restated for Inkling | Current evidence |
|---|---|---|---|
| 1 | Pass-phase state | `S_k` carries a pass count that pass k+1 reads through the message; pass 1 is additionally marked by the absence of a message | Goodfire's coordinate 2027 is consistent with it; untested causally |
| 2 | Routing state | (a) expert selection differs by pass and matters; (b) the previous pass controls *where the next pass reads* (β), a second kind of routing | (a) shown on a different looped MoE; (b) described by Goodfire as "tagging" |
| 3 | Carried intermediate results | intermediate values on multi-hop prompts are decodable from `S_k`, arrive pass by pass, and transplant with the swap test | TM: N-hop accuracy improves with passes to 10 (behavioural only) |
| 4 | Storage at low-information positions | messages at BOS and punctuation positions matter disproportionately to later tokens | none |
| 5 | Latched scratch register | a subspace of `S` with a Jacobian eigenvalue near +1 that passes the swap test | none |

## 4. Phase by phase

### Phase 1 — toy models (changed)

Build **two** small looped architectures so every probe is validated on the kind of loop it will be used on:

- **T-iter:** state iterated through a tied block with input re-injection (Huginn-like).
- **T-msg:** each pass restarts from the prelude output and reads a gated message from the previous pass's block sums
  (Inkling-like, with block attention residuals reduced to the minimum that preserves the mechanism).

Tasks as in the brief (pointer traversal after arXiv 2610.24135, running parity, addition with carries), variants as in
the brief (fixed loop count, sampled loop count, untied baseline). Additions: random-input and input-shuffled controls
for the parity cycle, because the published period-4 cycle was measured on one alternating input; a known pass-counter
task, so the counter probe and the counter-swap intervention have ground truth before they are used on Inkling.
Thresholds are chosen by a rule fixed in advance (maximise agreement with ground-truth trajectory class on held-out toy
runs) and written to `thresholds.yaml`.

### Phase 2 — Huginn replication (refined, same intent)

- One 512-step trajectory per prompt gives every shorter step count; several seeded initial states per prompt give
  path independence.
- Compare class fractions with arXiv 2604.11791 (non-fixed-point tokens 0.05–0.14%) rather than with the paper's
  qualitative picture alone.
- Perturbation ratio: state our definition; report a sensitivity table over the choices arXiv 2609.19934 leaves open
  (norm, positions, injection step, horizon); compare with 0.892 as "same kind of quantity", not as a replication.
- Jacobian spectra at steps 4, 8, 16, 32, 64, per position and full-sequence. New.
- Clear and swap tests on the loop state, expected to reproduce "recomputed from the injected embedding with a memory
  of about two recurrences" (arXiv 2609.01924). A harness that finds stored memory in Huginn is suspect.

### Phase 3 — Inkling 2 Mini as shipped (restructured)

In this order; steps 1–4 are forward-only and cheap.

1. **Capture and non-interference.** Hooks on and off give identical logits. Capture `b1`, `S_1..S_3`, β, κ, γ, router
   choices. Target ≥ 200k positions with subsampling as in the brief.
2. **Reproduce Goodfire's published statistics** as an external check of the harness: preference of cross-pass readers
   for block 3; coordinate 2027's mean normalised value (+32.4) and its sign pattern across passes.
3. **Message necessity** (definition above), per pass and per reader group (Q, K, V, MoE). This is the first number
   that says how much the loop carries at all.
4. **Pass counter** (the brief's "first experiment to run", now with a causal handle):
   - linear probe for pass index from `S_k`, held-out prompts;
   - full replay is an identity, not an experiment: giving pass 3 the whole of `S_1` makes it an exact repeat of
     pass 2, so the output is exactly the two-pass model's. (Added 2026-11-25 after building the hook; it is used
     as a hook test.) The informative interventions swap only part of the state:
   - localise: difference of means between `S_1` and `S_2` and the probe directions give a candidate counter
     subspace; give pass 3 the state `S_2` with only that subspace taken from `S_1`, against a matched random
     subspace. Prediction if the subspace carries the count: pass 3 writes to coordinate 2027 at layer 17 with
     pass 2's sign and shows pass-2-like β and routing, while the output stays closer to the three-pass model
     than to the two-pass model;
   - an extra pass: run four passes and see whether pass 4 repeats pass 3's last-pass behaviour or reverts
     (extrapolation on Inkling 2 Mini, in-distribution on the research model);
   - repeat on the research model, which cannot know its last pass in advance.
5. **Routing.** Top-1 switch rate between passes (the metric of arXiv 2610.23036) and top-8 set overlap, with
   position-shuffled and prompt-shuffled chance baselines; force passes 2 and 3 to reuse pass-1 experts; ablate only the
   MoE message to see how much of the routing change the message causes.
6. **Jacobian spectrum of G** at `S_1` (pass 1→2) and `S_2` (pass 2→3): JVP + Arnoldi, per position with other positions
   frozen and full-sequence on short prompts, routing held fixed and flips reported separately, plus singular values of
   the single maps and of the two-pass product. Mode-wise checks after arXiv 2610.18174: scale one mode's coordinate,
   compare the nonlinear result with the linear prediction.
7. **Subspace tests.** Candidates: leading Jacobian directions; the counter subspace; the outlier coordinates; the
   directions the 48 readers and the 48 gates read (their weight rows give these directly). Four conditions, then clear,
   swap and latch.
8. **Positions.** Mean-ablate messages at BOS, punctuation and filler positions only, against matched random positions.
9. **Content.** N-hop lookup and carry arithmetic with chain-of-thought suppressed: decode each intermediate value from
   `S_1`, `S_2`, `S_3`; swap the probe subspace between prompts.
10. **Baseline (needs a decision).** The brief's dense-model pseudo-pass baseline guarded against calling ordinary
    depth "loop memory". Here states of passes before the last are unread by the output layers by construction, so that
    guard is less informative. Proposed replacement: internal controls — the same ablations applied to the depth-wise
    channel (`b1` as read by the core), and the research model at n = 1. The dense baseline can stay as an optional
    extra.

### Phase 4 — beyond the shipped count (changed target)

- **Research model first:** n = 1, 2, 3, 4, 5 (in-distribution), then 6, 8, 10, 12, 16, 24, 32 (extrapolation, labelled).
  State metrics, classification, decoded KL between consecutive n, task accuracy, alongside Thinking Machines'
  published capability numbers at 1–5 and 10.
- **Inkling 2 Mini second:** same sweep, every n ≠ 3 labelled extrapolation.
- The direct answer the brief asks for — at n = 3, is the state near a fixed point, mid-trajectory, or at one phase of a
  cycle — is given for both, with the counter result from Phase 3 explaining any last-pass effect.

### Phase 5 — inducing memory (reframed; still gated by its own ASK)

The shipped model already has a gated carry between passes. Before adding a protected register, characterise the
existing gate: its effective rank, which coordinates it opens, and whether fine-tuning with sampled pass counts (which
the research model approximates) moves Jacobian eigenvalues towards 1. Toy first, as the brief says.

## 4a. Predictions written down before any run above three passes (2026-11-25)

Recorded after the first-light run at the shipped count (`results/first_light/first_light_inkling_v1/`) and before
anything has been run at four or more passes or on the research model. They follow from the reader mechanism and the
first-light numbers; each can fail.

1. **Inkling 2 Mini, pass 4 reads differently.** After pass 3 the marker coordinate (2027) is cleared from block 3
   but not from block 2. The marker is a leading contributor to the score gap that makes cross-pass readers choose
   block 3. So in a four-pass run, the readers of pass 4 should put visibly less weight on block 3 than the readers of
   passes 2 and 3 do, starting with the first block-3 layer. If their weights are unchanged, the marker is not what
   steers them and Goodfire's "tagging" reading needs revising.
2. **Fewer passes is out of range for the coda in a specific way.** At one or two passes the coda receives a block-3
   state that still carries the marker at about +30 RMS units. Setting that one coordinate to its pass-3 value in the
   state the coda reads should move the two-pass output distribution towards the three-pass one by more than the same
   edit on a matched random coordinate does. If it does not, the marker is not what the coda keys on.
3. **The research model clears the marker less.** It was trained with one to five passes and could not know which
   pass was last, then post-trained at three. Prediction: weaker clearing at pass 3 than in Inkling 2 Mini, and no
   clearing at the last pass of a four- or five-pass run. Strong clearing at pass 3 only would mean the behaviour was
   learned in post-training; clearing at whichever pass is last would mean the model is told, or infers, the count.
4. **Multi-hop answers arrive pass by pass.** On prompts that need two lookups, the model at one pass should more
   often name the intermediate entity and at two or more passes the final one (seen once in first light, on one
   prompt; see the summary there). On N-hop lookup prompts the number of hops resolved should rise by a roughly
   constant amount per pass.

## 5. Deliverable (section 9), adjusted

1. Figure: accuracy, step size (raw and angular) and class fractions against pass count for the research model, with
   in-distribution passes shaded and n = 3 marked; Inkling 2 Mini overlaid as extrapolation.
2. Figure: eigenvalues of the pass-map Jacobian at `S_1` and `S_2`.
3. Table: the five predictions as restated above.
4. A short causal result on the pass counter, if it holds.
5. In-distribution versus extrapolation, and methods including the Huginn replication.

## 6. Decisions

Resolved 2026-11-29 (`decisions.md`, D20–D24):

1. This restatement: approved (D20, closing D5).
2. Reading of the precision rule: confirmed (D21, closing D3).
3. Cloud budget: cap of $50 on Hugging Face Jobs (D22).
4. Both Inkling checkpoints on the workstation: yes; the research model is downloaded at its pinned revision (D23).
5. Run order: the brief's order, with no early look at a fourth pass on Inkling (D24).

Still open, not needed before Phase 3:

- Baseline for Phase 3 step 10: internal controls, dense model, or both.
