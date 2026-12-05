# Prior art

> **Status on 2026-12-05.** Compiled on 2026-11-24, four days after the models' release, and kept as written.
> Its table of planned experiments is a plan of that date: the Jacobian spectra, the pass-phase probe with its
> causal test, the sweep past the shipped pass count and Phase 5 have all been run since (`README.md`). Entries
> on other people's work "in progress" are as of that date and were not rechecked, except the lab's
> announcement, reread on 2026-12-04 (`NOTES/decisions.md`, D122).

Compiled 2026-11-24 from the brief's reading list, the Goodfire write-up, Thinking Machines' own material, and a search
for anything published about the two looped checkpoints in the four days since release. Provenance: **[read]** = read by
me in full this session; **[digest]** = from a reader agent's full-text digest under `research_notes/` (figures were not
viewed by the readers, so numbers that exist only in plots are missing); **[listed]** = found by the post-release survey
through page summaries, not read in full by anyone on this project.

The brief asks: has any of this already run an experiment we plan, on a comparable model? Short answer:

- **Nobody has published a Jacobian spectrum of the pass map of a trained looped language model**, on Huginn, Ouro or
  Inkling. That part of the plan is new.
- **Nobody has published causal interventions on Inkling's cross-pass channel** (ablating, swapping or holding the
  message). Goodfire's analysis is descriptive.
- **Three planned experiments have direct precedents** and should be reframed as replications or extensions: the
  expert-routing-per-pass test (done on another looped MoE), the stored-versus-recomputed test on Huginn (done, with a
  negative answer for storage), and a pass-identity classifier on Inkling (in progress by a third party, without a
  causal test).
- **Loop-count sweeps on the variable-loop model are already public** for capability: 1–5 passes on the full benchmark
  suite and 10 passes on no-CoT tasks. State-level dynamics across those passes are not.

## 1. Work on Inkling 2 Mini and the variable-loop model

### Goodfire, "Interpreting Inkling 2 Mini" (2026-11-20) [read]

Early-access study by Lee, Krishnamurthy, Merullo, Balsam and Lubana. Shipped model, three passes, 13,233 tokens from 400
FineWeb documents for the activation analyses.

- **Input decomposition.** Each layer input is an explicit weighted sum of earlier sublayer outputs (through the
  depth-wise and cross-loop mixing weights and the gate), so each earlier write gets an exact share of each later input.
  Depth-wise reads favour recent blocks. Cross-loop reads favour block 3 over block 2, and block 3's layers "almost
  always" read block 3 of the previous loop.
- **Weight-space reader/writer analysis.** 104 reader vectors (56 depth-wise, 48 cross-loop) compared with all 3.5M MoE
  output-neuron vectors; the pairs with |cos| > 0.30 concentrate in the last layer of each block. Interpretation offered:
  late layers "tag" a block so that later readers select it.
- **Outlier coordinate 2027.** One of 2304 coordinates has mean RMS-normalised value +32.4, about 46% of the squared
  norm. It is written at layer 17 (their layer 18), **strongly positive at the end of loops 1 and 2 and strongly negative
  at the end of loop 3**. It is among the top contributors (17%, 19%, 11%, 6% for the Q, K, V and MoE readers of the first
  block-3 layer in loop 2) to the score difference that makes cross-loop readers choose block 3. Their reading: it tells
  the next loop where to read, and is cleared after the last loop "because the model does not expect any future loops".
- **Lenses.** Logit lens works poorly except in the last layers of each loop; tuned lens and coda lens (applying block 4
  to the state) "work very well". A Jacobian lens is mentioned but not evaluated.
- **Not done:** any intervention; any run at a pass count other than 3; the variable-loop model; routing; anything
  dynamical (step sizes, fixed points, spectra); per-position or per-task analysis.

Relevance: the sign flip of coordinate 2027 between loop 2 and loop 3 is, on its face, evidence for the brief's
prediction 1 (pass-phase state). Loops 2 and 3 run identical weights from identical inputs apart from the message, so the
model can only know it is in its last pass from the message. Goodfire does not test this causally and does not say how
the count is carried. It is the most direct lead available.

### Thinking Machines: announcement and model cards (2026-11-20) [read]

- Variable-loop model, benchmark suite at 1–5 passes (full table in the card; copied to
  `research_notes/varloop_benchmarks_by_pass.md`). Typical shape: large gains from 1 to 3, roughly flat from 3 to 5 with
  run-to-run wobble; long-context and multi-hop tasks keep improving to 5; closed-book recall is flat.
- No-CoT evaluation at 1, 2, 3, 5 and 10 passes: the 50% time horizon rises from 16 s (1 pass) to 37 s (3 passes) and is
  "roughly flat" beyond; "running it with ten does not significantly degrade its performance". On N-Hop Lookup the model
  "follows longer chains with more passes, improving out to ten loops".
- Chain-of-thought gets shorter with more passes (3,703 → 1,661 mean reasoning tokens from 1 to 5 passes on GPQA Diamond
  items answered correctly at all counts) without measurable loss of legibility.
- No state-level analysis. The only statement on choosing three passes is that gains level off.

### Third-party work since release

| Item | What it does | Status | Overlap |
|---|---|---|---|
| `d0rbu/looped-mechanisms` (GitHub, created 2026-11-22, MIT) [read: README and study protocol at `841e707`] | Captures the active-block output at four token positions for every layer visit; runs the research model at **every pass count from 1 to 16** and Inkling 2 Mini at 3, locally from **GGUF IQ4_NL** re-quantisations through llama.cpp, plus three-pass runs hosted on NDIF. Reports active-block RMS, cosine to the same layer one pass earlier, nearest-neighbour distances between loops, Gaussianity, an **MLP classifier of loop index** per core layer (held-out prompts, up to 16 classes), four-choice accuracy on 64 ARC-Challenge and 64 HellaSwag items versus pass count, and layer distillation. | In progress. The repository documents the protocol but contains no numbers; results live on an ephemeral dashboard URL that was not read. | Trajectory metrics (partly), loop-count sweep to 16, pass-identity classification. No interventions, no Jacobians, no message-channel or gate analysis, no routing; local runs are not at native precision. |
| NDIF / nnsight blog, "Opening the box of Inkling 2 Mini" (2026-11-20) [listed] | Tutorial; logit-lens agreement with the final prediction reported as at most 0.31 anywhere in the core. | Published | Lens only. |
| NDIF Looped Lens Challenge (opened 2026-11-23) [listed] | Open challenge to decode intermediate loop states; leaderboard scores around 0.65–0.68 reported. | Running | Content probing. |
| `DavidFlorez/looped-latent-language-es` [listed] | Coda-lens and logit-lens readouts per pass on the research model. | No numbers in README | Content probing. |
| Community pass-count sweeps on the research model, 1–5 passes, GGUF builds (HF discussions on the research repo; individual posts) [listed] | Small accuracy or perplexity tables, e.g. WikiText-2 perplexity 9.93 → 9.22 from 1 to 5 passes. | Posted; numbers not re-checked | Capability versus passes, in range only. |

Tooling found: nnsight 0.8.3 with NDIF remote execution supports both checkpoints (hosted at three passes; backward
passes and parameter access need a "trusted" key). No SAEs, transcoders or TransformerLens support. No official
higher-precision weights and no verified community de-quantisation.

Not found anywhere: Jacobian or eigenvalue analysis, fixed-point or cycle tests, perturbation growth, routing per pass,
activation patching or ablation results on either checkpoint. (The survey did not search LessWrong, the Alignment Forum
or arXiv listings exhaustively; that gap is open.)

## 2. Work on Huginn

| Paper | What was done | What it means for us |
|---|---|---|
| Geiping et al., arXiv 2502.05171 [digest] | Qualitative latent trajectories on three prompts (PCA; distance to a 128-step reference): convergence, orbits, "sliders". Path independence shown qualitatively with up to five initial states. Benchmarks to 64 steps. Training logged relative step size. | No thresholds, no class fractions, no Jacobians. The one published analysis notebook uses a 64-step reference and `ln_f`-normalised states, not what the figure caption says. |
| Blayney et al., arXiv 2604.11791, NeurIPS 2026 [digest] | Convergence of each layer's state to its value at recurrence 128, across Ouro, Huginn, retrofitted Llama and others. FFT-based classifier (fixed point / orbit / slider / unknown) with hand-tuned thresholds. **Non-fixed-point tokens in Huginn: 0.05–0.14% of tokens.** Attention patterns and a "mixing score" stabilise. Input injection is what makes the recurrence stable. Spectral radius of a *linearised residual transition*: Huginn 0.24, with the authors' caveat that their formula does not hold for normalised models. Jacobian eigenvalues only for randomly initialised blocks. MIT-licensed code. | The closest existing trajectory classifier, and the comparison point for our Phase 2 class fractions. Their distance-to-final metric hides oscillation that a consecutive-step metric shows; we report both. Their evidence says orbits and sliders are rare, which tempers the brief's expectation of finding them "on some" tokens. |
| Dau et al., arXiv 2609.19934 [digest] | "Per-iteration noise ratio" 0.892 for Huginn at 32 steps (Qwen dense baselines ≈ 1.01–1.06). Relative update magnitude: Huginn's falls from 0.92 to 0.019, below 0.03 after iteration 16. NLL by step count to 32. | The 0.892 figure is real but its procedure is under-specified; we cannot claim to "reproduce" it, only to measure the same kind of quantity under a stated definition and report how it moves with the unspecified choices. |
| Wang & Reid, arXiv 2609.01924 [digest] | Mean-Jacobian readout lens with a virtual-unrolling adapter; eleven causal experiment families on Ouro and Huginn at 16 recurrences. **Store versus recompute on Huginn:** attenuating the re-injected embedding from any recurrence onward destroys the output (0/8 recover, even for the last 4 of 16); swapping in another prompt's embedding flips the answer in 30/30 cases. Conclusion: "continuous recomputation from the injected encoding with a 2-recurrence memory, not a memory buffer". Projection ablation, token-direction controls. | This is the brief's clear/swap test, already run on Huginn, with the answer "recomputed". Our Huginn phase should reproduce that as a harness check and expect it, not look for stored memory there. Their controls are not matched random subspaces and their ablation is projection, so our version (mean/resample ablation, matched controls) is still a methodological upgrade. |
| Lu et al., arXiv 2507.02199 [digest] | Logit lens and coda lens on arithmetic; rank trajectories of intermediate and final tokens; GSM8K without CoT to 256 steps (flat, 3–5%). | Lens choice depends strongly on which core block is read. No trained probes. |

## 3. Toy models, other looped models, theory

| Paper | What was done | What it means for us |
|---|---|---|
| Sesodia et al., arXiv 2610.24135, NeurIPS 2026 [digest] | Directed pointer chasing on a 16-node cycle with 1–15 hops; 3.2M-parameter looped model (4 layers × 8 iterations) solves it in every seed where a 25.7M untied model does not at the same learning rate; linear probes show a per-iteration "staircase" of hops; whole-state patching. Loop count fixed per model; nothing past the trained count; no fixed-point or Jacobian analysis. MIT code, no checkpoints, about 5.5 hours per run on an H200. | Phase 1's pointer task and probe design already exist. Reuse the task definition and compare our staircase with theirs. Sampled loop counts, parity, addition and the dynamics battery are what Phase 1 adds. Their training budget is far beyond the local GPU, so Phase 1 must use smaller instances of the task. |
| Kaissis et al., arXiv 2602.10097 [digest] | A one-block looped model on 40-bit parity shows cos(h_t, h_{t+4}) ≈ 0.95 and a four-state cycle — on a single alternating input with input re-injection. | A known example of a cycle carrying a counter, with the caveat that it may be input-driven. Phase 1 should test random inputs and check the Jacobian to separate an autonomous cycle from a driven one. |
| Park & Rusch, arXiv 2610.18174 [digest] | Small recurrent reasoners (HRM, TRM and others) on puzzles. Jacobian at a solved fixed point; leading oscillatory eigenspace; a mode with modulus r sets settling time log(1/δ)/(−log r); scaling a mode's coordinate and comparing nonlinear rollout with linear prediction; suppressing a mode before versus after the output stabilises to tell functional from merely slow. | The methodological template for our spectrum work: mode-wise interventions with a linear prediction to compare against, and the functional-versus-slow test by timing. Their operating points are fixed points; ours at the shipped count are not, which is why the brief's finite-time singular values are needed as well. |
| Huang et al., arXiv 2610.23036 [digest] | Looped MoE (25 experts, top-2; 8B total / 0.8B active) in "Huginn-style" and "Ouro-style" variants. **Top-1 expert switch rate between adjacent iterations 49.4%; forcing iterations 2–8 to reuse iteration-1 expert identities costs 1–11 points** depending on benchmark. Single seed, no chance baseline. Checkpoints public but need CUDA and a custom loader; smallest looped MoE is 8.8B parameters. | The brief's routing experiment (Phase 3 step 4) has been run on a different looped MoE. On Inkling it is still new, and it differs in kind: Inkling's router sees the gated message. Adopt their switch-rate metric for comparability and add the chance baseline they lack. |
| Zhang, arXiv 2605.30757 [digest] | Theory: a loop with a small recurrent state is a small-space reasoner. | Does not constrain either of our models, whose state spans every position. |

## 4. Background

- Stolfo et al., arXiv 2406.16254 [digest]: entropy neurons write to the low-singular-value tail of the unembedding and
  act through the final normalisation's scale (about 80% of their effect in GPT-2 Small and LLaMA2 7B). Lesson for the
  scratch-subspace test: a direction that the unembedding barely reads can still be read by the final norm, so condition
  4 must be measured on the whole output path (readout → norm → unembedding → softcap), not on the unembedding matrix.
- Janiak et al., arXiv 2310.07325 [digest]: erasure of an earlier head's output is shown in a four-layer model; reuse of
  the freed directions is not. Lesson: test "read by a later component" causally, along the specific path, and do not
  trust direct logit attribution where erasure may be happening.
- Not yet read, and relevant: Kimi Team, "Attention Residuals", arXiv 2603.15031 (the block-residual scheme Inkling
  uses); Gurnee et al. 2026, arXiv 2607.15495 (the Jacobian lens that 2609.01924 and Goodfire refer to); "Think Fast",
  arXiv 2606.07157 (the no-CoT benchmark TM used); TM's "end-to-end 4-bit training" article.

## 5. Planned experiments against prior art

| Planned experiment (brief) | Done before? | On what | Our position |
|---|---|---|---|
| Per-pass trajectory metrics and classification (§5; Phases 2 and 4) | Partly | Huginn (three papers, different metrics); Inkling research model to 16 passes from GGUF weights, in progress | Replication on Huginn; on Inkling new at native precision, on the state `(b2, b3)` rather than one layer's output, with thresholds fixed in advance |
| Perturbation growth (§5; Phase 2) | Yes, loosely | Huginn (0.892) | Same quantity under a stated definition; sensitivity to the unstated choices reported |
| Jacobian spectrum of the pass map (Phase 3 step 5) | **No** | — | New on both models |
| Loop-count sweep beyond the shipped count (Phase 4) | Capability: yes, to 10. State: in progress by a third party | Research model | Capability curve is known; our figure adds state dynamics and classification. Sweeps to 5 are in-distribution on the research model |
| Pass-phase probe and ablation (Phase 3 step 3) | Probe: in progress (MLP classifier). Causal test: **no** | Inkling | Linear probe, then the causal test through the message channel, anchored on coordinate 2027 |
| Routing per pass; forced reuse (Phase 3 step 4) | Yes | A different looped MoE | Extension to Inkling with a chance baseline |
| Scratch subspace; clear, swap, latch (Phase 3 step 6) | Clear and swap on the injected input: yes | Huginn | Replication on Huginn (expected answer: recomputed); **new on Inkling**, where the message channel makes the test clean |
| Storage at low-information positions (Phase 3 step 7) | **No** | — | New |
| Content probing of intermediates (Phase 3 step 8) | Lens-based: yes. Trained probes on real looped LMs: little | Huginn (lens), Inkling (lens; challenge running), toy (probes) | Use coda and tuned lenses, which work, not the logit lens, which does not |
| Toy model with ground truth (Phase 1) | Pointer chasing: yes. Parity cycle: yes, one input | Small looped transformers | Reuse the task; add sampled loop counts, the dynamics battery and threshold setting |
| Inducing memory (Phase 5) | The shipped model already has a gated carry | Inkling | Reframe Phase 5 around what the existing gate does before adding anything |
