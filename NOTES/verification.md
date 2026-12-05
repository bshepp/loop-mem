# Verification of LOOPMEM.md section 3

> **Status on 2026-12-05.** Written on 2026-11-24, with dated additions of 2026-11-25 and 2026-11-29, and kept
> as written. One item it lists as still unconfirmed by running has since been confirmed: this project's loader
> against stock transformers at full size (`NOTES/decisions.md`, D30; first-light note for Inkling). The
> per-pass KV caches are still checked only as "cached generation agrees with an uncached forward".

Session of 2026-11-24 (night of 24/25 Nov). Every `[secondary]`, `[excerpt]` and `[unverified]` item in
section 3 of the brief was checked against a primary source. Status values:

- **CONFIRMED** — primary source says the same thing.
- **CORRECTED** — primary source says something different; the corrected fact is given.
- **QUALIFIED** — true as far as it goes, but a detail that matters for this project is missing or imprecise.
- **NOT VERIFIABLE** — no primary source can settle it.

Provenance key: **[read]** = I read the primary source myself this session (file and pinned revision given);
**[digest]** = taken from a reader agent's full-text digest in `NOTES/research_notes/`, not independently re-read by me.
Digest items that the plan leans on are listed under "Still to spot-check" at the end.

## Pinned revisions

| Artifact | Identifier | Revision |
|---|---|---|
| Inkling 2 Mini weights | `thinkingmachines/Inkling-2-Mini` | `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (repo last modified 2026-11-24T18:23Z) |
| Variable-loop research weights | `thinkingmachines/TML-d24-varloop-research` | `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d` (last modified 2026-11-24T19:16Z) |
| Inkling loop implementation | `huggingface/transformers`, `src/transformers/models/inkling2_loop/` | tag `v5.24.1` (tag object `4f1aa904d924ba2deb090185ba5a6c0cf550e56e`) |
| Huginn weights and code | `tomg-group-umd/huginn-0125` | `bb6621b65e90b6a4b9b29ef88dc83866d450470c` (last modified 2025-07-29) |

Both Thinking Machines repos were modified on the day of this session, so the pins matter. What changed in those
commits has not been examined.

## Inkling 2 Mini

| # | Claim in brief | Tag | Status | What the primary source says |
|---|---|---|---|---|
| I1 | Released 2026-11-20, Apache 2.0, weights on Hugging Face; repo id unknown | secondary | **CONFIRMED** | Repo is `thinkingmachines/Inkling-2-Mini`, not gated. Model card: "Date of release: November 20, 2026", "License: Apache 2.0", plus a separate Model Acceptable Use Policy link. [read: model card README at pinned revision; HF API] |
| I2 | 24 layers; first 6 run once, middle 12 run three times with shared weights, last 6 run once | secondary | **CONFIRMED, but the loop is not a residual-stream loop** | `config.json`: `num_hidden_layers: 24`, `loop_config: {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false}`. Model card: "The middle 12 layers run three times with shared weights, giving 48 layer applications per token". The important detail the press coverage omits: every pass *restarts* from the output of the first six layers, and passes 2 and 3 receive a gated "message" computed from the previous pass's two block outputs. See `architecture_inkling.md`. [read: config, `modeling_inkling2_loop.py` in full, TM announcement, Goodfire appendix] |
| I3 | Mixture-of-experts; 26.4B total, 3.4B active, about 20 GB | secondary | **QUALIFIED** | 128 experts per layer, 8 per token (`n_routed_experts: 128`, `num_experts_per_tok: 8`, no shared experts). Model card: "26.4B, 3.4B active ... each extra pass through the looped layers adds about 1.0B effective active parameters ... 5.4B effective active parameters per token." HF metadata total: 26,388,646,440 elements. The ~20 GB (18.80 GiB on the Hub) is the checkpoint **in its native mixed NVFP4/MXFP8 precision**; there is no higher-precision release (see I6). Loaded through `transformers` it is de-quantised to bf16 and occupies about 53 GB. [read] |
| I4 | The lab has an internal variable-loop research model; not known to be released | secondary | **CORRECTED** | It is public: `thinkingmachines/TML-d24-varloop-research`, Apache 2.0, released 2026-11-20, same architecture and parameter count, open weights only (no API). Card: "the number of loops in this model can be chosen at inference time", "trained with 1 to 5 passes through the looped layers, sampled in a 1:2:6:2:1 ratio, and it was then post-trained with 3 passes", and "may behave unpredictably at pass counts other than 3". It shares pretraining and the first stage of midtraining with Inkling 2 Mini; later stages differ, and TM cautions against comparing the two directly. [read: model card at pinned revision] |
| I5 | Goodfire published early interpretability work: later loops read more from the third block than the second, and the third block tends to read its own previous-loop output; URL `goodfire.com/research/interpreting-inkling-2-mini` | secondary / unverified | **CONFIRMED** | URL resolves (published 2026-11-20; Lee, Krishnamurthy, Merullo, Balsam, Lubana). "Regarding cross-loop attention, later loops tend to attend to Block 3 over Block 2. This is especially prominent in Block 3, where it almost always attends to itself from its previous loop". The write-up also reports a single outlier coordinate (index 2027) that spikes positive at the end of loops 1 and 2 and negative at the end of loop 3 — see `prior_art.md`. [read: full page text] |
| I6 | (ground rule, section 4) "Full-precision weights only" | — | **NEEDS RESTATING** | No full-precision checkpoint exists. TM announcement: "Inkling 2 Mini's weights are deployed in the same numeric precision they were trained on — 20 layers in NVFP4 and 4 in MXFP8 — so there is no conversion loss from quantization." Varloop card: "this checkpoint is its native precision and needs no further quantization." HF metadata: 20,384,317,440 elements stored as 4-bit NVFP4 (expert weights of layers 0–19), 4,076,863,488 as FP8 E4M3 (expert weights of layers 20–23), 1,927,217,664 as BF16 (everything else). The official checkpoint therefore satisfies the rule's intent; GGUF, MLX and other community re-quantisations do not. See decision D3. [read: announcement, both cards, HF API, `Inkling2LoopDequantizeExperts` in transformers] |
| I7 | (not a claim in the brief) Testing past the shipped loop count: what the public record shows | — | recorded for reference | Capability was tested beyond three passes, on the variable-loop model only: benchmark scores at 1–5 passes (varloop model card, full table) and no-CoT results at 10 passes (announcement: "the model was never trained with more than five passes, and yet running it with ten does not significantly degrade its performance"; N-Hop Lookup "improving out to ten loops"). Nothing published by TM or Goodfire examines whether the *state* converges, cycles or drifts across passes, and Inkling 2 Mini itself "only supports a fixed number of looping passes". [read] |

Additional verified facts not in the brief:

- Loop count is a **config value read at forward time** (`text_config.loop_num_passes`, populated from `loop_config.num_passes`; must be ≥ 1). The HF blog shows `from_pretrained(model_id, text_config={"loop_num_passes": 2})`. No code patch is needed for Phase 4. `is_varloop` is not read by transformers v5.24.1 at all. [read]
- **Each pass keeps its own KV cache** and its own short-convolution state (`cache.layers` is extended with deep copies of the loop layers' cache entries for passes 2..n; `cache_offset` selects them). A pass cannot attend to another pass's keys. The only cross-pass channel is the same-position message. [read]
- Hidden width 2304; 24 query heads, 8 KV heads, head dim 128; expert intermediate width 1152; vocabulary 200,058 (unembedding untied from embedding); context up to 1,048,576 tokens. Each six-layer block is five sliding-window layers (window 1024) and one full-attention layer. [read]
- The model is multimodal (image + text → text) and ships a three-layer multi-token-prediction draft head (`mtp.safetensors`); neither is needed for this project. A text-only class (`Inkling2LoopForCausalLM`) exists. [read]
- Training lineage: started with 384 experts per layer, pruned to the 128 most used at one point in midtraining, healed on 1T tokens distilled from a larger model, then SFT and RL (2.2T tokens). Expert layers trained in NVFP4 on all forward passes. The gate "initially blocks the entire message" and its gain grows during training. Looping the middle 12 layers beat looping the last 12 on 27 of 28 evaluations. [read: announcement]

## Huginn-0125

| # | Claim in brief | Tag | Status | What the primary source says |
|---|---|---|---|---|
| H1 | `tomg-group-umd/huginn-0125`, 3.5B parameters, Apache 2.0; paper arXiv 2502.05171; training code `github.com/seal-rg/recurrent-pretraining` | excerpt | **CONFIRMED** | Abstract: "We scale a proof-of-concept model to 3.5 billion parameters and 800 billion tokens." arXiv comment field gives both the HF id and the GitHub URL. HF card data: `license: apache-2.0`. HF safetensors metadata counts 3,911,400,096 float32 elements; the excess over 3.5B is consistent with the tied `lm_head` being stored alongside `wte` (65,536 × 5,280 = 346M) — that reading is [inferred], not checked against the file. [read: arXiv API metadata, HF API] |
| H2 | 2 prelude, 4 recurrent, 2 coda blocks; loop count set with `num_steps` on forward or `generate`; initial recurrent state is random noise | excerpt | **CONFIRMED** | `config.json`: `n_layers_in_prelude: 2`, `n_layers_in_recurrent_block: 4`, `n_layers_in_coda: 2`, `mean_recurrence: 32`. `forward(..., num_steps=...)`; `initialize_state` draws a fresh truncated normal (std √(2/5) ≈ 0.632 after embedding scaling, cut at 3σ) on every forward unless `input_states` is supplied. [read: `raven_modeling_minimal.py` in full at pinned revision] |
| H3 | Trained with a randomly sampled iteration count; model card says gains run to about 64 steps | excerpt | **CONFIRMED** | Training-mode sampler: log-normal Poisson with mean 32, σ = 0.5, backprop through the last 8 iterations. Card: "benchmarks show the model improving up to around `num_steps=64`. Beyond that, more steps generally do not hurt, but we see no further improvements." Also: "using fewer than 4 steps will result in very coarse answers." [read: code, model card] |
| H4 | Authors report trajectories that converge, orbit, or drift along a direction ("sliders") | excerpt | **CONFIRMED, qualitative only** | Supported by the paper's Fig. 12 caption and section 7. Three prompts, PCA of all tokens and steps, distance to a reference state at r = 128; no thresholds and no per-class token fractions. [digest: `huginn_paper_2502.05171.md`] |
| H5 | Needs its own KV cache class; inference code is `raven_modeling_minimal.py`; loads with `trust_remote_code=True` | excerpt | **CONFIRMED** | Card: "The model requires its own KV-cache implementation `HuginnDynamicCache`, otherwise the KV-caches of later calls to the recurrent block will overwrite the earlier ones." `auto_map` points at `raven_config_minimal.RavenConfig` and `raven_modeling_minimal.RavenForCausalLM`. Security review of both files: see `architecture_huginn.md`. [read] |
| H6 | Eight intermediate training checkpoints are published | excerpt | **CONFIRMED** | Card: "8 intermediate checkpoints of the model can be found in its collection. Additional intermediate checkpoints are available upon request while we find a place to host all ~350 of them." Repo ids `tomg-group-umd/step-000XXXXX-recurrence_full_512_0` at steps 6144, 10752, 11904, 17920, 23808, 29824, 35840, 41728, plus two non-recurrent baselines. [read: card; digest for the id list] |

## Reading list

All eleven arXiv identifiers exist and carry the titles given in the brief (arXiv API metadata, [read]). Claim checks on
the parenthetical glosses come from full-text digests unless marked.

| # | arXiv id | Gloss in brief | Status | Finding |
|---|---|---|---|---|
| R1 | 2609.01924 (Wang & Reid) | virtual-unrolling adapter for weight-tied models | **CONFIRMED; title is misleading for our purposes** | The "Jacobian lens" is a *mean* input–output Jacobian used as a readout and steering lens. No eigenvalues, no Arnoldi, no per-prompt spectrum. Its store-versus-recompute test on Huginn concludes "continuous recomputation from the injected encoding with a 2-recurrence memory, not a memory buffer". [digest] |
| R2 | 2604.11791 (Blayney et al., NeurIPS 2026) | attention patterns stabilise across recurrences; cyclic fixed points | **QUALIFIED** | "Cyclic fixed point" means each layer inside the recurrent block converges to its own fixed point, so the block retraces the same within-block cycle each recurrence. It does *not* mean a period-k orbit across recurrences; those are called "orbits" and are rare (Huginn: 0.05–0.14% of tokens). Ships an FFT-based fixed-point / orbit / slider classifier. [digest] |
| R3 | 2610.18174 (Park & Rusch) | an orbit may be functional or just a slowly decaying mode | **CONFIRMED** | Not a language-model paper (HRM, TRM and similar on Sudoku, Maze, Mini-ARC). Jacobian eigen-analysis at solved fixed points; a timing-based test separates functional from merely slow modes. [digest] |
| R4 | 2609.19934 (Dau et al.) | perturbation ratio 0.892 for Huginn at 32 steps; relative update magnitude metric | **CONFIRMED, under-specified** | Table 6: "Huginn-0125, Recurrent, 32 steps, 0.892" under "Per-Iteration Noise Ratio". The stated procedure (Gaussian noise at 10% of state norm, tracked across subsequent applications) omits the norm, positions, injection step, horizon and aggregation, so an exact replication target does not exist. The paper also contains internal inconsistencies. [digest] |
| R5 | 2610.24135 (Sesodia et al., NeurIPS 2026) | permutation traversal with ground-truth intermediates; staircase | **CONFIRMED** | 3.2M-parameter looped model (4 layers × 8 iterations) against a 25.7M untied one; MIT-licensed code, no checkpoints; loop count fixed per model, never sampled; nothing run past the trained count. [digest] |
| R6 | 2602.10097 (Kaissis et al.) | period-4 cycle on parity | **CONFIRMED, with a caveat** | cos(h_t, h_{t+4}) ≈ 0.95 on a one-block looped model — measured on a single alternating input with the input re-injected every pass, so the cycle may be input-driven rather than autonomous. [digest] |
| R7 | 2610.23036 (Huang et al.) | expert selection varies by iteration in looped MoE | **CONFIRMED — and it already ran our routing experiment** | Mean top-1 expert switch rate between adjacent iterations 49.4%; freezing iteration-1 expert identities for later iterations costs up to 11.2 points (MMLU). Single seed, their own Huginn-style MoE, no chance baseline. [digest] |
| R8 | 2507.02199 (Lu et al.) | negative probing result on Huginn; logit lens vs coda lens | **QUALIFIED** | Lens decoding and rank trajectories only, no trained probes; the paper says its results "do not definitively rule out the presence of latent CoT". [digest] |
| R9 | 2406.16254 (Stolfo et al.) | training preserves an effective null space of the unembedding | **CONFIRMED as the paper's wording, weak as evidence** | The phrasing is the paper's own, but there is no comparison with initial or random matrices. The null-space directions are read by the final normalisation's scale, so "weakly read by the unembedding" is not "unread by the output path". [digest] |
| R10 | 2310.07325 (Janiak et al.) | components erase earlier outputs; freed subspace reused | **HALF CORRECTED** | Erasure is demonstrated (one writer head, six erasing heads, 90.7% median erasure). Reuse of the freed subspace is *not* shown; it is motivation cited from earlier work. [digest] |
| R11 | 2605.30757 (Zhang) | theory | **CONFIRMED; does not apply to our models** | The separation theorem covers compressed loops with a small recurrent state. Both Inkling 2 Mini and Huginn carry state at every position, the memory-rich regime for which the paper gives no bound. [digest] |

## What in section 3 was wrong or incomplete (summary)

1. The variable-loop model is public (I4).
2. The official checkpoint is 4-bit/8-bit by construction; "full precision" has to mean "official native-precision checkpoint" (I6).
3. The brief's picture of the loop — a residual stream passed through the same layers three times — does not describe
   Inkling 2 Mini. Each pass restarts from the first block's output and reads a gated message from the previous pass (I2).
4. Not a claim of section 3, recorded for reference: TM has tested capability past three passes on the variable-loop
   model, at up to ten. Nothing published examines what the state does across passes (I7).
5. Two reading-list glosses overstate their papers (R1 title, R10 "reused"), and one (R7) describes an experiment the
   brief plans to run.

## Checked by running the model (added 2026-11-25)

The architecture statements above were first made from reading code. These have since been confirmed on the real
Inkling 2 Mini weights (`results/first_light/first_light_inkling_v1/`):

- the downloaded checkpoint's SHA-256 is `65e60f51…539d1`, matching the Hub's record for the pinned revision;
- recording hidden states yields the embedding plus 48 layer visits, in pass-by-pass order, and 48 router calls;
- everything up to the end of pass 1 is bitwise identical whether the model runs one pass or three, and the final
  logits differ: later passes do not feed back into earlier ones, and they matter;
- the loop count is changed at run time through the config value, with no code patch;
- the packed expert format is as described: every expert of one NVFP4 layer and one MXFP8 layer decodes
  bit-identically to transformers' own de-quantisation;
- Goodfire's reported statistics (I5) reproduce numerically on six unrelated prompts.

And on the real Huginn-0125 weights (`results/first_light/first_light_huginn_v1/`):

- 3,564,976,800 unique parameters, so the paper's "3.5B" stands and the larger count in the file is the tied output
  head stored twice (H1, previously an inference);
- driving the recurrence one step at a time from a supplied initial state reproduces `forward(num_steps=…)` bit for
  bit, so `num_steps` and `input_states` behave as read from the code (H2);
- the state leaving each recurrence has constant norm, as the block's final normalisation implies;
- generation through the model's own cache class works under transformers 4.53.3 (H5).

Still unconfirmed by running: per-pass KV caches (checked only as "cached generation agrees with an uncached
forward"), and agreement between this project's loader and stock transformers at full size.

## Spot-checks of digest-only numbers (2026-11-29)

The numbers later write-ups will quote were extracted a second time by a separate reader that was given the
questions but not the earlier answers (`research_notes/spot_checks_2026-11-29.md`). Both readings went through a tool
that relays page text, so this is two independent readings that agree, not a check by eye against the PDFs, and
nothing given only in a figure has been seen by either.

| Item | First digest | Second reading | Status |
|---|---|---|---|
| R4: Huginn "per-iteration noise ratio" | 0.892 at 32 steps, Table 6 | the same; dense and other looped models in that table are 1.01–1.07 | agrees |
| R4: how that ratio is measured | noise at 10% of state norm; injection step, positions, horizon, norm and aggregation not stated | the same gaps; 40–60 documents for Huginn | agrees: under-specified |
| R4: Huginn update size | below 0.03 beyond iteration 16 | the same sentence; not clear that it is the *relative* update size the paper defines | agrees, with that doubt |
| R2: non-fixed-point tokens in Huginn | 0.05–0.14% of tokens, 0.83–2.81% of examples | those are the two long-prompt conditions; the other two conditions give 0.01–0.02% of tokens and 0.45–0.76% of examples (GSM8k, 128 recurrences) | agrees; the range depends on the prompt format and is wider than first noted |
| R2: detector settings | threshold 0.05, fixed-point fraction 0.9 | the same, "set manually by visual inspection" | agrees |
| R2: spectral radius 0.24 for Huginn | of the state-mixing matrix A | reported as a Jacobian spectral radius, with the paper's own caveat that the linear analysis does not strictly apply to Huginn | **resolved from the weights (2026-11-29):** the half of Huginn's adapter matrix that multiplies the state has spectral radius 0.236 (largest singular value 0.69; no eigenvalue above 0.9); the half that multiplies the injected prelude output has 0.232 (largest singular value 2.42). So 0.24 is the linear state-mixing matrix alone, not the Jacobian of a whole recurrence, which also runs four transformer blocks and a normalisation. This project's Jacobian of the whole recurrence is a different quantity and is not expected to equal it |
| R7: expert switch rate | 49.4% top-1, no chance baseline | the same; 25 experts, top-2 routing | agrees |
| R7: frozen routing | up to −11.2 points (MMLU) | −11.2, −9.6, −8.7, −8.3, −1.5, −1.0 on six tasks; seeds not stated | agrees |
| R1: Huginn ablation counts | 17/28, 28/28, 1/28, 27/28, control 26/28 | the same | agrees |
| R1: injection swap | answer flips in all 30 configurations | the same; three prompt pairs | agrees |
| R1: conclusion | recomputation with a memory of about two recurrences | "continuous recomputation from the injected encoding with a ~2-recurrence memory, not a memory buffer" | agrees |

## Low-memory loader against stock transformers at full size (2026-11-29)

The one check that could not be made locally (D15). Stock transformers 5.24.1 loaded the pinned Inkling 2 Mini
checkpoint in float32 on a 256 GB cloud CPU machine (weights hash verified there) and ran the six first-light prompts
at the shipped three passes; the low-memory loader had produced the same quantities on the workstation
(`results/first_light/first_light_inkling_v1/reference_last_logits.json`).

| Prompt | Top-1 token | 50 largest logits in the same order | Largest difference among them |
|---|---|---|---|
| arithmetic_carry | same | yes | 8e-6 |
| two_hop | same | yes | 4e-6 |
| pointer_chase | same | yes | 7e-6 |
| prose | same | yes | 6e-6 |
| code | same | yes | 5e-6 |
| repeat_control | same | yes | 8e-6 |

Logits are about 28 at the top, so the largest difference is three parts in ten million: float32 round-off. Mean and
standard deviation of the full logit vector agree to 2e-6. `[measured]` The loader computes what the stock model
computes. Stock result: `results/cloud/inkling_stock_logits_6b0cf688.json`; script: `cloud/inkling_stock_logits.py`.

Not covered by this check: more than three passes, the research model, and the bf16 arithmetic a GPU run of the
stock model would use.

## How far the usual bf16 run is from float32 (2026-11-29)

Stock transformers in bf16 on one A100 (`results/cloud/inkling_stock_logits_gpu_6b0cff3b.json`) against stock
float32 (`results/cloud/inkling_stock_logits_6b0cf688.json`), same six prompts, three passes, last position:

| Prompt | Top-1 token | Ten largest: same set / same order | Largest logit difference among the 50 largest | KL over those 50 |
|---|---|---|---|---|
| arithmetic_carry | same | no / no | 0.30 | 1.9e-3 |
| two_hop | same | yes / no | 0.25 | 1.1e-3 |
| pointer_chase | same | no / no | 0.63 | 5.4e-3 |
| prose | same | yes / no | 0.36 | 6.4e-3 |
| code | same | yes / yes | 0.18 | 7e-5 |
| repeat_control | same | yes / yes | 0.21 | 1.1e-4 |

`[measured]` For comparison, the model card's example exit criterion for Huginn is a KL of 5e-4 between consecutive
steps: bf16 arithmetic alone moves Inkling's output distribution by more than that on four of six prompts. `[inferred]`
Consequence for Phase 3 in `decisions.md`, D32.

