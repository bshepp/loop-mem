# Prior analyses of Huginn: 2507.02199 (Lu et al.) and 2609.19934 (Ha Van Dau et al.)

Read date 2026-11-24. Method: both papers' arXiv HTML pages were downloaded with curl, converted to plain text and read. Locations are the HTML text copies at
a session scratch directory (not part of the repository). No downloaded file was executed. A first WebFetch pass produced small-model summaries with errors, so everything below was re-checked against the full text. Quotes are verbatim from the HTML text.

Convention: [inference] marks my own reasoning. NOT FOUND means the source does not say.

---

# PAPER 1: arXiv 2507.02199, "Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer"

## 1. Bibliographic
- Authors: Wenquan Lu, Yuechuan Yang, Kyle Lee, Yanshu Li (Brown University); Enqi Liu (Harvard University).
- Version read: arXiv:2507.02199v2 [cs.CL], 28 Sep 2025 (HTML at https://arxiv.org/html/2507.02199).
- Paper licence: arXiv.org perpetual non-exclusive licence.
- Venue: per the repo description, COLM 2025, 1st Workshop on the Application of LLM Explainability to Reasoning and Planning.
- Code: https://github.com/wenquanlu/huginn-latent-cot. Branch `master`, 23 stars, last push 2026-08-19.
  - The GitHub API reports no licence (`licenseInfo: null`, `/license` returns 404). There is no LICENSE file in the listing, so the code is all-rights-reserved by default [inference].
  - Files: `logit_lens_exp.py`, `coda_lens_exp.py`, `logit_lens_exp_inter.py`, `coda_lens_exp_inter.py`, `filter_dataset.py`, `filtered_arithmetic_dataset.json`, `frequency_analysis_combined.py`, `rank_analysis_inter_combined.py`, `unrolled_rank_comparison.py`, `shared_store.py`, `graphs/`, `scripts/`, `cot_weights/`, `huginn-predrank/`, `huginn-trace/`.
  - `huginn-trace/` holds `raven_modeling_minimal.py`, `raven_config_minimal.py` and the config. The user must download the safetensors from HF commit `2a364bd96e3eaa831be324f7c1f9e74892e4e594` of `tomg-group-umd/huginn-0125`.

## 2. Models and setup
- Model: Huginn-3.5B, "2 Prelude blocks {P1,P2}, 4 Recurrent Blocks {R1,R2,R3,R4} and 2 Coda blocks {C1,C2}, where each block is a standard, causal self-attention block" (§2.1).
- The unrolled model has 2+4r+2 blocks. Default r=16 gives 68 blocks (§3.1: "Unless otherwise mentioned, we set recurrent steps to 16 for all experiments").
- Eq. 1, as extracted from the HTML (LaTeX flattened): s_i = e for i=0; P_i(s_{i-1}) for 1≤i≤2. For i=3, s_3 = R1(s_2, n) with n ~ N(0, σ² I_{L·d}). For 4≤i≤2+4r and i≢3 mod 4, s_i = R_{((i-3) mod 4)+1}(s_{i-1}). For i≡3 mod 4, s_i = R1(s_2, s_{i-1}). The coda blocks C1 and C2 follow.
  - So R1 receives the prelude output s_2 (input injection) concatenated with the previous R4 output.
  - The initial state is random normal noise. σ is NOT FOUND. The paper does not discuss the effect of the random initial state.
- Checkpoint and hardware:
  - The paper does not name the checkpoint for the lens experiments.
  - The repo scripts load `tomg-group-umd/huginn-0125` at revision `2a364bd96e3eaa831be324f7c1f9e74892e4e594`, bf16, on cuda:0.
  - The GSM8K runs use `tomg-group-umd/huginn_swa_100_10_avg_0.9_merge` (README command with `mean_recurrence=128`).
  - Repo code calls `set_seed(42)` before each generation, using greedy decoding (`do_sample=False`) and `use_cache=True`. The paper does not mention seeds or the KV cache.
- Lens definitions (§2.2), both applied to the last token position z_i[−1]:
  - Logit lens: "for each hidden state s_i, we first apply RMS normalization, followed by projection through the unembedding matrix W_U ... z_i = RMSNorm(s_i) W_U".
  - Coda lens: "z_i = RMSNorm(C(RMSNorm(s_i))) W_U". C = {C1, C2}, the two coda blocks. "we apply normalization both before and after the coda module".
  - Repo detail: the logit lens uses `model.transformer.ln_f(hidden)` followed by `model.lm_head`. The `ln_f` is the model's final norm.
- Where decoding is done: "For each block's output" (Fig. 1 caption), i.e. every unrolled block (P1, P2, then R1..R4 for each of r steps). Repo hooks:
  - Hooks sit on `prelude[0]`, `prelude[1]`, `core_block[0..3]` outputs, `coda[0]` and `coda[1]`.
  - Fig. 2 includes the two prelude positions ("Note the first two ranks in each graph are from the prelude"). C1 and C2 outputs are captured in code. The paper's plots cover prelude + recurrent blocks.
  - Not every layer inside a block is decoded. The granularity is the block (one transformer layer each, 4 per recurrence step).
- Tasks and prompts:
  - Arithmetic: GPT-3 synthetic arithmetic, one-digit composite ("1dc", three 1-digit numbers). Repo loads `EleutherAI/arithmetic`, `arithmetic_1dc`, validation split. Example: "Question: What is (9 + 8) * 2? Answer: 34". The dataset has 2k questions, and Huginn "only achieves an accuracy of 0.19" on it.
  - GSM8K, 8-shot with Huginn's original lm_eval setup.
  - Suppressed CoT, "using system message and four in-context examples". System message: "You are a concise and helpful assistant. Always return only the final answer straightway."
  - 4-shot prompt for §3.2 (App. A.2): (9 + 8) * 2 → 34; (4 - 7) - 3 → -6; (1 - 5) - 6 → -10; (1 - 9) * 5 → -40.
  - 4-shot prompt for §3.3: (5 + 1) + 1 → 7; (2 + 5) - 1 → 6; (6 - 4) + 5 → 7; (2 + 4) - 1 → 5. These constrain answers to single digits.
  - 8-shot GSM8K prompt: standard 8 exemplars with bare numeric answers (6, 5, 39, 8, 9, 29, 33, 8).

## 3. Experiments and results
### 3.1 Block-wise interpretability discontinuities (§3.2, Figs. 2 and 3)
- Method: first 100 arithmetic questions, one forward pass each at r=16. Record the average rank (log-scale axis) of the final predicted token under each lens, for every unrolled block. Also compute the proportion of top-5 decoded tokens that are "valid signed-integer prefixes (e.g., '5', '-', '2')".
- Results (text only, no numeric tables):
  - Ranks "exhibit large-magnitude, periodic oscillations".
  - Logit lens: "consistent upward spikes at the R4 layer, while most other layers exhibit low decoded ranks". The coda lens is the reverse: "downward spikes consistently occur at R4 layer, with high decoded ranks concentrated in the other layers".
  - Numeric-prefix share: logit lens, "a large proportion of top decoded tokens from blocks {R1,R2,R3} ... are signed numeric prefixes, while almost none from R4". Coda lens, "nearly 100% of tokens decoded from R4 are signed numeric prefixes, while {R1,R2} yield virtually none".
  - Same R4 state, logit lens: {"inc","unity","friendships","igne","impulse"}. Coda lens: {"6","5","1","7","2"}.
  - R1 under coda lens: {"answer","answers","tru","clarification","spa"}. R1 under logit lens: {"5","3","1"," answer","None"}.
  - Appendix Tables 2–7 give top-5 tokens at recurrent steps 1, 8 and 16 for R1–R4, three examples each.
  - Authors' explanation (hypothesis, not tested): "its output can serve a dual role: feeding into both the next recurrent cycle via R1 and the coda C1".
- Concrete answer on "probing inconsistencies": logit lens works (numeric tokens) at R1–R3 and fails at R4. Coda lens works at R4 and, in later steps, partly at R3 (Table 7 shows numerics at R3 step 16), and fails at R1–R2 (it gives "answer"-type tokens).

### 3.2 Intermediate vs final token rank (§3.3, Fig. 4, App. A.1)
- Filter: from 2k questions keep 67 where the model answers correctly, the final and intermediate results are single tokens, and the final differs from the intermediate. Example: 2*3+1, intermediate 6, final 7. Done by `filter_dataset.py`.
- Track the rank of the final token, the intermediate token and the baseline token "the" across recurrent steps.
- To avoid oscillation, the plotted blocks are "R3 outputs for logit lens, and R4 outputs for coda lens". Appendix Figs. 5 and 6 show the other blocks.
- Result: "such phase separation is not observed ... the ranks of both the final and intermediate tokens descend quickly in early recurrent steps, with the final token consistently maintaining a lower rank than the intermediate token". Also "an interesting rank reversal between final and intermediate tokens at around step 6 is observed for most examples ... We leave a deeper investigation ... to future work".
- No numeric rank values are given in the text. The number of steps on the x-axis is NOT FOUND in the text.

### 3.3 GSM8K accuracy vs recurrence (§3.4, Table 1; strict/flexible exact match)
| Setting | Steps | Acc |
|---|---|---|
| Huginn, explicit CoT | 64 | 24.87 / 38.13 |
| w/o CoT | 4 | 3.11 / 3.11 |
| w/o CoT | 8 | 4.47 / 4.47 |
| w/o CoT | 16 | 4.78 / 4.78 |
| w/o CoT | 32 | 4.93 / 4.93 |
| w/o CoT | 64 | 4.70 / 4.70 |
| w/o CoT | 128 | 4.93 / 4.93 |
| w/o CoT | 256 | 4.62 / 4.62 |

- The caption says "monotonic increase ... from 4 to 32". Text: "only modest gains in accuracy (from 3.11 to 4.93), and performance plateaus thereafter". The 64 and 256 values dip slightly, so beyond 32 it is flat with noise.
- Sample size and seeds for GSM8K: NOT FOUND (GSM8K test set is 1319 problems [inference]).
- Linear probes (trained classifiers): NONE. Only lens decoding. The conclusion names activation patching as future work.

## 4. Claim checks (verbatim)
Brief summary under test: "negative probing result on Huginn; logit lens vs coda lens". Overall: SUPPORTED, with caveats. The paper's negative result is limited to rank-trajectory and lens evidence, and it explicitly does not rule out latent CoT.

Supporting:
- "Token rank trajectory analysis provides little evidence for latent CoT reasoning." (§1, contribution 2)
- "we find no clear temporal separation or structured latent reasoning pathway across recurrence steps, contrary to what latent CoT would predict." (§1)
- "These discoveries suggest that the interpretability of intermediate states in Huginn, when probed using logit and coda lens, varies dramatically depending on the block index and decoding method." (§3.2)

Contradicting or qualifying:
- "However, our results do not definitively rule out the presence of latent CoT. If it exists, it may be more subtle or distributed than our employed tools can detect." (§4)
- "an interesting rank reversal between final and intermediate tokens at around step 6 is observed for most examples. This could potentially indicate the model is re-evaluating the final outcome based on intermediate results." (§3.3)
- The contribution title is "probing inconsistencies", not "no information". Intermediate and final tokens do become decodable (ranks "descend quickly").
- No linear probes, so "negative probing result" is narrowly about the lenses.

## 5. Overlap with E1–E10
| E | Status | Detail |
|---|---|---|
| E1 | PARTIAL | Per-block lens decoding (logit and coda) at every block across 16 steps on Huginn-3.5B. Metrics are rank of the final token and numeric-prefix share only. NOT done: step size, cosines, norm, KL, recurrence cos, trajectory classification. Their "coda lens" matches the brief's coda lens, applied to every block output. |
| E2, E3 | NOT DONE | |
| E4 | PARTIAL | Only GSM8K accuracy to 256 steps without CoT, plateau at ~4.6–4.9%. No trajectory metrics beyond r=16. |
| E5, E6, E7, E8 | NOT DONE | Huginn is dense, so there is no MoE. |
| E9 | PARTIAL | Intermediate-result token rank under lens at R3/R4, 67 filtered arithmetic questions. Negative or ambiguous. No trained probes, no two-hop or pointer tasks. |
| E10 | NOT DONE | |

## 6. Reusable methods, code and caveats
- Reusable: the lens definitions (including the R4 dual-role observation and the coda-lens requirement of normalising before and after C), the arithmetic filter and prompts, and the hook-based capture of `core_block[0..3]` outputs. Eq. 1 documents how R1 receives the prelude output.
- Caveats reported or visible:
  - Lens choice matters per block. Logit lens is uninterpretable at R4 and coda lens at R1/R2, so lens applicability must be assessed per layer.
  - Random initial state is part of the model (Eq. 1). The repo fixes seed 42 at every run. The paper does not study seed sensitivity.
  - KV cache: the repo uses `use_cache=True` in generate. The paper is silent on KV-cache mode effects.
  - Sample sizes are small (100 and 67 questions). Huginn's baseline accuracy on the task is only 0.19.
  - Editorial inconsistencies in the HTML:
    - Several figure references say "fig. 3" where Fig. 2 is meant.
    - The Appendix Tables 5–7 column header is "Top-5 Logit Lens Decoded Tokens" although they show coda lens (labelled in captions).
    - Fig. 5 and 6 captions list different block subsets (logit lens: R1, R2, R4; coda lens: R1, R2, R3).
  - Blocks are indexed in the unrolled view, so mapping to "layer index inside the loop body" needs care: R1..R4 = the four layers of the recurrent core, in order.
  - The GSM8K checkpoint differs from the lens checkpoint.
- For the project, the paper's R4 finding is a prediction for E1: the last layer of the loop body, whose output feeds both the next pass and the coda, has a different decoded semantics than the earlier layers [inference]. Mapped to Inkling, the analogue is the last layer of the looped middle segment.

## 7. Provenance
- Read in full: the HTML text of v2 (main text, App. A.1–A.3, all tables). Figures are images and were not inspected, so values only visible in plots (rank magnitudes, step axis ranges) are NOT FOUND.
- Repo: README, file listing, and the first ~90 lines of `logit_lens_exp.py`, `coda_lens_exp.py` and `shared_store.py`. Remaining scripts were not read.
- No PDF was needed.

---

# PAPER 2: arXiv 2609.19934, "Beyond Depth Truncation: Controlled Evaluation of Depth Utilization in Recursive Language Models"

## 1. Bibliographic
- Authors: Ha Van Dau (Blaze AI), Thanh Tung Khuat (NuverxAI), Nguyen Thanh Dung (HCMUT).
- Version read: arXiv:2609.19934v1 [cs.AI], 17 Sep 2026 (HTML https://arxiv.org/html/2609.19934). Licence: CC BY 4.0.
- Code and data: "Our evaluation toolkit is made publicly available with this paper." No URL appears anywhere in the HTML (checked all links). Reproducibility section names scripts `exp_depth_ablation.py` (§5), `exp_depth_ablation_hf.py` (§6), `exp_depth_huginn.py` (§7), `exp_decomposition_ci.py`, `calibration.py`; each writes a `results.json`. Appendix C gives commands, e.g. `python exp_depth_ablation_hf.py --model Qwen/Qwen2.5-Math-1.5B --n_docs 200 --fracs 0.25,0.5,0.75,0.86,0.93,1.0 --calibrate`. The Huginn command line is not shown. Sona checkpoints and the evaluation corpus: no release stated. Repository URL: NOT FOUND (I did not search further).
- Many cited works are dated 2026 (e.g. arXiv 2608.18230 Lin et al., 2608.03263 Lam-Muir, SCORE 2603.10544). I did not verify them.

## 2. Models and setup
| Model | Type and size | Loop and depth | Role |
|---|---|---|---|
| Sona (authors' own) | recurrent, 542.8M | 16 perception layers + 2 reasoning blocks × 4 iterations = 8 applications; hidden 1536, 24 heads (4 KV), FFN 4352; 32-token latent thought bank; energy-based update gate (Eq. 7); vocab 32,000 digit-level; context 2048 | primary subject (not Huginn) |
| Qwen2.5-Math-1.5B | dense, 28 layers | layer truncation, no loops | negative control |
| Qwen3-1.7B | dense, 28 layers | layer truncation | negative control |
| Huginn-0125 | recurrent; "3.5B" in §7, "3.6B" in Table 5 | "2 prefix layers, a 4-layer recurrent core, and 2 suffix layers"; trained with "mean_recurrence=32, following a Poisson–log-normal distribution" | sampled-depth comparison |

- Sona checkpoints: pretraining step 34k; downstream step 4k (SFT then preference optimisation); pretraining step 40k (decontaminated "en_math_v4", of 110,000 planned steps); post-RL (SFT + preference optimisation + 50 RLOO steps on GSM8K).
- Evaluation data: 200 held-out math problem-solution documents, 125,100 scored tokens per cell, teacher-forced NLL on the solution segment (§4). Huginn uses "the identical evaluation documents and max_len" (Table 15 caption). Huginn prompt format, tokenisation and whether its random initial state was fixed: NOT FOUND.
- Sona has two distinct reasoning blocks. Huginn has a single weight-tied core. This is why Huginn gets only partial treatment.

## 3. Experiments and results
### 3.1 Perturbation ratio (the 0.892 claim)
- Brief claim "perturbation ratio 0.892 for Huginn at 32 steps": CONFIRMED. It appears in Table 6, §8 "Perturbation Response". Verbatim table row: "Huginn-0125 | Recurrent, 32 steps | 0.892 | 95%" (columns: Model, Type, Per-Iteration Noise Ratio, Participation Ratio).
- Table 6 in full (per-iteration noise ratio / participation ratio):
  - Qwen2.5-Math-1.5B 1.011 / 90%
  - Sona +1,000 sampled steps 1.053 / 69%
  - Sona pretraining 40k 1.067 / 78%
  - Sona +1,000 fixed steps 1.069 / 76%
  - Qwen3-1.7B 1.060 / 90%
  - Huginn-0125 0.892 / 95%
- Table caption: "A ratio below 1 indicates perturbation attenuation and contraction towards a fixed point; above 1 indicates perturbation amplification. The first four configurations expand perturbations at comparable rates, irrespective of recurrent or dense architecture. Huginn is the sole exception. Evaluated on 100 documents for Sona, 40–60 for Huginn and dense transformers."
- Full definition text (§8): "We inject Gaussian noise with norm matching 10% of state norm into an intermediate application, tracking ‖δ(g)‖/‖δ(0)‖ across subsequent applications. This represents the sole metric among the three directly comparable between recurrent and dense models, as it is scale-invariant".
- What the paper specifies:
  - Gaussian noise, scaled to 10% of the state norm.
  - Injected at "an intermediate application".
  - Quantity: ‖δ(g)‖/‖δ(0)‖ tracked over subsequent applications.
  - Reported as "Per-Iteration Noise Ratio".
  - 40–60 documents for Huginn.
- NOT FOUND:
  - The norm type (presumably L2 [inference]).
  - Which state: the full hidden state over all positions, or the last token only.
  - Which application index. For Huginn, the "32 steps" label suggests a 32-step run, but the injection step is unstated.
  - How many passes after injection the ratio is measured.
  - How "per-iteration" is derived from the ratio. A geometric-mean or (final/initial)^(1/n) reading is [inference]; the Qwen3 remark "compounding perturbations over 80× across 28 layers" is inconsistent with 1.060^28 ≈ 5.1 [inference, my arithmetic], so the aggregation is unclear.
  - Whether perturbed and clean runs share the random initial state or noise draw.
  - The number of trials per document and the precise prompts (presumably the same 200-doc math set subset [inference]).
  - Whether the input-injection stream was held fixed.
  - What the "Participation Ratio" column means for Huginn: it is a participation ratio of the SVD of stacked normalised updates (§8 definition: (Σσ)²/Σσ²), reported as a percentage of the maximum, probably = PR/number of iterations [inference].
- Related Huginn statements:
  - "Fig. 5(a): In Huginn, update norms decay exponentially from 0.92 to 0.019; in Sona, they do not attenuate."
  - "beyond iteration 16, update magnitudes fall below 0.03."
  - "Huginn learned a contraction mapping while the remaining four configurations did not, and we cannot attribute this dynamical property to the depth schedule."
  - "Potential explanatory factors include model scale ..., pretraining token volume, or recurrent core architecture."
- Caveat: Table 6 labels Huginn "32 steps" while the depth sweep runs to r=32 (Table 15). The "norm ... 0.92 → 0.019" is plotted (Fig. 5a) as update norm, presumably relative [inference].

### 3.2 Relative update magnitude
- Definition (§8): "relative update magnitude ‖x(g)−x(g−1)‖/‖x(g−1)‖". Argued to be the proper metric over the gate value γ.
- Sona numbers (8 applications): "0.26, 0.35, 0.40, 0.33, 0.29, 0.39, 0.52, 0.41" (non-monotonic). Gate values γ rise 0.34 to 0.70.
- Huginn: only endpoints from Fig. 5a (0.92 → 0.019) and "<0.03 beyond iteration 16". Per-step table: NOT FOUND. Which state (hidden state at the loop boundary, all positions or last token) and norm: NOT FOUND.
- Also for Sona: participation ratio of stacked normalised updates 6.24 of max 8 (78%); "cos(Δx(g),Δx(1)) drops from 0.55 to 0.06 by the fourth iteration" (so updates are non-redundant). Not reported for Huginn beyond the 95% in Table 6.

### 3.3 Huginn depth sweep (§7, App. Table 15; n=200 documents)
| r | NLL | Calibrated NLL | T | next-token acc |
|---|---|---|---|---|
| 1 | 2.9942 | 2.9003 | 0.98 | 36.20% |
| 2 | 2.2485 | 2.1420 | 0.99 | 48.97% |
| 3 | 1.8425 | 1.7100 | 0.94 | 56.38% |
| 4 | 1.5897 | 1.4665 | 0.95 | 61.29% |
| 6 | 1.3479 | 1.2414 | 0.96 | 66.56% |
| 8 | 1.2376 | 1.1243 | 0.96 | 69.01% |
| 12 | 1.1678 | 1.0605 | 0.95 | 70.56% |
| 16 | 1.1546 | 1.0440 | 0.96 | 70.98% |
| 24 | 1.1527 | 1.0470 | 0.96 | 70.96% |
| 32 | 1.1528 | 1.0477 | 0.96 | 70.96% |

(The column headers were lost in the HTML flattening; I assigned them from the caption and the row layout. T range 0.94–0.99, drift amplitude 0.045.)
- Text claims: "Fitted temperature remains tightly bounded in [0.94,0.99] across a 32× depth range (drift amplitude 0.045), and recalibration accounts for merely −0.6% of the 1.84 nat depth gap." Check: 2.9942 − 1.1528 = 1.8414, consistent.
- "Huginn's performance saturates around r≈16 (1.2899→1.2888 from r=16 to r=32, Δ=0.0009 nats)". INCONSISTENT with Table 15 (1.1546 → 1.1528, Δ=0.0018). The 0.0018 figure is the one used in §8 ("truncating Huginn to half-depth incurs merely 0.0018 nats"). Flag as an internal inconsistency: 1.2899/1.2888 may come from a different run.
- "a substantial, monotonic, unconfounded depth effect of 1.83 nats" (vs 1.84 above).
- Weight tying: "Huginn's recurrent core consists of a single weight-tied block; hence, unrolling it for k iterations is repeating it". Repeat decomposition formally undefined, composition (C4) undefined; only calibration transfers.

### 3.4 Depth Control Protocol (DCP) and results (Sona)
- Notation: N = n_b·n_i applications; prefix(k) keeps first k; global iteration index g_idx = b·n_i + t is preserved (condition C2).
- Controls (§3.1):
  - Repeat (linchpin): "Execute the first k distinct applications, then repeat the k-th application until completing N total block applications".
  - Suffix: "Execute the final k applications rather than the initial ones".
  - Temperature calibration: refit one logit temperature T per depth on held-out data (L-BFGS, strong-Wolfe, on log T, resolution <1e-3).
  - Negative control: apply the same interventions to layer truncation of dense Qwen models (prefix, repeat of the k-th layer, calibration).
  - Controlled training intervention: depth-sampled continued training vs fixed-depth control.
- Single distinct iteration (repeat k=1): the first application runs once, then that same block is re-applied until 8 applications. Implementation details NOT FOUND. C2 says the original g_idx is preserved, so the repeated step presumably uses g_idx of iteration k [inference].
- Decomposition (Eqs. 1–4): Δapply = Q_prefix(1) − Q_repeat(1); Δdistinct = Q_repeat(1) − Q_repeat(n_i); Δcompose = Q_repeat(n_i) − Q_repeat(N); Δcalib = Δnaive − (Q^T_prefix(1) − Q^T_prefix(N)). Calibration overlaps and is not summed.
- Naive gap 1.4251 nats (downstream 4k). Prefix k=1 2.6426 vs repeat k=1 1.9595; repeat k=4 1.9987; k=8 1.2173.
- Shares (95% bootstrap, 5,000 resamples, n=200):

| Component | downstream step 4,000 | pretraining step 40,000 |
|---|---|---|
| Block applications | 47.9% [46.6, 49.3] | 42.3% [40.8, 43.9] |
| Distinct depth | −2.8% [−3.2, −2.4] | +0.5% [+0.4, +0.6] |
| Inter-block composition | 54.8% [53.3, 56.3] | 57.1% [55.6, 58.7] |
| Calibration (overlaps) | 25.6% [24.5, 26.6] | 32.4% [30.8, 33.8] |
| Naive gap | 1.4251 nats | 1.4808 nats |

- Other Sona results:
  - Post-RL: 39.2% applications, 60.9% composition, −0.14% distinct. Repeat NLL for 1/2/4 distinct iterations: 2.4266 / 2.4270 / 2.4288.
  - Pretraining 40k repeat NLL 2.2930 / 2.2931 / 2.2851. Prefix k=1 2.9202 vs repeat k=1 2.2930. Prefix NLL 2.9202 → 2.6338 → 2.3937 → 1.4390.
  - Suffix is non-monotonic: second block alone ×4 gives 2.3579, worse than ×2 at 1.9376 and than the first block ×4 at 2.1178. Fitted T: 1.45 at k=1 down to 0.91 at k=8.
  - Calibration is a step function: T is flat at 1.38–1.63 at all truncated depths and drops to ≈1.00 only at the trained depth (§9.1).
  - Out-of-domain FineWeb slice: calibration share 41.4% (vs 29.9% on math, same checkpoint) (§9.2).
  - Linear probe on Sona latent thought bank (valid vs corrupted answer, cross-validated): AUC 0.549 → 0.525 (pretraining) and 0.548 → 0.535 (fine-tuning) from iteration 0 to 7, near chance (§5.6). Explained as architectural: the thought bank cannot attend to text.
  - Dynamics: Sona's update-gate schedule is "non-degenerate" but gate γ does not track update size.
- Dense negative controls (Table 4): naive gap Sona 1.4253, Qwen2.5-Math 9.7853, Qwen3-1.7B 12.4609. Application-count share +47.9% / −35.9% / −39.9%. Calibration share +25.6% / +3.3% / +14.5%. Internal inconsistency: the §6 text gives "−31.7% ... −21.2%" for application share and "16.5%" and "28.9%" calibration shares (Qwen2.5-Math general text and Qwen3), and the intro gives 16.5%. The paper says a "preliminary" run lacked recalibration. Table 4 is later. Sanity check: manual unrolling at k=L reproduces the reference forward pass (max logit divergence 0, 100% argmax agreement).
- Calibration cross-model table (Table 5, "Temperature Range" / "Calibration Share"): Sona 0.91–1.48 / 25.6%; Qwen3-1.7B 1.45–2.83 / 14.5%; Qwen2.5-Math-1.5B 1.12–1.42 / 3.3%; Huginn-0125 0.94–0.99 / −0.6%.
- Training intervention (§9.3, Table 7; 1,000 continued steps from the same checkpoint, same data, seeds and LR): baseline calibration share 29.9%, T drift 0.453; fixed-depth control 27.3%; per-block sampling (v1) 34.0%; prefix-length sampling k~U{1..8} (v2) 5.1%, T drift 0.040, raw gap 1.3955 → 0.1224 nats, full-depth NLL at k=8 worsens 1.4421 → 1.5797. Single seed, single model.
- Benchmark with known ground truth (§10; Tables 8 and 9): three Sona branches trained from scratch with depth schedules fixed 8 (A), U{1..8} (B), U{5..8} (C). Pre-registered threshold 5% calibration share. At step 6,000: A 23.5%, B −3.7%, C 11.8%. All 12 CIs exclude zero.
- Applicability conditions: C1 weight sharing, C2 loop-index preservation, C3 no early exit, C4 at least two distinct blocks, C5 likelihood-type low-variance metric. Limits 1–5 (confounded paths meaningless, composition mixed, calibration a lower bound, scope of negative control, sufficiency not necessity).

## 4. Claim checks (verbatim)
- Brief: "perturbation ratio 0.892 for Huginn at 32 steps". CONFIRMED. Table 6 row "Huginn-0125 | Recurrent, 32 steps | 0.892 | 95%". Caption: "A ratio below 1 indicates perturbation attenuation and contraction towards a fixed point; above 1 indicates perturbation amplification." The number is also in Fig. 5(b) ("Only Huginn lies below the unity threshold.").
- Brief: "relative update magnitude metric". CONFIRMED as a defined metric: "The proper metric is relative update magnitude ‖x(g)−x(g−1)‖/‖x(g−1)‖, which on the fixed-depth recurrent model is non-monotonic: 0.26, 0.35, 0.40, 0.33, 0.29, 0.39, 0.52, 0.41." These per-step numbers are Sona's, not Huginn's. For Huginn only: "update norms decay exponentially from 0.92 to 0.019".
- Caveat on the 0.892 ratio: "Evaluated on 100 documents for Sona, 40–60 for Huginn and dense transformers." No confidence interval or per-document spread is given for 0.892.
- Intro claim: "Only Huginn-0125 functions as a contraction mapping, explaining its empirical resilience; the remaining four configurations, including both dense transformers, amplify perturbations at comparable rates." (§1)
- Authors' own limit: "These five configurations differ simultaneously across parameter scale, tokenizers, pretraining corpora, and optimization recipes; hence, cross-model comparisons remain observational." (§8)

## 5. Overlap with E1–E10
| E | Status | Detail |
|---|---|---|
| E1 | PARTIAL | Relative update magnitude (same formula as the brief's relative step size) for Huginn only as endpoints and a tail statement, per-step values in Fig. 5a only. Sona gets full per-step values plus cos of update vs first update. No cosine between consecutive states, no norm, no KL, no lens decoding, no trajectory classification. |
| E2 | DONE, but under-specified | Perturbation ratio on Huginn (0.892, 40–60 docs, 10% Gaussian). Injection point, norm, aggregation and number of passes are not stated, so reproducing exactly is not possible. Comparable numbers exist for two dense models and three Sona variants. |
| E3 | NOT DONE | Contraction is inferred from the scalar ratio only. No Jacobian, no eigenvalues. |
| E4 | PARTIAL | Huginn r=1..32 NLL, calibrated NLL, T and accuracy (Table 15). No loop counts beyond 32. Update norm tail to 32. No accuracy or trajectory-class sweep beyond the trained mean. |
| E5 | NOT DONE | |
| E6 | NOT DONE | No MoE. |
| E7 | NOT DONE | The repeat control is a related "does distinct computation matter" intervention, but not a subspace test. |
| E8 | NOT DONE | |
| E9 | NOT DONE for content | A linear probe exists, but on Sona and for answer validity (AUC near chance). Not intermediate values. |
| E10 | NOT DONE | Sona trained from scratch (§10) is a ground-truth training-schedule benchmark, not a toy task with known intermediates. |

## 6. Reusable methods, code and caveats
- Reusable:
  - The relative update magnitude and Gaussian 10%-of-norm perturbation protocols (E1, E2).
  - The Repeat control (hold application count fixed, vary distinct computation). For a looped Inkling with 3 passes over the same 12 layers, repeat-k is formally defined (weights shared), but C4 (≥2 distinct blocks) is satisfied only if the middle 12 layers are treated as multiple distinct blocks [inference].
  - Temperature calibration with L-BFGS on log T.
  - Paired document bootstrap.
  - The step-function signature of calibration at the trained depth.
- Caveats from the authors:
  - Huginn's distinct-depth test is formally undefined (single weight-tied block).
  - Huginn differs from Sona in scale, tokenizer and corpus. The comparison is observational.
  - Huginn parameter count is given as 3.5B (§7) and 3.6B (Table 5).
  - Paper-internal inconsistencies (Huginn 1.2899/1.2888 vs Table 15; dense application share −31.7/−21.2 vs −35.9/−39.9; "80×" vs 1.060^28). Treat 0.892 as one value from an incompletely specified protocol.
  - NLL is measured on math documents. Huginn's random initial state, seeds, KV-cache mode and prompt formatting are NOT FOUND, as are numeric update magnitudes by step and the injected perturbation position.
  - Bootstrap CIs capture document variance only. Checkpoint-to-checkpoint variation was 3.3 percentage points, over 20× the CI width.
  - The authors disclose they initially built a confounded path that "appeared deceptively plausible" (Limit 1, Table 1).
- Not measured on Huginn: any lens decoding, any probing, any convergence class.
- Code is not linked, so the Huginn perturbation script `exp_depth_huginn.py` cannot be inspected.

## 7. Provenance
- Read: the full HTML text (1,450 lines), including the abstract, §1–§13, the reproducibility section, Appendix A, B Tables 10, 11, 15 and 16, and the Appendix C commands. Skimmed or not read in detail: the reference list tail (lines 1119–1140), Appendix Tables 12, 13 and 14 (only their captions were seen), and Figures (images, not viewed).
- Not accessed: a code repository (none linked), PDF.
- The first WebFetch summary was wrong on several points: it said Huginn has "22 prefix layers", read the table cell as "3232 steps", and reported Table 1 inconsistently. All figures above come from the full text instead.
