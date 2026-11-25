# Notes: 2610.24135 (Inside the Loop) and 2610.23036 (Looped Models Done Right, Part I)

Date of research: 2026-11-24. Convention: quotes are verbatim from the arXiv HTML text I downloaded; "[inference]" marks my own reasoning; NOT FOUND means the source does not say.
Local copies (extracted text) were kept in a session scratch directory and are not part of the repository.

(The researcher.md format asks for Takeaway / Cited Findings / Inferences / Gaps per question. Per the assignment, the required 8-section structure is used instead; each section keeps cited findings separate from [inference] and NOT FOUND items.)

---------------------------------------------------------------------
# PAPER A: arXiv 2610.24135, "Inside the Loop" (Sesodia et al.)
---------------------------------------------------------------------

## A1. Bibliographic
- Title: Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal. Authors: Magnus Sesodia (Oxford), Juil Sock (BBC R&D), Philip Torr (Oxford), Christian Schroeder de Witt (Oxford). cs.LG. NeurIPS 2026 accepted (per arXiv abstract page); 17 pages, 12 figures. [arXiv abs](https://arxiv.org/abs/2610.24135)
- Versions: v1 16 Oct 2026; v2 16 Nov 2026 (current). I read v2 HTML in full (body, references, Appendices A-C). [HTML v2](https://arxiv.org/html/2610.24135v2)
- Paper licence: CC BY 4.0. Code licence: MIT (GitHub API `license: MIT`, LICENSE file present). Code: https://github.com/magnus-sesodia/insidetheloop (Python, last push 2026-11-04).

## A2. Models and setup
Task: directed permutation traversal ("dePo"). [Sec 3.1]
- Verbatim: "A random permutation π over N=16 nodes is sampled uniformly from the single N-cycles and presented to the model as an explicit edge list in shuffled order, followed by a query with a start node s and a hop count H whose answer is πH(s), the node H steps along the cycle." "We train and evaluate on H∈{1,…,15}, and five queries share the edge list of each prompt."
- Because the cycle closes, a query needs at most min(H, N-H) <= 8 sequential steps; internal analysis at H <= 8. A control repeats the comparison at N=32 (any H<=15 then needs H forward steps; 384-token context).
- Token format (from repo `src/datasets/pointer_chasing.py` docstring, not paper text): `"0 > 3 , 3 > 7 , 7 > 1 , ... | hop H s ? answer | hop H s' ? answer' | ..."`. Edges `src > dst`, shuffled; M=5 queries per prompt, all with same H, start nodes drawn independently; the answer follows "?" . Vocabulary 18 tokens (ten digits + eight syntax/special), so nodes 10-15 take two tokens (App. A). Ground-truth intermediates are stored in sample metadata (`intermediates` list per query) in the generator.
- Sampling/split: data generated online (fresh prompts every step; each step 120 prompts spread evenly over allowed hop lengths, left-padded to 200 tokens). No fixed train/test set: held-out evaluation = 8,000 fresh prompts (~533 per hop length) from a held-out generator seed, every 4k steps (App. A). Probe data: 5,000 fresh prompts, split by prompt 4,000 fit / 1,000 held out (Sec 3.4).
- Hop curriculum: "A hop curriculum holds H=1 for the first 7k steps and then widens the range of sampled hop lengths linearly to H≤15 by step 30k, after which every batch covers all 15 hop lengths uniformly." (Sec 3.3)

Models (Sec 3.2, App. A):
- Looped: block of L decoder layers iterated T times, written LxT; x(t) = f_theta(x(t-1) + tau_t), tau_t learnable iteration embedding; unembedding on x(T). Untied: L*T distinct layers applied once. Effective depth D_eff = L*T.
- Both: decoder-only, width d=256, 8 heads (head dim 32), pre-norm RMSNorm (eps 1e-5), SwiGLU MLP hidden 704, RoPE. "No model has input re-injection, a halting head, a prelude or a coda." Looped additionally zero-initialises attention and MLP output projections; untied keep default init.
- Grid (Fig. 3): blocks L in {2,4,8,16}, T up to 16, untied 2 to 32 layers; D_eff 2 to 32.
- Parameter counts: "3.22M for the 4×8 model against 25.72M for the untied 32-layer model" (Sec 3.2). Limitations: "at most ∼26 M parameters". Others: NOT FOUND in text (repo `python -m src.model_configs` prints them).
- Loop count: FIXED per model (each model trained at one T, no sampling). Verbatim (Sec 6): "whereas our models are each trained at one budget, to which the number of hops per iteration adapts (Figure 5)." So "adapts to its iteration budget" (abstract/Fig 1) = across separately trained models with different T, the number of hops resolved per iteration changes (T>H: ~1 hop/iter; T=H: ~1 hop/iter with some packing; T<H: several hops per iteration). It does NOT mean one model adapts at inference to a changed loop count.

Training recipe (Sec 3.3, App. A): from scratch, 100k steps, AdamW (betas 0.9/0.95, eps 1e-8, weight decay 1e-2), grad clip 1, linear warmup 1,000 steps then cosine to 0.1*peak, peak lr 1e-3 (also 3e-4, 1e-4 in controls; N=32 uses 3e-4 with 2,000 warmup), 120 prompts/step, loss = next-token CE on every non-pad prompt token, final layer only (no intermediate supervision), five seeds 42-46 (N=32: three seeds 42-44; untied 4-layer control four seeds incl. 47). "Seed sets initialization, batch order and training data." Hardware: NVIDIA H200 and A40; "the looped 4×8, looped 2×16 and untied 32-layer models each train in about 329 minutes" on H200 (App. A; repo README: "329 to 331 minutes per 100k-step run on one NVIDIA H200"). A40 timing: NOT FOUND ("shipped files do not record the time of runs on other GPUs"). Training is deterministic per GPU type but diverges across types.

## A3. Experiments and results

Solve criterion: seed "solves" if final training-time eval reaches accuracy 0.8 on every hop length 1-15; solved-chain depth H* = largest H with all hops <= H at 0.8. Copy baseline scores ~0.36 on that measure; trained-model scoring uses full-answer accuracy on first query (chance 1/16).

Capability grid, lr 1e-3 (Fig. 3, Sec 4):
- D_eff=32: 8x4, 4x8, 2x16 looped solve in at least 4 of 5 seeds; untied 32-layer and 16x2 looped: 0/5. D_eff=16: 4x4 and 2x8 solve 2/5; 8x2 and untied 16: 0/5. "at learning rate 10−3, no untied model solves the task at any depth from 2 to 32 layers." No configuration at or below D_eff=8 solves. "no model looped fewer than three times solved the task" (Sec 6).
- Not undertraining: untied 32-layer train loss falls only 0.005 to 0.023 between 30k and 100k steps, vs 0.03 to 0.07 in looped seeds that solve (App. A, Fig. A1).

Table 1 (seeds solving all 15 hops at N=16; H* per seed at N=32):
| Task | lr | Looped 4x8 | Untied 32 |
| N=16 | 1e-3 | 5/5 | 0/5 |
| N=16 | 3e-4 | 5/5 | 4/5 |
| N=16 | 1e-4 | 1/5 | 1/5 |
| N=16 untied 16-layer | 3e-4 | - | 1/5 |
| N=16 aux loss (layers 8,16,24; weight 0.3 total) | 1e-3 | - | 2/5 |
| N=32 | 3e-4 | H*=6,0,1 | H*=1,1,1 |
- At lr 3e-4 looped reaches solution sooner on average: 45k steps vs 55k. Untied 4-layer (about as many params as looped) reaches H*<=1 at N=32.

Staircase result (Sec 5, Figs 1, 4, 5, Table A1). Probe selectivity S = real acc - shuffled-label acc; hop "decodable" at S>=0.5; onset = first layer reaching it.
- Looped 4x8 at lr 1e-3, H=4: "reveals successive intermediate nodes a few layers apart, gradually reaching the final answer node by layer 16". Table A1 first-decodable layers (hop1/hop2/hop3/answer), row-split probes, seeds 42-46: 8/12/16/16, 8/12/16/20, 8/12/16/20, 8/16/20/28, 8/12/-/32 (seed 46, acc 0.650). Prompt-disjoint re-probe seed 42: 8/11/15/16. Looped 4x8 at 3e-4 (prompt-disjoint): 7/12/16/20, 8/13/20/24, 7/10/12/16. All accuracies 1.000 except seed 46.
- Untied 32-layer at lr 1e-3 (fails, acc 0.073-0.165): at most hop 1 decodable, layer 27 or later. At lr 3e-4 (acc 1.000/1.000/0.982): "no node beyond the start becomes decodable for the first 25 layers and then, in a sudden flurry, all three intermediate nodes and the answer become decodable between layer 26 and 30"; Table A1 onsets 26/28/29/30, 17/25/29/30, 25/28/32/31. Untied + aux loss: staircase with "non-uniform step sizes" (onsets 16/17/20/28 acc 0.855; 10/17/22/24 acc 1.000).
- Retention: after peak, selectivity stays >= half peak for ~2.2 iterations (3 seeds at 3e-4), 2.6 (prompt-disjoint seed 42 at 1e-3), 1.7 (row split seeds 42-45).
- Iteration budget (Fig. 5, H=8; seeds drawn only if answer acc >= 0.95): T>H (2x16): about one hop/iteration in 2 of 3 seeds, finished by iteration 12 of 16, no further hop decodable in spare iterations; third seed answers (acc 0.959 at H=4) while hops 2-7 never decodable (App. C, Fig. A5: peak selectivity 0.80/0.33/0.30/0.84 vs 0.95/0.96/0.96/0.97). T=H (4x8): roughly identity line in 3 seeds; ~2 iterations for hop 1, later two hops in one iteration. T<H (8x4): several hops per iteration, answer within iteration 4 (2 seeds drawn).
- Logit lens (stop loop at iteration t, apply final RMSNorm + unembedding; scored on full node): 4x8 writes hop t after iteration t, probability 0.53 at hop 4 rising to 1.00 at hop 7 (Fig 6a). Head puts at most 0.10 on already-passed nodes while probes still decode them ~2 more iterations. Caveat: lens tracks every hop in only ONE seed per iteration budget (App. C).
- Activation patching (Fig. 6b,c, Fig. A6): receiver's residual states at the readout position and first answer digit, after iteration t, replaced with a donor prompt's states (same permutation, different start node); remaining iterations run. Share of donor answers reaches 1.00 once patch is after iteration 2 in two of three seeds, after iteration 6 in the third (4x8, H=6). Across 5 seeds: seed 45 0.97 after iter 2 then >=0.998; seed 46 (76% base accuracy) 0.46-0.70. Different-permutation donor: composed node above chance only in seed 42 (0.19 after iter 5); <=0.06 in other 4x8 seeds and all 2x16 seeds. Untrained model control writes neither answer. Patching only the readout position moves the first digit but the second digit becomes donor's in under a tenth of cases, hence first-answer-digit patched too.
- Forward-walk control (App. C, Fig. A3): 2x16, H=12, seed 42: forward-walk nodes decodable at peak selectivity 0.92-0.96, peak iteration rising from 4 (second node) to 16 (twelfth); backward-route nodes peak 0.29.
- Iteration-embedding ablation (App. C): 4x8 at 1e-3 without tau_t: 3 of 4 seeds solve (5/5 with); hops still decodable in hop order.
- Sanity controls (App. B): untrained looped 4x8 probes within 0.008 of chance; shuffled-label probes never exceed 0.19 (chance 1/16); untrained lens writes a node with probability <=0.002.

Probe method (Sec 3.4, App. B): one linear classifier Linear(d, N) per (state level, hop) decoding reference state z_h = pi^h(s) from the residual stream at the position just before the answer (the space token after "?"); state after every layer (33 levels for a 32-layer model); 30 epochs AdamW lr 1e-3, wd 1e-4, batch 256; 25,000 query rows (5,000 prompts x 5 queries); two protocols: prompt-disjoint 4,000/1,000 (headline) and an earlier row-split 80:20 reading looped models only at iteration ends (9 levels for 4x8). Shuffled-label control for selectivity (Hewitt and Liang 2019). Not a probe for iteration identity.

Convergence / fixed points / beyond-trained-iterations / Jacobian:
- NOT done. Fixed points appear only in related-work citations ("A weight-tied layer converges to a fixed point (Bai et al., 2019)..."). Sec 6: "whether running a model that packs hops for more iterations than it was trained with, as Geiping et al. (2025) do for Huginn, extends its walk is untested here." No Jacobian, no step-size/cosine/norm trajectory, no perturbation growth. Only post-peak "retention" and "spare iterations" behaviour (2x16 at T>H: no further hop decodable in spare iterations, i.e. trained T only).
- Compute parity: looped and untied perform the same layer evaluations; "FLOPs per step differ only by the addition of tau_t".

## A4. Claim checks (verbatim)
Brief: "permutation traversal with ground-truth intermediates; staircase". SUPPORTED.
1. Task/ground truth: "Here, we study directed permutation traversal, in which a model follows H hops from a starting node and reports the node it reaches, so every intermediate hop has a known ground truth." (Abstract)
2. No intermediate supervision: "The loss is next-token cross-entropy on every non-pad token of the prompt, read out from the final layer only, so no intermediate hop is ever supervised." (Sec 3.3)
3. Staircase: "Probing and intervening on the residual stream, we find that the looped model advances through the intermediate nodes gradually, forming a staircase that adapts to its iteration budget, whereas the untied model, at that lower rate, exposes them only in its final layers." (Abstract)
4. Caveat on generality: "Our task also has a correct node at every step and trains every hop length, two conditions generic pretraining lacks, so we do not claim the staircase forms without them." (Sec 6)
5. Limitation: "First, we test a single synthetic task, dePo, chosen because a per-iteration probe needs a known correct answer at every intermediate step..." (Sec 6)
6. Scale limit: "Second, our models have at most ∼26 M parameters and loop every layer, so our results concern inductive bias at small scale..." (Sec 6)
7. Own-caveat on fixed vs untied: "Thus, in most seeds, looped models take about one hop per iteration when their budget allows and pack several hops into an iteration when it does not." (Sec 5)
Note on "adapts to its iteration budget": see A2 (across separately trained budgets, not an inference-time change).

## A5. Repository / checkpoint inventory (magnus-sesodia/insidetheloop; read via gh API only, nothing cloned or run)
- Licence MIT. Python 3.10-3.12, managed with uv (`pyproject.toml`, `uv.lock`). Pinned: torch==2.5.1 (CUDA 12.1 wheels on Linux; newer torch rejects the attention call "padding mask together with is_causal=True"), matplotlib==3.10.8, numpy>=1.24, tqdm>=4.60, transformers>=4.36,<5.0 (used for tokenizer `hf-internal-testing/llama-tokenizer`), dev: pytest>=8. Pure PyTorch; no custom CUDA kernels. macOS/CPU supported.
- Layout: `src/` (model.py, model_configs.py, datasets/pointer_chasing.py, train_uniform_h.py, evaluate.py, probe_h2.py, full_node_lens.py, logit_lens_h2.py, intervention_h2.py, directional_probe_h2.py, utils.py, figstyle.py); `recipes/` (common.sh, train_grid.sh, train_rate_controls.sh, train_aux.sh, train_notau.sh, train_n32.sh, probe_prompt_disjoint.sh, probe_rowsplit.sh, lens.sh, patching.sh, directional.sh, eval_full_answer.sh, smoke_test.sh, make_figures.sh, make_tables.sh); `experiments/h1_clean_sweep` (training records), `experiments/h2_probing` (probe results); `tables/`; `tests/`; `tools/check_recipes.py`.
- Data generation: `src/datasets/pointer_chasing.py::generate_pointer_chasing_sample(rng, N, H, M=5, shuffle_edges=True)` (returns text, last answer, metadata with per-query intermediates, order, start_idx). Train: `src/train_uniform_h.py` (uniform-H sampling with hop curriculum). Probe: `src/probe_h2.py` (55 KB). Lens: `full_node_lens.py`. Patching: `intervention_h2.py` (29 KB; "redirect" and "compose" modes). Model: `src/model.py` LoopedTransformer (embed -> K x (add tau_k, block of L layers) -> norm -> output; `timestep_embeddings = nn.Embedding(K_max, dim)`, has `get_intermediate_states`, `effective_depth(K)`), plus untied `Transformer`; configs by name `ouro-LxT`, `deep-N`.
- Trained checkpoints: NOT provided. README: "The repository ships the summaries behind every figure and table (about 6 MB) and no checkpoints". Tree contains no .pt/.safetensors. Shipped: args.json, trajectory.jsonl, model_config.json, some train.log, probe/lens/patching summaries (no per-query arrays), SHA256 manifest. Retraining cost for our needs: rolling checkpoint.pt ~40 MB (looped 4x8), 300 MB (untied 32); 329-331 min per 100k-step run on one H200.
- Scale of repo (1,050 files under experiments/, 1.1 MB per GitHub size field); tests are CPU unit tests; `smoke_test.sh` ~5 min on CPU.
- Hyperparameter discrepancy check: recipes say weight decay 0.01 (matches paper 1e-2).

## A6. Overlap with E1-E10 (paper A)
| Exp | Status | Detail |
| E1 per-pass trajectory metrics / classify converged-cyclic-drifting-chaotic | Not done | No step size, cosine, norm, KL between consecutive decoded distributions, no trajectory classification. Closest: per-iteration logit lens (probability of each reference node after iteration t) and probe retention. |
| E2 perturbation growth | Not done | Activation patching (donor state swap) is a causal-use test, not a perturbation growth measure. |
| E3 Jacobian spectrum | Not done | |
| E4 loop-count sweeps beyond trained | Not done | Explicit: "untested here". Only trained-T models of different T compared. |
| E5 pass-phase probe + ablation | Partial/adjacent | Probes decode hop content per iteration/layer, not pass identity. Iteration-embedding (tau_t) ablation is done (3/4 seeds still solve), which is the nearest to a phase-signal ablation. |
| E6 MoE routing | Not applicable | Dense models. |
| E7 scratch-subspace stored vs recomputed (clear/swap/latch) | Partial | Whole-state patching of residual stream at readout + first answer digit after iteration t from a same-permutation donor (swap-like) and a different-permutation donor (compose). No subspace identification, no clear or latch. |
| E8 position-based storage at low-info positions | Not done | Probes read only the position before the answer; patching only readout and first answer digit position. |
| E9 content probing of intermediate values per pass | Done | Linear probes per layer/iteration for each hop's node, 4x8 / 2x16 / 8x4 looped, untied 32; N=16, H up to 8; numbers in A3. |
| E10 toy model phase | Done for permutation traversal only | Looped 4x8 fixed T (several L x T), untied equal-depth baseline, probes recover known intermediates. NOT done: randomly sampled loop count variant, parity, addition. Aux loss variant is an extra. |

## A7. Reusable methods/code and caveats (paper A)
Reuse assessment for E10 (judgement, [inference] unless marked):
- Directly reusable: dePo generator (pointer chasing = our "permutation or pointer traversal with H hops"; H up to 15 hops with N=16 only needs <=8 sequential steps, so to get H "larger than one pass can resolve" use T small or N=32 where H<=15 needs H steps; N=32 was hard: looped 4x8 H* = 6,0,1). Looped/untied model classes (3.2M / 25.7M params, plausible even on a 4 GB GPU for the 4x8; the untied 32-layer at 25.7M params is also small), per-layer probe with shuffled-label selectivity, full-node lens, activation patching, hop curriculum, recipe scripts, deterministic seeds. MIT licence permits reuse with attribution.
- Needs work: (1) randomly sampled loop count variant: `LoopedTransformer.forward` and tau embeddings (K_max) exist so sampling K per step looks straightforward, but I did not read forward/trainer in detail; the shipped trainer is "uniform-H"; sampling K is not implemented per README (NOT FOUND). (2) Parity and addition: task generator interface is a single module `src/datasets/pointer_chasing.py` returning (text, answer, metadata) with intermediates; parity would be a new generator with per-prefix parities as intermediates; addition with carries similarly. The trainer, evaluator and probe scripts are hard-wired to the pointer-chasing format ("hop H s ? answer", N=16 node vocabulary, probe decodes N classes at the position before answer, per-hop labels); adding tasks means changing tokenisation/vocab, eval scorer, probe positions and label sets in `train_uniform_h.py`, `evaluate.py`, `probe_h2.py`. I estimate moderate effort (several days), not a config change. (3) E1-E4 metrics must be written new (but `get_intermediate_states` helps). (4) torch 2.5.1 pin and uv; older torch may not install on newest Windows/CUDA setups; the 4 GB local GPU can run small models but H200-scale reproduction of the full 120-run grid is cloud work (329 min per run on H200; A40 slower, unrecorded).
- Caveats: results are single-task, <=26M params, trained loop counts only; staircase seed-dependent (only 1 seed per budget shows lens staircase; seed 44 of 2x16 solves with weak middle hops; 4x8 seed 46 solves training-eval but answers 65%); the solve rate at lr 1e-3 is partly an optimisation-rate effect (untied solves 4/5 at 3e-4); training is non-portable between H200 and A40.

## A8. Provenance (paper A)
Read in full: arXiv HTML v2 (all sections, App. A-C, tables, figure captions; figure images themselves not viewed, so numbers visible only in plots, e.g. Fig. 3 grid cell values beyond text, are NOT FOUND). Repo: README full, pyproject.toml, recipes/common.sh, src/datasets/pointer_chasing.py first 150 lines (complete), model_configs.py head, model.py via grep of definitions only (not full read), file tree. NOT read: train_uniform_h.py, probe_h2.py, intervention_h2.py bodies, `tests/`. PDF not downloaded (HTML sufficed). Nothing executed.

---------------------------------------------------------------------
# PAPER B: arXiv 2610.23036, "Towards Looped Models Done Right, Part I" (Huang et al.)
---------------------------------------------------------------------

## B1. Bibliographic
- Title: Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design (README/blog title says "Recurrent-State Organization"). Authors: Benhao Huang, Chufan Shi, Junlin Chen, Shicheng Wen, Zhengzhong Liu, Eric Xing, Xuezhe Ma (Institute of Foundation Models, USC, CMU). cs.LG. [arXiv abs](https://arxiv.org/abs/2610.23036)
- Version read: v1 (only version listed, submitted 16 Oct 2026; paper dated July 31, 2026 in the body). HTML v1 read in full including App. A-D (section D related work read to its start only; D.3 not needed). Paper licence CC BY 4.0.
- Code: https://github.com/ifm-ai/xllm-loop , licence Apache-2.0 (code); weights and tokenizer Apache-2.0 (release/paper-part1/LICENSE.weights; tokenizer derived from IFM/K2-Horizon-3.7B, see NOTICE). Part II companion paper: arXiv 2610.06833 (not read).

## B2. Models and setup
Common (Sec 3.1, App. A): decoder-only PreNorm, hidden 1536, 24 query heads, 6 KV heads, head dim 64, RoPE base 10^6 ("106" in HTML, config.json confirms 1000000.0), RMSNorm eps 1e-6, no QK-norm, SwiGLU MLP width 4352 (dense). Data TxT360, seq length 8192, global batch 512 seqs = 4,194,304 tokens/step, AdamW, lr swept {4e-4, 6e-4, 8e-4} and best reported, 200 warmup, cosine decay, wd 0.1.

Definitions (Sec 2, Table 1, Fig. 3), at a 112-logical-layer budget:
| | Ouro-style | Huginn-style |
| Prelude P | identity | 8 untied layers |
| Init z0 | z0 = x0 (token embeddings; "input-initialized") | z0 = xi ~ N(0, I/d) random noise per token |
| Input write W | identity, W(z_t, e) = z_t (no injection by default) | alpha ⊙ z_t + delta ⊙ (W_in e), diagonal; delta = softplus(b), alpha = exp(-delta ⊙ exp(a)) |
| Shared body R | tied 28-block stack | tied 12-block middle body |
| Coda C | identity | 8 untied layers |
| Iterations T | 4 | 8 |
| Budget | 112 = 28x4 | 112 = 8 + 12x8 + 8 |
| Resident layers | 28 | 28 = 8+12+8 |
- Topology: Ouro-style = full-stack tied loop (R28^4). Huginn-style = "sandwich" (prelude, loop, coda) P8 R12^8 C8. Input injection: fixed prelude output e re-written into the recurrent stream every iteration (Huginn); Ouro default none (ablation: raw-token write x0). State init: Huginn random; ablation z0=e. H/L states: H=2 high cycles, L=3 low updates per cycle, same recurrent body applied 8 times (6 low + 2 high), shared module; high state init from e, low state init from noise; split-module HRM-Text-style variant "still under evaluation" (but code has `dense_split_hl`, `dense_split_hl_x2` recipes and checkpoints).
- Ablation ladder (dense, 730M stored params = 28 blocks, 2.9B unrolled, 336B tokens = 460 tokens/param): Q1 sandwich vs full-stack; Q2 injection; Q3 random init, H/L. Dense results: Table 2: sandwich minus Ouro: MATH500 +12.00, GSM8K +7.05, DROP +2.61, BBH +2.47, HEval+ -1.22, ARC-C -0.94. Table 3 injection (middle loop): BBH +6.63, HEval+ +5.49, MBPP+ +4.23, MMLU +2.53, MATH500 -3.60, GSM8K -2.51. Table 4: random init improves ARC-C 3.34, GSM8K 1.22, degrades MMLU/MATH500/HEval+/MBPP+ by >1; H/L: MATH500 -7.20. Abstract: Huginn beats Ouro on all 10 benchmarks at 730M/336B.
- Loop count in training: dense Huginn T=8, Ouro T=4 (fixed in the paper's setup). Paper text never describes sampled loop counts for Part I; sampled/Poisson-lognormal/learned depth training is a feature of the released code (`DepthControlledHuginn`) used for Part II [README highlights]. Paper B inference loop count variation: NOT FOUND (paper). Statement: "our evaluations do not directly measure multi-start path independence or extrapolation to recurrent depths beyond those used during training."

MoE (Sec 4.1, App. A Table 6):
- FFN of every physical layer replaced by MoE: 28 routed physical layers, 25 routed experts per layer, top-2, expert width 2432, sigmoid routing, no shared experts, dot-product load-balancing loss without router bias. Huginn-MoE and Ouro-MoE each: 8.0B resident (non-embedding), 793.9M active per physical pass; unrolled: 32.0B resident-equivalent, ~3.2B active parameter applications per token (hence "8BA0.8B (32BA3B when unrolled)": 8B total / 0.8B active as stored; 32B / 3.2B equivalent after unrolling the 112-layer path). Feedforward reference D112 MoE: 112 layers, 25 experts, top-2, 32.0B resident, 3.2B active. Trained on 500B tokens (~630 tokens per active param), 119,210 steps. Huginn-MoE loop: 12 recurrent physical layers, 8 iterations (App. C); Ouro-MoE: R28^4 (4 passes).
- Counts including embeddings (HF cards): resident 8,783,251,968 params; activated 1,566,165,504 per token (moe_huginn 500b); [inference] the 0.8B vs 1.57B gap is vocabulary 250,624 x 1536 embedding and output head.
- MoE benchmark results (Table 5, 500B tokens; FF D112 / Ouro / Huginn): ARC-C 53.22/51.33/50.47; HSwag 57.30/54.82/55.10; MMLU 67.13/64.03/66.81; BBH 71.76/69.05/68.85; TQA 59.02/50.98/51.04; DROP 56.81/57.70/59.65; MATH500 53.40/49.80/53.40; GSM8K 80.82/78.92/83.62; HEval+ 56.10/48.17/49.39; MBPP+ 60.85/58.99/59.52. Huginn > Ouro on 8 of 10.

Routing analysis (this is the key finding to check; Sec 4.3, App. C, Figs 10-12):
- Load balance: normalized load-balancing loss (uniform = 1; lower = more even): at 500B tokens Huginn 1.571, FF reference 1.652, Ouro 1.899 (Fig. 10; global, not per iteration).
- Per-iteration routing: YES, measured. Quote Sec 4.3: "Figure 11 further shows that the distribution of top-2 expert activations varies across loop iterations. This variation is functionally important: forcing iterations 2–8 to reuse the expert identities selected at iteration 1, while retaining iteration-specific mixture weights, reduces accuracy on all six evaluated tasks (Figure 12)."
- Metric/numbers (App. C): checkpoint = Huginn-style MoE 500B, 12 recurrent physical layers, eight iterations, 25 experts/layer, top-2. Probe set 48 inputs (8 each from ARC-Challenge, MMLU, GSM8K, MATH500, HumanEval, MBPP), truncated to 1,024 tokens. Switch statistic: "compares the top-1 identity for the same token and physical layer at adjacent iterations", excluding padding and final input position, 47,928 token-layer decisions per transition. "Across adjacent iterations, the mean top-1 expert switch rate is 49.4%, and every transition has a nonzero switch rate." Fig. 11 heatmap: fraction of valid token decisions selecting each expert in either top-2 slot, per recurrent layer x iteration x expert. Per-transition and per-layer switch rates are only in figures, NOT FOUND in text. No Jaccard, no entropy per iteration, no expected-by-chance baseline reported (with 25 experts, a random top-1 switch rate would be ~96%, so 49.4% is far above zero but also substantially below an independent-draw rate; [inference], paper gives no baseline).
- Intervention (frozen identities): iteration 1 normal; iterations 2-8 reuse iteration 1's top-2 expert indices per token and layer; router scores recomputed and renormalised over those fixed experts ("retaining iteration-specific mixture weights"). Evaluated on full multiple-choice ARC-Easy, ARC-Challenge, BoolQ, COPA, PIQA, MMLU (57 subjects, unweighted mean). Accuracy drops: MMLU -11.2 points, ARC-Easy -9.6, BoolQ -8.7, ARC-Challenge -8.3, PIQA -1.5, COPA -1.0. Baseline/frozen absolute accuracies appear only in Fig. 12 (NOT FOUND in text). Single checkpoint, single seed; Future Work: "repeat the route-freezing intervention across checkpoints and generation tasks."
- Not measured: Ouro-MoE per-iteration routing (only the Huginn checkpoint); routing change at loop counts other than trained 8; expert identity specialisation by pass; Jaccard/overlap of top-2 sets.
- Brief claim check "expert selection varies by iteration in looped MoE": SUPPORTED (but mixes two things: top-1 switch 49.4%, distribution variation in Fig. 11).

## B3. Experiments and results
See B2 (all quantitative results given there). Additional: Sec 4.4: MoE gap to FF narrows: mean gap 4.96 (dense) to 1.71 (MoE) over 9 comparable benchmarks; Huginn MoE averages 61.48 vs FF 62.79 over MATH500, GSM8K, HumanEval+, MBPP+; Huginn leads on DROP and GSM8K, ties MATH500. Abstract: Huginn uses 75% fewer resident parameters than the 112-layer FF MoE at matched training/inference FLOPs. Single seed throughout (Future Work: "multi-seed replications should quantify the seed-to-seed uncertainty").
Paper does NOT run: loop-count sweeps at inference, convergence/fixed point analysis, Jacobians, perturbation, probes, state-trajectory metrics.

## B4. Claim checks (verbatim)
1. "Further, Figure 11 shows..." exact: "Figure 11 further shows that the distribution of top-2 expert activations varies across loop iterations." (Sec 4.3)
2. "This intervention provides causal evidence that iteration-specific expert selection contributes to model performance." (Sec 4.3)
3. "Across adjacent iterations, the mean top-1 expert switch rate is 49.4%, and every transition has a nonzero switch rate." (App. C)
4. Aggregate balance: "The Huginn MoE exhibits the lowest load-balancing loss at 500B tokens: 1.571, compared with 1.652 for the feedforward reference and 1.899 for Ouro." (Sec 4.3)
5. Limitation on loop counts: "our evaluations do not directly measure multi-start path independence or extrapolation to recurrent depths beyond those used during training." (Sec 3.4.3)
6. Single-run caveat: "Second, multi-seed replications should quantify the seed-to-seed uncertainty of the reported differences." (Sec 5)
So the paper reports per-iteration routing (not only aggregate balance), but the per-iteration evidence is one checkpoint, 48 inputs, and a top-1 switch rate averaged across layers and transitions.

## B5. Repository / checkpoint inventory (ifm-ai/xllm-loop and Hugging Face org IFM)
- Repo: Apache-2.0, Python (2 MB), built on xLLM training framework; last push 2026-10-21. Entry points: train_paper_part1.py, export_paper_part1.py, eval_paper_part1.py (and part2 equivalents); `xllm/models/looped.py` (LoopedTransformer, Huginn, DepthControlledHuginn), `xllm/paper_part1/` (recipes.py, native_inference.py, evaluator, tasks), `xllm/modules/moe/router.py`. Requirements: PyTorch >= 2.11, CUDA >= 12.8, Python 3.12, FlashAttention 3.0.0 required ("Native inference requires a CUDA GPU and FlashAttention 3"; `ENABLE_FLASH_ATTENTION_3=true`); `load_native_model` raises "native Part 1 inference requires CUDA" without a GPU. Paper experiments on H200. requirements.txt: fire, nltk, nvidia-ml-py, rouge_score, sentencepiece, submitit, tqdm, tensorboard, typeguard, wandb, tiktoken==0.8.0, blobfile, einops (partial list read).
- Loading: NOT plain transformers and NOT trust_remote_code. HF cards: "This is not a Hugging Face transformers checkpoint: AutoModel.from_pretrained cannot load it." Native xLLM format loaded with `xllm.paper_part1.native_inference.load_native_model(dir)` after `hf download IFM/... --local-dir DIR` (must be a real directory, not the Hub cache, because the loader rejects symlinks and verifies `artifact_manifest.json`). Generation: full-prefix recomputation, no KV cache.
- No routing-probe or route-freezing script found in the repo tree (grep for route/routing/switch/freeze/probe returned only `xllm/modules/moe/router.py` and `tests/moe/test_router.py`). So the App. C analysis code is NOT released as far as I can tell [inference from file-tree grep; did not read router.py]. We would need to hook the router ourselves.
- Loop-count at inference: `loop_times` is a config field (config.json: `loop_times: 8`, `huginn_recurrent_layers: 12`, `huginn_prelude_layers: 8`, `huginn_coda_layers: 8`); Huginn.forward has no loop-count argument and `_run_recurrences` iterates `self.loop_times`. Changing it at inference would mean editing config/attribute [inference]; the `DepthControlledHuginn` docstring says "Evaluation runs loop_times recurrences".
- Config seen (moe_huginn 500b): arch huginn, model_dim 1536, num_layers 28, num_heads 24, kv 6, num_experts 25, num_activated_experts 2, expert_inter_dim 2432, router sigmoid, moe_router_bias false, input injection diagonal, state_init normal, vocab_size 250624, loop_times 8.

Part I checkpoints: 25 repos `IFM/LoopedLM-P1-<recipe-with-hyphens>-<336b|500b>`, all Apache-2.0, BF16 safetensors in shards <= 5 GiB (tags xllm, safetensors, looped-language-model, paper-part1, text-generation; library_name xllm). Seed 1, recipe lr in recipes.py (not read). Sizes from HF API (total params; BF16 so bytes = 2 x params):
Dense (hidden 1536):
- dense-d28-336b: 1,496,667,648 params, 2.81 GiB total repo (shard 2.99 GB)
- dense-huginn-336b: 1,499,030,016, 2.81 GiB; dense-huginn-500b also exists
- dense-d112-336b / -500b: d112-500b 3,676,915,200 params (6.85 GiB)
- dense-ouro-336b, dense-middle-336b, dense-ouro-raw-injection-336b, dense-middle-prelude-injection-336b, dense-shared-hl-336b, dense-split-hl-336b, dense-split-hl-x2-336b (sizes not individually queried; same ~1.5B resident class as d28/huginn [inference]).
MoE:
- moe-huginn-{336b,500b}: 8,783,251,968 params, 16.38 GiB repo (4 shards: 5.36+5.34+5.34+1.53 GB), activated 1,566,165,504
- moe-ouro-{336b,500b}: 8,780,889,600 params, 16.38 GiB
- moe-middle-{336b,500b}: 8,780,889,600 params (16.36 GiB bf16)
- moe-middle-input-injection-{336b,500b}, moe-shared-hl-{336b,500b} (shared-hl 8,783,251,968): same ~8.8B
- moe-ff112-{336b,500b}, moe-ff112-prelude-injection-336b: 32,813,803,008 params = 61.1 GiB BF16 (feedforward, not looped)
Complete list of the 25 (HF API search "LoopedLM-P1" returned exactly these 25): dense-d28-336b; dense-d112-336b; dense-d112-500b; dense-huginn-336b; dense-huginn-500b; dense-middle-336b; dense-middle-prelude-injection-336b; dense-ouro-336b; dense-ouro-raw-injection-336b; dense-shared-hl-336b; dense-split-hl-336b; dense-split-hl-x2-336b; moe-ff112-336b; moe-ff112-500b; moe-ff112-prelude-injection-336b; moe-huginn-336b; moe-huginn-500b; moe-middle-336b; moe-middle-500b; moe-middle-input-injection-336b; moe-middle-input-injection-500b; moe-ouro-336b; moe-ouro-500b; moe-shared-hl-336b; moe-shared-hl-500b.
Part II (arXiv 2610.06833, not read): 24 repos `IFM/LoopedLM-P2-<name>`: d4-m, d4-s, huginn-{s,m,l}-{fixed-r5, fixed-pln5, learned-entropy0, learned-entropy0p01}, huginn-{s,m}-huginn-linear, huginn-{s,m}-orthoinj, huginn-{s,m}-parcae, distilled-{s,m}-{random-init, teacher-init}. Names suggest dense models with depth priors (fixed, Poisson-lognormal "pln5", learned); [inference] none are MoE; sizes not queried; Part II README grep for "moe" returned no hits. These are potentially useful for E4 (loop-count sweeps, sampled-depth training) but I did not verify architecture/size.
All 49 checkpoints: collection https://huggingface.co/collections/IFM/towards-looped-models-done-right-6ab9f671bb1c97e33b27d14c

Smallest looped-MoE checkpoint: all Part I looped MoE checkpoints (ouro, middle, middle-input-injection, huginn, shared-hl) have ~8.78B resident params, so there is no smaller one. Smallest = moe-ouro/middle at 8,780,889,600 params (8.78B; negligible difference). For E6 the relevant one is a Huginn-style (loop of 12 layers x 8 iterations): `IFM/LoopedLM-P1-moe-huginn-500b` (or -336b).
- BF16 weights 16.4 GiB (17.6 GB); FP32 = 35.1 GB (8.78B x 4 bytes = 35.13 GB, ~32.7 GiB).
- One 24 GB GPU: BF16 weights fit (16.4 of 24 GiB) with ~7 GiB for activations/router logging at short context [inference], but the official loader needs FlashAttention 3 (Hopper-class) and PyTorch 2.11/CUDA 12.8; a non-Hopper 24 GB card (e.g. RTX 3090/4090) probably cannot run it as written [inference, FA3 hardware requirement is my background knowledge, not verified from the repo]. A reimplementation of the model (it is a standard GQA decoder with top-2 sigmoid-routed experts) in plain PyTorch would be needed for such a card.
- 48 GB CPU RAM at full precision: FP32 35 GB would fit barely; BF16 16.4 GB fits comfortably, but the loader requires CUDA, so CPU-only is not supported as released [paper: "native Part 1 inference requires CUDA"]. Local 4 GB GPU: not feasible for 8.8B model (without offloading).
- Practical verdict: NOT a "practical small looped-MoE test model" for local runs; it is the only published trained looped-MoE with documented per-iteration routing, usable on a cloud Hopper GPU (one H100 80 GB is ample). Differences from Inkling 2 Mini: 25 experts top-2 (vs 128 experts, 8 active), loop of 12 layers x 8 iterations with prelude/coda and input injection and noise-initialised state (vs middle 12 layers x 3 passes).

## B6. Overlap with E1-E10 (paper B)
| Exp | Status | Detail |
| E1 per-pass trajectory metrics | Not done | No state-trajectory statistics. |
| E2 perturbation growth | Not done | |
| E3 Jacobian spectrum | Not done | Cites Parcae and a fixed-point analysis in related work only. |
| E4 loop-count sweeps beyond trained | Not done | Explicitly not measured (quote B4.5). Training depth T fixed (Huginn 8, Ouro 4). |
| E5 pass-phase probe + ablation | Not done | |
| E6 MoE routing per pass | Done (partially) | Huginn-MoE 500B checkpoint: top-1 switch rate between adjacent iterations averaged = 49.4% (47,928 decisions/transition, 48 inputs, 12 recurrent layers, 8 iterations); heatmap of expert usage per layer/iteration (Fig. 11); freeze iteration-1 top-2 identities for iterations 2-8 with recomputed mixture weights: accuracy drop MMLU -11.2, ARC-E -9.6, BoolQ -8.7, ARC-C -8.3, PIQA -1.5, COPA -1.0. Differences from our E6: they re-use identities but re-score weights; per-position logs not released; only one model; no Jaccard/entropy. Not measured for Ouro. |
| E7 scratch-subspace stored vs recomputed | Not done | |
| E8 position-based storage | Not done | |
| E9 content probing per pass | Not done | |
| E10 toy model | Not done | Models are 730M dense and 8B MoE trained on 336B-500B tokens; no toy tasks. |

## B7. Reusable methods/code and caveats (paper B)
- Reusable for E6: the route-freezing definition (App. C) is precise enough to reimplement; probe-set design (48 inputs, 8 each from 6 benchmarks, 1,024 token cap); switch-rate definition (top-1 identity per token/layer between adjacent iterations, exclusion of padding and final position). Released checkpoints give a reference looped MoE for validating our hooks (cross-check the 49.4% switch rate and the MMLU -11.2 drop). No released routing analysis code (see B5), so hooks must be written in `xllm/modules/moe/router.py` territory or in a reimplementation.
- Caveats: all comparisons single seed; MoE comparison confounded (Ouro vs Huginn differ in envelope, injection, init together; paper lists this as future work); Huginn has random-noise state init and input re-injection, unlike a plain weight-tied middle block like Inkling 2 Mini [inference]; 49.4% has no chance baseline; native loader requires CUDA + FlashAttention 3 + PyTorch 2.11; repo numerical results "can differ slightly from the paper's" (paper ran PyTorch 2.8.0). Internal inconsistency to note: HTML says RoPE base "10^6" rendered as "106"; config.json says 1,000,000.
- Notation hazard: "8BA0.8B" counts non-embedding parameters (8.0B / 793.9M); the HF cards report 8.78B total / 1.57B active including embeddings.

## B8. Provenance (paper B)
Read in full: arXiv HTML v1 lines 1-1454 of the extracted text (all body sections, Tables 1-7, App. A, B, C, start of D). Not read: reference list, App. D.2-D.3 (related work), figures (Figs 10-12 are images, so per-layer/iteration curves and absolute accuracies are NOT FOUND). Repo: README, release/paper-part1/README.md (recipes, checkpoint list, evaluation), file tree, requirements.txt (head only), part of looped.py (grep for loop_times, forward of Huginn), native_inference.py (grep + generate head). Not read: recipes.py (learning rates, per-recipe settings), router.py, training.py. HF API: model metadata and config.json and README of moe-huginn-500b; sizes by API. Nothing downloaded beyond metadata; no code or weights executed. Part II paper not read.
