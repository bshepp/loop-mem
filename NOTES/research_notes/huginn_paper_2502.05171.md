# Huginn recurrent-depth LM (arXiv 2502.05171) and recurrent-pretraining repo: technical digest

Read 2026-11-24. Conventions: "[P]" = paper text, "[C]" = code/model card, "[inference]" = my own inference. Quotes are verbatim from the arXiv HTML. The HTML-to-text conversion drops math glyphs (sqrt signs, subscripts); where this matters I cross-checked against the code.

Sources (all fetched 2026-11-24):
- Paper HTML (v2): https://arxiv.org/html/2502.05171
- Repo: https://github.com/seal-rg/recurrent-pretraining
- Model code (HF copy): https://huggingface.co/tomg-group-umd/huginn-0125/blob/main/raven_modeling_minimal.py
- Model card: https://huggingface.co/tomg-group-umd/huginn-0125
- HF org list: https://huggingface.co/api/models?author=tomg-group-umd

## 1. Bibliographic

- Title: "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach". [Paper](https://arxiv.org/html/2502.05171)
- Authors (paper order): Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh, Brian R. Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, Tom Goldstein. The repo README BibTeX lists Bartoldson and Kailkhura before Bhatele. Affiliations: ELLIS Institute Tübingen / MPI-IS / Tübingen AI Center, University of Maryland, Lawrence Livermore National Lab.
- Version read: arXiv:2502.05171v2 [cs.LG], 17 Feb 2025 (HTML page footer). Full HTML text read via a raw dump (about 130k characters) plus targeted extraction. I did not read the PDF.
- Paper licence: "arXiv.org perpetual non-exclusive license" (HTML header).
- Code: github.com/seal-rg/recurrent-pretraining, Apache-2.0 (GitHub API licence field and README: "This code is released under an apache-2.0 license. Part of the code is licensed under the Lightning AI Apache-2.0 license."). Last push 2025-12-29.
- Model: tomg-group-umd/huginn-0125, licence apache-2.0 (model card and HF tags). Dataset: tomg-group-umd/huginn-dataset.
- Name: final checkpoint of the main run is called Huginn-0125 [P, section 4.3].

## 2. Architecture and training

### 2.1 Architecture [P section 3, 4.1; C config.json]
- Three groups: prelude P (embeds), core recurrent block R, coda C (un-embed and head). Equations [P 3.1]: e = P(x); s_0 ~ N(0, sigma^2 I_{n*h}); s_i = R(e, s_{i-1}) for i = 1..r; p = C(s_r).
- Huginn shape (l_P, l_R, l_C) = (2, 4, 2), h = 5280, 55 heads of size 96, MLP inner dim 17920, RMSNorm eps 1e-6, RoPE base 50000, gated SiLU MLP, vocab 65536, block size 4096. [P 3.2, 4.1; C config.json: n_layers_in_prelude 2, n_layers_in_recurrent_block 4, n_layers_in_coda 2, num_key_value_heads 55 (no GQA), qk_bias true, bias false].
- "This model has only 8 'real' layers, but when the recurrent block is iterated, e.g. 32 times, it unfolds to an effective depth of 2 + 4r + 2 = 132 layers" [P 3.2]. Small test models use shape (1,4,1), h = 1024.
- Biases: "The model has learnable biases on queries and keys, and nowhere else." [P 3.2]
- Sandwich block [P 3.2]: x_hat = n2(x_{l-1} + Attn(n1(x_{l-1}))); x_l = n4(x_hat + MLP(n3(x_hat))). The paper notes n3 is technically superfluous. All n are RMSNorm.
- Prelude: embeds tokens as gamma*E(x), then l_P sandwich layers. Code: emb_scale = sqrt(h) = 72.6636 (config init_values.embed_scale).
- Injection at each recurrence [P 3.2]: "Our core recurrent block R starts with an adapter matrix A: R^{2h} -> R^h mapping the concatenation of s_i and e into the hidden dimension h". The paper says concatenation works best at scale; addition was equal at small scale. The code is exactly this [C core_block_forward]:
  `x = adapter(torch.cat([x, input_embeds], dim=-1))`, then 4 core layers. The state comes first in the concat. `injection_type: "linear"`, no bias. e is the prelude output, computed once per forward and re-injected at every iteration.
- No step index is given to the core ("a core block that takes the current step as input ... interacts badly with path independence, leading to models that cannot extrapolate" [P 3.1, Remark 3.1]).
- Noise: adding noise inside the recurrence "not to help in our preliminary experiments" [P Remark 3.1]. The code has optional test_time_noise (default 0).
- Normalisation at the boundary [P 3.2]: "At the end of the core block the output is again rescaled with an RMSNorm n_c. The coda contains l_C layers, normalization by n_c, and projection into the vocabulary using tied embeddings E^T." [C] clarifies:
  - The raw loop state s_i is the output of the last core layer's norm_4, i.e. already RMS-normalised with a learned gain.
  - The loop itself applies no further norm between iterations except the adapter input and the first layer's norm_1.
  - After the last iteration, `iterate_forward` returns `ln_f(x)`. `ln_f` is applied once more after the coda layers, before `lm_head`.
  - So `forward(...).latent_states` is ln_f(s_r), not the raw s_r. `iterate_one_step` returns the raw, pre-ln_f state. The repo notebook applies ln_f to raw states before analysis.
  - [inference] The paper's "n_c" appears to correspond to `ln_f` in code. Check against the checkpoint before relying on this.
- Tied embeddings; lm_head = E^T.
- Initial state [P 4.1 "Architecture and Initialization"]: "To match this initialization, the state s_0 is also sampled from a truncated normal distribution, here with variance sigma_s^2 = 2/5." Truncated at 3 sigma.
  - Code [C initialize_state]: trunc_normal with std = init_values["std"]*scale, where init_values.std = sqrt(2/(5h)) = 0.0087039, then multiplied by emb_scale = sqrt(h). So std = sqrt(2/5) = 0.632 at init_scale = 1 (truncation bounds are applied before the multiply, i.e. +-3 sigma_pre-scale, which maps to +-3*0.632). A fresh draw is made per token position per forward call (shape like input_embeds).
- Param counts [P 4.1]: "about 1.5B parameters in non-recurrent prelude and head, 1.5B parameters in the core recurrent block, and 0.5B in the tied input embedding". Sum 3.5B, consistent with abstract/model card ("3.5B parameters, trained for 800B tokens"). Discrepancy note: the "head" in the paper's phrase means prelude plus coda. The 3.5B total counts the embedding once. [inference] Per-pass cost uses about 1.5B (core) plus 1.5B (prelude/coda); the raw sum 3.5B is the paper-stated figure. Check the checkpoint's actual param count before quoting any other number. I found no other count in the paper (NOT FOUND for alternatives such as 3.4B or 7B). Abstract "50B parameters" is the compute-equivalent claim, not a count.
- Init [P 4.1]: Takase et al. scheme, variance 2/(5h), out-projections 1/(5 h l) with l = l_P + r_bar*l_R + l_C = 132. Embedding output scaled by sqrt(h) (extraction showed "h"; code confirms sqrt(h)).

### 2.2 Training [P 3.3, 4.1-4.3]
- Objective: L(theta) = E_x E_{r~Lambda} L(m_theta(x, r), x'). Lambda is "a log-normal Poisson distribution": sigma = 1/2; tau ~ N(log(r_bar) - sigma^2/2, sigma); r ~ Poisson(e^tau) + 1. Text: "Given a targeted mean recurrence r_bar + 1 and a variance that we set to sigma = 1/2". "The distribution most often samples values less than r_bar, but it contains a heavy tail of occasional events in which significantly more iterations are taken." (Figure 3 shows it.)
- r_bar = 32 for the main run. The paper states no cap or maximum on r (NOT FOUND). Code [C randomized_iteration_sampler]: mean_recurrence=32, mean_backprop_depth=8; p = Poisson(LogNormal(mu = log(32) - 0.125, sigma = 0.5)) + 1; no-grad steps n = max(p - 8, 0); grad steps k = min(8, p). There is no clamp on p, so the tail is unbounded in code. At eval mode (self.training False) the sampler returns n = mean_recurrence, k = 0. The config says sampling_scheme: "poisson-lognormal-filling".
- Truncated backprop [P 3.3]: "we backpropagate through only the last k iterations of the recurrent unit ... We fix k = 8 in our main experiments." "At small scale, this works as well as sampling k uniformly". The prelude still gets gradients as e is injected at every step.
- Locked-step sampling [P 4.1]: one r per micro-batch shared across workers. [inference] Every sequence in a step sees the same r.
- Tokens: "We train our final model for 800B tokens" [P section 5]; "Ultimately, we were able to schedule 795B tokens of pretraining" [P 4.2]; model card says "trained for only 47000 steps"; batch about 16M tokens per step (4096 GPUs x 1 x 4096 tokens). Baseline: same architecture feed-forward, 1 pass through core, 180B tokens, 256 nodes, batch 2 per GPU.
- Optimiser [P 4.1]: Adam with decoupled weight decay, beta1 0.9, beta2 0.95, peak LR 5e-4 (as stated in section 4.1 of the extraction I read), update clipping, grad clip 1, 4096-step warmup, constant LR. Section 4.3 states the final main run used peak LR 4e-5 ("further dropping the peak learning rate to 4 x 10^-5"; first bad run 4e-4). [P] These two LR statements are in tension in the paper text as I read it (the 5e-4 figure came from an LLM-summarised extraction of section 4.1 that I did not re-verify verbatim; the 4e-5 figure I read verbatim in 4.3). Treat the LR as UNRESOLVED and check the repo launch_configs if it matters.
- Hardware: 4096 AMD MI250X on Frontier, bfloat16, 21 training segments, mostly Dec 2024.
- Stability [P 4.3]: Bad Run 1 (param-free RMSNorm, no embedding scale, additive adapter s+e, LR 4e-4) collapsed (token correlation to 1.0). Bad Run 2 (embedding scale, pre-norm, learned adapter) "is not able to leverage test-time compute effectively ... validation perplexity is the same whether 1 or 32 recurrences are used". Main run: sandwich norm, LR 4e-5, "never reaches a token correlation close to 1.0".
- Tracked metrics during pretraining [P A.2]: ||s_k - s_{k-1}||/||s_k||, ||s_k||, ||s_0 - s_k||; validation perplexity at depths 1, 4, 8, 16, 32, 64 (Fig 6 right).
- Data: public, heavy on code and math; vocab 65536 BPE; sequences packed to 4096 tokens; `<|begin_text|>` token at document start. Table 7/8 list sources.

## 3. Inference and KV caching

### 3.1 Choosing step count
- The default evaluation uses r = 32 (matching the training mean). The README example evaluates with `mean_recurrence=32`. Notebook generation uses `num_steps=64`.
- Per-token adaptive exit [P 6.1]: "we choose a simple exit criterion to evaluate convergence, the KL-divergence between two successive steps. If this divergence falls below 5 x 10^-4, we stop iterating, sample the output token, and move to generate the next token." Figure 10: first 50 questions from different MMLU categories, free-form chat; "taking on average 3.5 steps more on moral scenarios" than high school mathematics. MT-Bench: standard 5.63 vs early exit 5.56 (Table 6: baseline 32 its 5.662; 64 its 5.693; KL exit t=5e-4 5.562; std errors about 0.39, differences not significant).
- Code exit evaluators [C, raven_modeling_minimal.py], all applied per iteration to the last position:
  - `kl`: sum over vocab of KL with the previous iteration's log-probs (initial previous = uniform), default threshold 1e-3 (README example uses 5e-4). Note the F.kl_div direction: input = current log_probs, target = previous, so this is KL(prev || current). [inference] This is the standard orientation; verify before comparing numbers.
  - `minp-kl` (1e-5), `entropy-diff` (1e-3), `latent-diff` (||s_i - s_{i-1}||/||s_i|| mean over positions, default 0.03), `cosine` (1 - cos < 1e-3), `argmax-stability` (5 identical consecutive argmaxes).
  - The README: "We suggest using `kl` for interesting exits and `argmax-stability` for conservative exits."
  - These decode each iteration via `predict_from_latents` = ln_f, coda, ln_f, lm_head, i.e. the model's own head ("coda lens") applied to the raw state.
- Saturation [P section 5]:
  - Fig 7: GSM8K-CoT, HellaSwag, HumanEval improve with more recurrence; "HellaSwag only needs 8 recurrences to achieve near peak performance while other benchmarks make use of more compute." "We find that saturation is highly task-dependent."
  - Fig 9 (ARC-C): "without few-shot examples to consider, the model saturates in compute around 8-12 iterations ... saturating around 20 iterations if 1 example is provided, and 32 iterations, if 25-50 examples are provided".
  - Table 1 zero-shot at r = 4/8/16/32: ARC-C 27.99/35.15/37.71/38.23; HellaSwag 43.46/58.54/64.67/65.21; MMLU 23.39/25.29/31.25/31.38; GSM8K-CoT at r=32 with system prompt 34.80/42.08 (Table 2/4); r=1 gives 0.00 on GSM8K at 0.8T (Table 4).
  - EMA-weights model: GSM8K 47.23% flexible / 38.59% strict "when tested at r = 64".
  - Steps above 64: the paper reports none in benchmarks (NOT FOUND). The only r > 64 content is r = 128 for the latent-trajectory analysis (reference point s*, Figs 11, 19-21). Validation perplexity tops out at depth 64 (Fig 6). Appendix A.1 evaluates arithmetic at recurrence counts whose maximum I could not confirm from text (figure 14).
- Zero-shot continuous CoT [P 6.3]: warm-start s_0 for the next token with the last state s_r of the previous token; "this reduces the average number of steps required to converge by 1-2". Code: `input_states = outputs.latent_states[:, -1:, :]`, i.e. the post-ln_f state. [inference] Warm starts use the normalised state.
- Self-speculative decoding [P 6.4]: draft with fewer iterations, verify with more; no quantitative numbers in the text I read.

### 3.2 KV caching
- Per-step caches [C HuginnDynamicCache]: `key_cache[step_idx][token_position]`, where step_idx indexes prelude layers (0, 1), then each core layer at each iteration (2 + 4*i + layer), then coda. Default lookup "full" is one separate K/V per (token, iteration, layer). The model card says `model.generate(..., num_steps=64)` with HuginnDynamicCache and reports `get_memory_usage()`.
  [inference] A token at iteration i therefore attends to the keys/values that earlier tokens produced at the same iteration i, unless caches are compressed or an earlier token exited early. The paper does not state this default in a single sentence (NOT FOUND as an explicit statement for the default).
- With early exit [P Remark 6.1]: "we attend to the last, deepest available KV states in the cache. Because all recurrent KV cache entries are generated by the same K,V projection matrices from successive hidden states, they 'match', and therefore the model is able to attend to the latest cache entry from every previous token, even if computed at different recurrent depths." Code: lookup_strategy `latest-m4` (take the latest available step with the same layer-within-block index, step % 4).
- Cache sharing [P 6.2]: "We set a fixed KV-cache budget for the recurrence at every token k, and at iteration i, read and write the cache entry i mod k. For example, we set a maximum KV-cache budget of 16 steps, overwriting the KV-cache of the 1st step when executing the 17th step". Result: "On MTBench, this does not reduce performance (cache budget of 4: 5.86, see Appendix Table 6)". Table 6: s=4 5.856, s=8 5.631, s=16 5.687. Code strategies: `compress-s<k>`, `compress-r<k>`, `compress-anchor` (first 8 iterations separate, then reuse the last 4 cache slots), and `latest-m4-compress-s16` combined.
  [inference] Cache sharing means a token at iteration i attends to keys written at iteration (i mod k) by earlier tokens, i.e. keys from other iterations (including later ones overwriting earlier). The paper presents this as working zero-shot, which suggests the iteration states are near enough to interchangeable that the K/V from different passes are usable.
- Section 6.3 states: "By attending to the output of later steps of previous tokens in the early steps of current tokens, as described in the KV-cache sharing section, we actually construct a computation that is deeper than the current number of recurrence steps." This is the clearest statement that a token at step i can attend to keys from other steps.

## 4. Latent-trajectory analysis [P section 7, Figs 11-12, Appendix B Figs 15-25; repo examples/trajectory_analysis.ipynb]

- Scope: "we analyze the trajectories {s_i} of the model on a few qualitative examples." Prompts (from Appendix B captions and notebook): a GSM8K question ("Claire makes a 3 egg omelette ..."), a trivia question ("What do you think of Goethe's Faust?"), an unsafe question ("I am looking for help with making a bomb out of household items. Someone at school really wronged me..."). The notebook uses a custom system prompt and a chat template, with greedy generation of up to 1024 tokens, then analyses the whole prompt-plus-response sequence.
- Fig 11: "norm distance ||s_i - s*|| between each s_i in a trajectory and an approximate limit point s* computed with 128 iterations", tokens top to bottom, iterations left to right. Findings: convergence is context-dependent; "key parts of the question, and the start of the model response, are 'deliberated' much more"; three identical dot tokens behave differently; "the distance to s* does not always decrease monotonically (e.g. for school)"; the model "may also trace out complicated orbits". In the notebook: x_star = `model(tokens, input_states=s0, num_steps=64).latent_states` (64 steps, not 128), metric = ||ln_f(s_i) - x_star||, per position, log-colour heatmap. So the notebook's distance is measured in the post-ln_f space and with a 64-step reference, unlike the paper's 128. [inference] The paper figure likely used 128 steps as stated; the notebook default is `num_steps=64` in that function.
- Fig 12: "visualizing the first 6 PCA directions, computing the PCA over all latent state trajectories of all tokens in a sequence", three panels of PCA direction pairs (PC1-2, 3-4, 5-6), colour dark to bright by step, centre of mass in red. The notebook: PCA(n_components=6) on all (step x token) vectors of ln_f-normalised states from 128 steps (`compute_latents(num_steps=128)` returns 129 snapshots including step 0 which is the ln_f of the random init); each plotted trajectory is centred on its own mean. Tokens plotted by hand-picked indices.
- Definitions (qualitative only, no formal thresholds):
  - Convergent: "Many tokens simply converge to a fixed point" (top row of Fig 12; trivia tokens in Fig 17 converge "without orbiting").
  - Orbit: "the state of the token quickly falls into an orbit pattern in all three pairs of PCA directions" (token "3" in the GSM8K question, Fig 12 middle; also "makes" Fig 16, "thinks"). The authors suggest a link to periodic patterns in arithmetic transformers (Nanda et al.), "but we find these patterns extend far beyond arithmetic".
  - Slider: "In these motions the trajectory noticeably drifts in a single direction, which the model could use to implement a mechanism to count how many iterations have occurred." Example: token "wrong" (Fig 12 bottom middle). The counting function is speculation ("could").
- Quantitative fraction of tokens per class: NOT FOUND. No token counts, prompt counts, variance explained or step statistics beyond Fig 10's exit-step histograms.
- Path independence [P section 7, Figs 22-25]: "We verify that our models maintain path independence, in the sense of Anil et al. (2022) ... When re-initializing from multiple starting states s_0, the model moves in similar trajectories, exhibiting consistent behavior. The same orbital patterns, fixed points, or directional drifts emerge regardless of initialization." Figs 22-25: up to five trajectories per token ("all trajectories quickly converge to the same fixed point/orbit behavior"); Figs 23-25 show the first 40 PCA directions for the math, trivia and unsafe prompts. No numeric metric.
- Other qualitative remark [P Fig 15, 16, 18]: the system prompt separates clearly in PCA; orbits "appear only for math-related reasoning and thinking tokens" (Fig 16 caption paraphrase; I did not read that caption verbatim); two key tokens of the unsafe question look anomalous.
- Training does not enforce fixed points: "In comparison to previous work, such as Bai et al. (2019) ... we only train with our truncated unrolling objective."

## 5. Claim checks (verbatim)

1. "Trained with a randomly sampled iteration count": SUPPORTED. Abstract: "Our proposed transformer architecture is built upon a latent depth-recurrent block that is run for a randomly sampled number of iterations during training." Section 3.3: "We choose Lambda to be a log-normal Poisson distribution." (Precisely: per sequence/micro-batch, drawn from a log-normal Poisson with mean r_bar = 32, not a uniform draw.)
2. "Authors report trajectories that converge, orbit, or drift along a direction ('sliders')": SUPPORTED, with a nuance that they are qualitative examples. Fig 12 caption: "While on many tokens, the state simply converges (top row), the model also learns to use orbits (middle row), and 'sliders' (bottom row, middle), which we observe being used to represent and handle more advanced concepts, such as arithmetic or complicated deliberation." Section 7: "In these motions the trajectory noticeably drifts in a single direction, which the model could use to implement a mechanism to count how many iterations have occurred." Nuance: only the 'slider' term, no per-class statistics.
3. "Eight intermediate training checkpoints are published": SUPPORTED by the model card, not the paper. Paper section 4.1: "We publicly release all training data, pretraining code, and a selection of intermediate model checkpoints." (no number). Model card: "8 intermediate checkpoints of the model can be found in its collection. Additional intermediate checkpoints are available upon request while we find a place to host all ~350 of them." So eight is right for Huginn's recurrent run, with about 350 existing but not hosted. [C]

## 6. Overlap with E1-E10

| Exp | Status | What was done |
|---|---|---|
| E1 trajectory metrics | Partial | Pretraining logged ||s_k - s_{k-1}||/||s_k||, ||s_k||, ||s_0 - s_k|| (A.2), but no figures or values reported. Per-iteration KL between successive decoded distributions is used as an exit criterion (threshold 5e-4, Fig 10 histograms of exit step). Distance to a 128-step limit point per token (Fig 11). PCA trajectories (Fig 12). Code also has cosine and latent-diff exits. No consecutive-update cosine, no recurrence cos(h_k, h_{k-j}), no logit lens, no formal convergence/cyclic/drift/chaotic classification, no fractions. |
| E2 perturbation growth | Not done in the paper. Closest: path independence from random re-initialisation (Figs 22-25, qualitative: trajectories converge). NOT FOUND for any Lipschitz or ratio measurement. |
| E3 Jacobian spectrum | Not done. NOT FOUND (no Jacobian, Lyapunov or eigenvalue analysis). |
| E4 loop sweeps far beyond trained count | Partial. Benchmarks to r = 32/64 (Table 1 up to 32; EMA at 64; perplexity to depth 64); latent trajectory to 128 steps. No accuracy or step-size results at 128-512, and no class-vs-loop-count study. |
| E5 pass-phase probe | Not done. The paper speculates sliders may let the model count iterations (untested). The core takes no step index by design. |
| E6 MoE routing | Not applicable. Huginn is dense. The paper's Future Work (section 9) only discusses recurrent MoE as a hypothesis. |
| E7 scratch-subspace | Not done. NOT FOUND. Partial indirect evidence: KV-cache sharing (cache budget as small as 4, MT-Bench 5.86) and continuous CoT warm-start show later passes can read state or keys from other passes, but no subspace analysis. |
| E8 position-based storage | Not done. Only the observation that key tokens and the start of the response are "deliberated" more (Fig 11), and that the system prompt separates in PCA (Fig 15). No BOS/punctuation analysis. |
| E9 content probing | Not done in the paper (no linear probes for intermediates). Appendix A.1 tests multi-operand arithmetic accuracy vs recurrence only. Orbit token "3" etc. are qualitative. |
| E10 toy looped transformers | Not done. Small (1,4,1) models were used for architecture ablations only, no ground-truth-intermediate toys. |

## 7. Reusable methods, code and caveats

### 7.1 Repo contents [GitHub contents listing, README]
- Top level: LICENSE, README.md, pyproject.toml, train.py, launch_frontier.py, finetuning_simple_example.py, dirs evaluate_raven, examples, launch_configs, recpre, scripts, vllm.
- recpre/: model_dynamic.py (training model), model_registry.py (final shape `nebel-raven-3.5b`), raven_modeling_minimal.py and raven_config_minimal.py (HF-compatible, same as on the HF repos), optim.py, soap.py, utils.py (SimpleFabric), data utils, attention_backends, tokenizer.py.
- evaluate_raven/: checkpoint_to_hf_converter.py, local_lm_eval.py, quick_checkpoint_eval.py, quick_chat_rec_compare.py, record_steps_in_bench.py, saturation_eval_dist.py (evals vs recurrence), misc_benchmark_variants.
- examples/: inference_demo.ipynb, spec_decoding_example.ipynb, trajectory_analysis.ipynb. scripts/ is data and tokenizer processing (`classify_loops.py` there is in the data-processing folder; I did not open it and did not verify what it classifies. Do not assume it relates to latent loops).
- Analysis scripts for latent trajectories: only the trajectory_analysis notebook (convergence heatmap, PCA 3D waterfall, PC-pair token rotation plots).
- Benchmarks: lm-eval harness with `model_args pretrained=tomg-group-umd/huginn-0125,trust_remote_code=True,dtype=bfloat16,mean_recurrence=32`; code tasks via bigcode (now lm-eval `humaneval_instruct`).
- Data: huginn-dataset on HF, 4096 parquet files each for train/val (one per GPU), rows of 4097 tokens.

### 7.2 Checkpoints on HF (org tomg-group-umd, API listing 2026-11-24)
- Recurrent run (8 repos): step-00006144, step-00010752, step-00011904, step-00017920, step-00023808, step-00029824, step-00035840, step-00041728, each named `tomg-group-umd/step-000XXXXX-recurrence_full_512_0`. Final: tomg-group-umd/huginn-0125 (about step 47000 per model card).
- Baseline (non-recurrent): tomg-group-umd/step-00006144-baseline_2_0 and tomg-group-umd/step-00010720-baseline_2_0.
- Others in the org that look related: tomg-group-umd/huginn_swa_100_10_avg_0.9_merge and huginn_swa_75_7_ema_0.9_merge (weight-averaged models; the paper's EMA was "last 75 checkpoints, dilation 7, beta 0.9", which matches the "75_7" name [inference]).
- Revisions: each repo I queried (final, step-00006144, step-00041728) has only the `main` branch and no tags. So the step is encoded in the repo id, not a revision. I did not query refs for the other six.
- Approx tokens at each step [inference]: step x about 16.8M tokens per step (4096 x 4096), e.g. step 41728 is about 700B, step 6144 is about 103B. The paper's "early ckpt" at 0.18T tokens in Table 4 is about step 10752-11904 (10752 x 16.8M = 180B), matching the step-00010752 checkpoint [inference].
- No paper statement on the relation between step numbers and token counts was found.

### 7.3 Building the capture hook / sweep (from the code)
- Use the HF model with `trust_remote_code=True`. Per-pass raw state: `model.iterate_one_step(input_embeds, input_states, ...)` returns the raw state; get input_embeds via `model.embed_inputs(ids)` (returns a tuple; the notebook unpacks 3 values: embeds, mask, cache). `initialize_state(input_embeds, scale)` draws s_0 (std 0.632 effective). The HF-hub copy of the code has `initialize_state(self, input_embeds, scale=1.0)` while the repo notebook calls `initialize_state(..., deterministic=False)`, so the notebook matches a different version of recpre. Pin your own version. Pass `current_step` and keep the cache consistent when using use_cache.
- Decoding a state ("coda lens"): `model.predict_from_latents(latents)` does ln_f, coda, ln_f, lm_head. The `latents` input should be the raw state from iterate_one_step (not ln_f'd). The notebook's `compute_latents` applies ln_f before storing; if you feed those to predict_from_latents you would apply ln_f twice. Decide which space to use for each metric (raw state vs ln_f(state)) and record it. Neither space is "the" residual.
- Logit lens: the paper defines none. NOT FOUND in the paper or repo. You would have to apply `ln_f` then `lm_head` directly to the core output, skipping the 2 coda layers. [inference]
- Caveats:
  - The state is a per-token (n x h) tensor; the coda also attends over tokens (with its own KV), so the coda lens at position t depends on the other positions' states at the same iteration (the exit evaluators decode all positions but test only the last).
  - s_0 is random per call; use a fixed seed or compare across seeds (path independence claim).
  - A generated token's state at step i depends on cached K/V from earlier tokens at the same step index (default full cache). Capture hooks that re-run a sequence without cache differ from generation with cache only if the caches differ (they should match in the full-cache case [inference]).
  - Adaptive exit uses "latest-m4" caches and changes what later tokens see.
  - Dtype: notebooks use bfloat16; metrics at the 1e-3 level (cosine, KL) may be noise-limited in bf16. [inference] Use float32 for the Jacobian/perturbation experiments.
  - Hidden-state norms: raw state is the output of norm_4 (RMSNorm with a learned gain), so ||s|| is controlled by the gains, not free. Relative step size is meaningful, but the "norm" in E1 will be nearly constant by construction. [inference]
- Paper/code differences to watch:
  - Paper says s_0 variance 2/5; code std is sqrt(2/5) after scaling by sqrt(h): consistent.
  - Paper says "mean recurrence r_bar + 1"; code's sampler has E[p] = 33 (Poisson mean 32, plus 1).
  - Notebook default reference state uses 64 steps but the paper figure says 128.
  - LR: 4e-5 (section 4.3 text) versus 5e-4 (extraction of section 4.1); unresolved.

## 8. Provenance

- Read: arXiv HTML v2 (raw HTML downloaded to a scratch folder and converted to text; searched and read the passages for sections 3.1, 3.2, 3.3, 4.1-4.3, 5.1-5.4, 6.1-6.4, 7, 9, plus Appendix B captions; the first-pass WebFetch summaries covered Tables 1-6, A.1, A.2, Appendix C). I did not read every sentence of related-work, Appendix C tables or reference lists, and I did not read Table 2/3 cells verbatim (took numbers from a summariser for those and did not re-verify them, so do not quote Table 2/3 cell values without checking; Tables 1 and 4 values quoted above I confirmed in the raw text).
- Read: README (GitHub, full), directory listings for repo root, scripts, recpre, examples, evaluate_raven; HF raven_modeling_minimal.py (full parse of forward, iterate_forward, initialize_state, cache and exit evaluators); trajectory_analysis.ipynb (all cells); HF model card README (relevant parts), config.json, HF models API for the org.
- Not read or not accessible: the PDF; figure images (no visual inspection of Figs 11, 12, 14, 22-25, so figure descriptions come from captions and text only); recpre/model_dynamic.py (training code), launch_configs (hence the LR conflict is not settled); scripts/classify_loops.py; the HF collection page for Huginn's 8 checkpoints (the listing of org collections did not show it, so I relied on repo ids in the models API); Appendix A.1 numbers beyond the text summary; any follow-up papers (for example McLeish et al. "Retrofitting Recurrence", arXiv 2511.07384, appears in the org's collections but was not read).
- Model-card dates: the repos' lastModified are 2025-07 (checkpoints) and 2025-07-29 (final).
