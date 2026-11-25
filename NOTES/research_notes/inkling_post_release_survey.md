# Inkling 2 Mini and TML-d24-varloop-research: post-release survey (2026-11-17 to 2026-11-24)

Compiled 2026-11-24. Method: researcher.md loop (search, fetch, verify). Fetched pages were summarised by a small model (WebFetch), so quotes marked "verbatim" are as returned by that tool and should be spot-checked against the source before publication. Items marked [secondary] could not be traced to a primary source. Items marked [inference] are mine.

Date anomaly: several fetched pages carry dates of 2026-11-25 (HF discussion #53, GitHub repo timestamps, one interpretune sub-issue). These post-date "today" (2026-11-24). Probably a timezone/clock effect; flagged, not corrected.

## 1. Official architecture and training documentation

Primary: Thinking Machines blog, https://thinkingmachines.ai/news/inkling-2-mini/ (release 2026-11-20). No separate paper or technical report found (see section 6). The Hugging Face blog (https://huggingface.co/blog/inkling2mini) and transformers docs add implementation detail.

Architecture (blog, verbatim as extracted):
- "The two middle blocks run three times, while the first and last blocks each run once." (24 layers in four blocks of six; builds on Universal Transformers, arXiv 1807.03819.)
- Passes read earlier passes via attention residuals (Kimi Team, arXiv 2603.15031): "each layer reads the outputs of the earlier blocks and learns its own mix of them." Every pass starts from the prelude's output; passes 2 and 3 also read the previous pass's middle-block output, called the "message".
- Loop gate: a learned gate merges the previous loop's message with the prelude's output. It initially blocks the whole message, "which makes each loop start the same as in a non-looping model," then gradually increases the message gain. The gate "allows us to introduce looping during training in a stable manner."
- Blocks 2 and 3 share weights, "giving 48 layer applications per token from 24 stored layers."
- Looping the middle 12 layers beat looping the last 12 on 27 of 28 evaluations. At training step 2,000 the no-loop baseline needed 1.51-1.91x the compute of the middle loop to match loss (1.24-1.36x for last-loop). Looped version over 50% more compute-efficient on the unpruned scaling ladder.
- Pass count: no standalone rationale for 3. Blog says "Inkling 2 Mini only supports a fixed number of looping passes." Supporting evidence given elsewhere: no-CoT gains flatten beyond three passes; CoT token efficiency has diminishing returns after three; varloop RL was run only at three passes.
- Convergence/oscillation: the blog does not discuss it (NOT FOUND in blog).
- Interpretability: blog says TML is working with NDIF to make the models accessible, and "Goodfire has early access".

Monitorability experiments in the blog (use varloop model): no-CoT time horizon (Think Fast, arXiv 2606.07157) 16 s at one pass to 37 s at three, then flat; N-Hop Lookup improves out to ten loops; at five passes CoT is under half the length of one pass (1,661 vs 3,703 tokens); LinuxArena "no clear trend with the number of looped passes"; conclusion "at this scale we do not see a meaningful reduction in the monitorability of their reasoning."

HF blog implementation detail (https://huggingface.co/blog/inkling2mini, 2026-11-20):
- Layers 0-5 and 18-23 run once; core layers 6-17 run three times, 48 visits. "Each visit keeps its own KV and short-convolution state."
- During passes 2 and 3 each core layer attends over two residual blocks from the previous pass; "Four rank-64 gates mix the messages into the query, key, value, and MoE inputs."
- Variable loop: `text_config={"loop_num_passes": 2}` in `from_pretrained`. HF blog says varloop with 1 or 2 passes is faster but "outputs may be slightly lower quality"; authors "tested it but did not evaluate it in depth". No hooks API described in this blog.

Model card Inkling-2-Mini (https://huggingface.co/thinkingmachines/Inkling-2-Mini): "The middle 12 layers run three times with shared weights."; 26.4B total, 3.4B active, 5.4B effective active; "each extra pass through the looped layers adds about 1.0B effective active parameters"; checkpoint about 20 GB mixed NVFP4/MXFP8. API metadata: model-00001-of-00001.safetensors 19,526,019,168 bytes; dtype counts F32 247,848, BF16 1,927,217,664, F8_E4M3 4,076,863,488, U8 20,384,317,440 (total 26,388,646,440). Repo created 2026-11-17, last modified 2026-11-24 (https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini).

transformers implementation (source read, main branch, not a release; fetched 2026-11-24):
- Config (https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/configuration_inkling2_loop.py): `loop_layer_index_start=6`, `loop_layer_index_end=18`, `loop_num_passes=3`, `loop_gate_rank=64`; a `loop_config` dict maps `core_start`, `core_end`, `num_passes`, `gate_rank` onto these. No `is_varloop` field found in this file (your brief says `loop_config.is_varloop` exists; I could not see it in the config file; may live in checkpoint config.json - NOT VERIFIED).
- Modular file: later passes run `for loop_idx in range(1, loop_num_passes)` restarting from pre-loop states; `Inkling2LoopMessageAttentionResidual` builds four messages (q, k, v, MLP) with zero-initialised learned queries; gate rule "(1 - forget_gate) * hidden_states + message_gate * message", low-rank, float32. KV cache gets a per-pass copy of loop-layer caches. `_can_record_outputs` records `hidden_states` (via `total_num_hidden_layers`), attentions and `router_logits`; the forward returns only last_hidden_state and cache, so per-pass states must come via the recorder (indexing across passes unverified).
- Docs: transformers `docs/source/en/model_doc/inkling2_loop.md` says the varloop checkpoint's "architecture is identical" and "Fewer passes are faster, while more passes improve quality."

## 2. The varloop research model (card facts, verbatim)

Source: https://huggingface.co/thinkingmachines/TML-d24-varloop-research (as extracted 2026-11-24; the extraction tool paraphrased some parts).
- Purpose: "TML-d24-varloop-research is a multimodal research model that accepts text and image inputs and generates text outputs." "We are releasing it with open weights to support research on looped models."
- Loop counts: "it was trained with 1 to 5 passes through the looped layers, sampled in a 1:2:6:2:1 ratio"; then post-trained with 3 passes. Blog: "trained with between one and five looping passes."
- Setting passes: card states "the number of loops in this model can be chosen at inference time" but (per extraction) gives no framework setting; HF blog gives `text_config={"loop_num_passes": N}`; nnsight blog says varloop runs 12 + 12 x loop_num_passes visits and was "evaluated up to 10" passes.
- Warning: model "may behave unpredictably at pass counts other than 3."; card notes 3 passes dominated training, so other counts may understate achievable results.
- Accuracy vs passes (card Section 5, 1/2/3/4/5 passes; Inkling 2 Mini for reference):
  - ARC-AGI-2 (Public): 0.8 / 12.2 / 22.1 / 20.3 / 27.1 (Inkling 2 Mini 51.3)
  - BrowseComp: 29.4 at 1 pass to 71.0 at 5 (Inkling 2 Mini 76.0); intermediate values not extracted
  - SWEBench Verified: 56.3 / 76.5 / 78.7 / 79.3 / 79.6 (Inkling 2 Mini 79.2)
  - Other benchmarks in the table were not extracted; fetch the card for the full table. Non-monotonic: ARC-AGI-2 dips at 4 passes.

## 3. Third-party analyses and experiments

Overlap key: E1 trajectory, E2 perturbation, E3 Jacobian, E4 pass sweep, E5 pass-identity, E6 routing per pass, E7 scratch subspaces.

3.1 Goodfire, "Interpreting Inkling 2 Mini", https://www.goodfire.com/research/interpreting-inkling-2-mini (you are reading it). Links found on it: NDIF Looped Lens Challenge (http://ndif.us/looped-lens-challenge) and related Goodfire posts; no code, datasets or SAEs linked. Topics (one line each, from my extraction): contribution decomposition of each layer's input to earlier layers/loops (13,233 tokens, 400 FineWeb docs); weight-space alignment of MoE down-proj neurons with attention reader vectors; massive outlier coordinate d_2027 across loops; attention to earlier-loop blocks; logit/tuned/J/coda-lens comparison across loops (1,250 FineWeb docs). Overlap: E1 (partial), E7 (partial), E5 (not directly).

3.2 NDIF/nnsight, "Opening the box of Inkling 2 Mini using nnsight and NDIF", Zikai Wang, Jaden Fiotto-Kaufman, NDIF team, 2026-11-20, https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/. Both models via remote white-box access. Visit indexing `tracer.iter[k]`; message bank calls 0-11 are pass 2; patching needs active block, completed blocks and messages edited together. Headline: on "The capital of France is", no logit-lens readout surfaces " Paris" before visit 35; over 100 CounterFact prompts, top-1 agreement with final prediction 1.00 for the mixed readout after last layer, 0.88 for the other two, at or below 0.31 across looped middle blocks, near zero at each new pass start. Includes patching, steering, gradient examples (nnsight==0.8.3, transformers>=5.24.0). Overlap: E5/E7 tooling, E1 (indirect).

3.3 NDIF Looped Lens Challenge, https://ndif.us/looped-lens-challenge (phase one opens 2026-11-23; update 2026-11-24). Competition to "build the lens that best reads Inkling 2 Mini"; up to 10 of 48 visits per prompt; LLM-judge scoring; leaderboard ndif-looped-lens-challenge.hf.space; code github.com/ndif-team/looped-lens-challenge. No prizes found on page.

3.4 speediedan, interpretune issue #1168, 2026-11-23/24, https://github.com/interpretune/interpretune/issues/1168. Lens for the challenge. Leaderboard: starter logit lens 0.654, v1 0.680, v2 0.739 (read two positions, later disallowed); one-position entries 0.654/0.680/0.683. Notes untrusted NDIF keys cannot read parameters or run backward; remote request about 30 s vs about 0.3 s local; batched remote shifts about 5% of top-10 tokens; MoE input must be read from different streams on message vs non-message visits. States "about 20 GB in NVFP4 and 53 GB in bf16" and that a bf16 load across two 32 GB GPUs matched NDIF decodes [unclear whether 53 GB bf16 is a load-time dequantisation or a community file]. Overlap: E7, E5 tooling.

3.5 d0rbu, looped-mechanisms, created 2026-11-22, https://github.com/d0rbu/looped-mechanisms. "Layer- and pass-resolved activation capture and benchmark evaluation for the two looped Thinking Machines Lab checkpoints." Dashboard covers benchmark accuracy, activation Gaussianity, cross-loop distances, loop classifiers, activation projections, layer distillation. README reports NO numbers (results in dashboard/results.json, not read). Overlap: E1 (cross-loop distances), E4 (benchmarks), E5 (loop classifiers). Closest prior work to your plan; worth reading the dashboard.

3.6 DavidFlorez, looped-latent-language-es, 2026-11-23, https://github.com/DavidFlorez/looped-latent-language-es. Varloop, P in {1..5}; Wendler-style 5-shot es->fr, es->ca translation; per-pass coda lens, unrolled logit lens; 150 nouns. README gives no numbers (NOTES.md/results not read). Overlap: E4, E7-ish.

3.7 MFaiqKhan, tml-varloop-pareto-benchmark, 2026-11-23, https://github.com/MFaiqKhan/tml-varloop-pareto-benchmark. Varloop IQ4_NL GGUF, HumanEval+ 35 longest problems, temp 1.0, one sample, 2x T4. Pass@1 at 1x-5x: 62.9, 71.4, 71.4, 77.1, 74.3 (%); decode tok/s 49.9, 18.9, 12.4, 9.9, 8.2. Author caveat: N=35, one task = 2.86 pts. Overlap: E4.

3.8 Andrei Karpuszonak (miktam), HF discussion #5 on varloop repo, 2026-11-23/24, https://huggingface.co/thinkingmachines/TML-d24-varloop-research/discussions/5 ; write-up https://localfirstai.eu/posts/2026-11-23-more-loop-passes-more-right-answers/ ; kit https://github.com/miktam/local-first-ai/tree/main/tasks/chronos/exp_062_inkling_reader_arm. 96 tool-using decisions, IQ4_NL, llama.cpp b12631, temp 0. Correct of 96 at 1-5 passes: 79, 88, 92, 95, 94. Tokens: 103,468; 99,653; 94,947; 98,384; 90,303. Pre-registered claim (3 passes <= 75% of 1-pass output) failed. Words/sentence 7.62 (1 pass) vs 6.31 (5 passes). Failures from 3 passes up are cut-off turns at the 2,048 cap. Author disclosed AI-written kit. Overlap: E4. Note: both these sweeps run 4-bit GGUF, not the NVFP4 reference.

3.9 infosave (Oleg Kirichenko), HF discussion #4 on varloop repo, 2026-11-23, https://huggingface.co/thinkingmachines/TML-d24-varloop-research/discussions/4 ; cortiq engine https://github.com/infosave2007/cmf ; weights https://huggingface.co/infosave/TML-d24-varloop-research-cmf. q4tp 15.12 GB build, `--loops N` runtime switch. WikiText-2 perplexity at 1-5 passes: 9.930, 9.627, 9.239, 9.231, 9.218; f32 reference 9.784 (1), 9.134 (3), 9.118 (5). Perplexity gains saturate after 3 passes (9.239 to 9.218 for 3 to 5). Overlap: E4 (perplexity, a stability-adjacent signal).

3.10 Yang Hu (yanghu819), LoopBridge, 2026-11-24, https://github.com/yanghu819/loopbridge. Adapter decoupling prefill loop count m from decode loop count n. Includes plain pass-count sweep on varloop (teacher 3/3, 2/2, 1/1) on 5 benchmarks (GPQA, LCB v6, MRCR 512K, GraphWalks 256K, LongBench v2 1M): 5-Bench 73.5 (3/3), 68.2 (2/2), 40.8 (1/1). Training-free 3/1 = 40.8. On Inkling 2 Mini teacher 3/3 = 66.2; LoopBridge 3/2 v2 = 58.3. Runs in vLLM (Day-0). No 4 or 5 pass row in README. Overlap: E4; also shows prefill-loop state can be consumed by fewer decode loops (relevant to E5-style questions).

3.11 brandonmusic "Flare" checkpoint and rtx6kpro Discord summary, 2026-11-22, https://github.com/local-inference-lab/rtx6kpro/blob/main/daily-summaries/2026-11/2026-11-22.md [secondary, community Discord summary]. Reports varloop NVFP4/MXFP8 build at 1M tokens, GPQA Diamond 81.3% (one run), perplexity "within 0.18% BF16". Not loop-internals.

3.12 Hacker News thread (see section 4b).

No Jacobian/eigenvalue, fixed-point/oscillation, perturbation-growth, routing-per-pass or activation-patching study with published results was found (see section 6). The nnsight blog contains patching examples but no published study results.

## 4. Hugging Face discussions of note

4a. Repo thinkingmachines/Inkling-2-Mini: 53 discussions as of fetch (API https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini/discussions; #1-#3 from page 1). Relevant:
- #51 "Increasing num_experts_per_tok at inference time, is this supported?" (Schestex, 2026-11-24, open, no replies visible). Asks about top-k 9/10, route_scale=8.0, and "Does the routing support the change across all three loop passes?" Overlap: E6.
- #23 "Pls release cheap mech interp tools to monitor this model" (john1248, 2026-11-21): asks for j-lens/NLA tooling; no staff reply visible.
- #39 "Inkling Hasn't Achieved True Adaptive Looping Yet" (wxjmodel, 2026-11-23): proposes adaptive halting; BeachML points to varloop; no loop experiments.
- #45 "Looping" (darkmatter2222) and #48 "Keep looping" (jacktang): agentic/generation repetition, not architectural loops. Not relevant.
- #42 MS-MoE 16 GB MacBook (Sadanie); #36, #20, #26, #29 and others: serving recipes (RTX 3090/5060 Ti/Intel B70/DGX Spark). Memory facts: HF blog says fits 32 GB; community claims 16 GB Macs, 24 GB GPUs (unverified by me).
- #1 "Declare the dtype at the top level of config.json" (Quentin Gallouedec, 2026-11-20, merged PR); #2 "nvfp4" (closed).
- #21, #7, #16: tool-calling and repetition behaviours ("stuck repeating 'actually let me act'") - possible loop-adjacent behaviour but not analysed.
- Threads on CPU/non-NVIDIA loading: llama.cpp GGUF (#43 missing link), Apple MLX (#11, #28), Intel (#29, #37, #46), AMD (#27). Practical but no technical analysis of NVFP4 conversion fidelity beyond the HF blog statement that IQ4_NL converts NVFP4 to another 4-bit format.
- No thread found on transformers bugs specific to the loop implementation; no thread on bf16 dequantisation (title scan; not all bodies read).
- Staff presence: PRs merged by TML/HF accounts (#41 marstin-thinky, #49 SaylorTwift) are eval-table edits only.

4b. Repo thinkingmachines/TML-d24-varloop-research: 7 discussions (https://huggingface.co/api/models/thinkingmachines/TML-d24-varloop-research/discussions): #7 PR tool-call display (Long Lian, merged), #6 eval results PR (Nathan Habib, merged), #5 pass sweep (3.8), #4 cortiq (3.9), #3 eval table PR (Martin Ziqiao Ma, merged), #2 C++20/CUDA ingestion on RTX 5090 (Alexander Mozhaev), #1 IQ4_NL GGUF tool-calls bug in llama.cpp (Andrei Karpuszonak, closed).

4c. Hacker News https://news.ycombinator.com/item?id=50581260 (read in full by a small model, two chunks). No Thinking Machines or Goodfire staff identified. Substantive points: coder543 - looping "increases the size of Inkling 2 Mini's KV cache because the looped layers don't share KV between loops" (consistent with the transformers code reading above); stymaar - high token counts undercut "cutting token output" claim; reissbaker - looping helps reasoning not memorisation (citing TML framing); NiloCK - fixed rerun is not adaptive "loopy"; nico - looping an existing model "added compute but no ability" (layers not trained for it); dofm - queried 5.4B effective figure, estimated about 13.2B equivalent activations (3.4+4.4+5.4); gok - varloop lets you configure thinking per token at run time. No fixed-point/convergence discussion. montroser relays a Reddit note from developers: "is looped, which allows more depth at the same parameter count". All user comments, low evidential weight.

## 5. Tooling and full-precision weights

Interpretability tooling
- nnsight 0.8.3 + NDIF remote access supports both models, per-pass reads and patching (nnsight blog, 3.2). Backward/parameter reads need "trusted" key (3.4).
- transformers: `_can_record_outputs` for hidden_states, attentions, router_logits (source read; per-pass indexing unverified). No official hook/intervention API documented beyond that. Docs page model_doc/inkling2_loop.md exists.
- Goodfire: published page only; no tooling released that I found.
- Looped Lens Challenge repo github.com/ndif-team/looped-lens-challenge (not opened); interpretune looped-lens component merged (PR #1207, #1210 per issue).
- TransformerLens: NOT FOUND for Inkling. SAEs/transcoders: NOT FOUND (search returned none). Published activation dataset: NOT FOUND (d0rbu stores artifacts in repo; unread).
- Inference engines with per-pass control: llama.cpp (`inkling2_loop` arch; ggml-org GGUFs for both models), vLLM, cortiq `--loops N`, Rust/Metal community engines (tiny random-weight oracle builder in colibri: https://github.com/JustVugg/colibri/blob/main/c/tools/make_tiny_inkling2_loop.py; tiny-random/inkling-2 on HF).

Full-precision weights
- Official: only the NVFP4/MXFP8 checkpoint (above). The API for the official repo lists no bf16 sibling and no other thinkingmachines repo. A full-precision release from TML: NOT FOUND (searched the model API, HF blog, model card).
- Community: tbmod/Inkling-mini-bf16 appears to be a trimmed version of the earlier "Inkling" model, not Inkling 2 Mini (search snippet only). HF search for Inkling-2-Mini listed no repo clearly tagged as a bf16 dequantisation; pipenetwork/Inkling-2-Mini-MLX-bf16 has bf16 in its name but 4-bit tags (conflict, unresolved); DavidAU Heretic V2-AGI models carry a bfloat16 tag (fine-tune/abliteration derivatives, not faithful dequantisation). interpretune says a bf16 load occupies about 53 GB [likely on-the-fly dequant in transformers; [inference]]. So: no verified faithful bf16 dequantisation repo found; to get bf16 expect to dequantise yourself.
- Community full-precision/other formats for varloop: Xylolabs MLX and GGUF, ggml-org GGUF (26,070,385,152 params), YuCollection copy (details from a secondary dataset).

## 6. Things searched for and not found

- Official technical report/paper/arXiv paper from Thinking Machines on the architecture: NOT FOUND (checked blog, HF card, HF blog, search). Only the blog post.
- Convergence/oscillation testing in official docs: NOT FOUND in the blog.
- How shipped count of 3 was chosen: no direct rationale; only indirect evidence (section 1).
- Jacobian/eigenvalue analyses; fixed-point/cycling classification; perturbation-growth studies; pass-identity probes or ablation; routing-per-pass analyses; scratch-subspace studies; activation-patching results: NOT FOUND (searched web, GitHub repo search, HF discussions titles, nnsight blog, Goodfire page index). Not a guarantee: d0rbu repo dashboard and DavidFlorez NOTES.md were not read and may contain such results, and I did not search LessWrong, Alignment Forum or arXiv listings directly (searches returned only a general fixed-point-reasoner paper, arXiv 2606.18206, not about Inkling).
- LessWrong/Alignment Forum posts on Inkling: NOT FOUND via web search (not exhaustively searched).
- SAE/transcoder releases, TransformerLens support: NOT FOUND.
- Staff comments on HN/HF threads: NOT FOUND.
- Threads on bf16 dequant, transformers loop bugs, CPU NVFP4 loading with technical depth: none found by title scan; only discussion #1 (dtype config fix) touches transformers.
- Unread but promising: github.com/ndif-team/looped-lens-challenge, d0rbu dashboard, https://dev.to/amananandrai/loop-transformers-thinking-deeper-without-getting-bigger-glm-54-inkling-2-mini-501m [secondary], https://github.com/tpurtell/cuteafd/issues/2701, https://github.com/OpenAgentsInc/openagents/blob/main/psionic/docs/targets/inkling.md, HF discussions bodies not fetched (#53, #52, #42).

## 7. Provenance

Tools: WebFetch (page-to-markdown with a small summariser model), WebSearch, `gh search code/repos`, HF public JSON API. About 30 calls, over the 15-call guideline given the breadth of the brief. All fetches 2026-11-24. No downloaded files executed; no personal or project information sent in requests. Primary sources: thinkingmachines.ai blog, HF model cards/APIs/discussions, transformers source, GitHub repos of authors. Weak/secondary: HN comments, mindstudio/dev.to/imasters articles (not used for facts), Discord summary (3.11), radar-huggingface-dataset descriptions (Spanish auto-generated summaries). Extraction caveats: summariser noted it could not reproduce some pages verbatim (discussions #4, #5); numbers come from its tabulations and should be rechecked against the pages before citing in a paper.
