Versions read: 2609.19934 v1 (HTML), 2604.11791 version not stated by the page (HTML), 2610.23036 version not stated (HTML), 2609.01924 version not stated (HTML). All read through a fetch tool that returns model-summarised page text, so "quotes" are as relayed by that tool; the ones marked (paraphrase) were not verbatim. Tail ends of 2609.19934, 2604.11791 and 2609.01924 were fetched with an offset; images/figures were not readable.

# A. 2609.19934 (Beyond Depth Truncation)

## A1
**Answer:** Yes, Table 6 ("Perturbation response"), columns Model | Type | Per-Iteration Noise Ratio | Participation Ratio. Huginn-0125 = 0.892 (Recurrent, 32 steps; participation ratio 95%). Others: Qwen2.5-Math-1.5B (dense, 28 layers) 1.011 / 90%; Sona +1,000 sampled steps (8 applications) 1.053 / 69%; Sona pretraining 40k (8 applications) 1.067 / 78%; Sona +1,000 fixed steps (8 applications) 1.069 / 76%; Qwen3-1.7B (dense, 28 layers) 1.060 / 90%.
**Where:** Section 8 "Dynamics of Recurrence", "Perturbation Response", Table 6.
**Quote:** "A ratio below 1 indicates perturbation attenuation and contraction towards a fixed point; above 1 indicates perturbation amplification. ... Huginn is the sole exception."

## A2
**Answer:** Only partly stated. Gaussian noise, norm = 10% of state norm, injected into "an intermediate application"; tracked ratio ||delta(g)||/||delta(0)|| across subsequent applications; 100 documents for Sona, 40-60 for Huginn and dense transformers. NOT FOUND: which iteration, which token positions, how many further iterations, which norm (L2 not stated), how the per-iteration ratio is derived from the series (e.g. geometric mean), aggregation over prompts, which dataset. The appendix protocol was searched (appendices A, B, C of the tail) and had no description.
**Where:** Section 8 "Perturbation Response"; Table 6 caption.
**Quote:** "We inject Gaussian noise with norm matching 10% of state norm into an intermediate application" ; "Evaluated on 100 documents for Sona, 40-60 for Huginn and dense transformers." (the ratio formula was relayed by the tool, not verbatim)

## A3
**Answer:** Defined as ||x(g) - x(g-1)|| / ||x(g-1)||. The numbers reported under that metric are for the fixed-depth Sona model (0.26, 0.35, 0.40, 0.33, 0.29, 0.39, 0.52, 0.41; non-monotonic), not Huginn. For Huginn the paper reports (Figure 5 caption) update norms decaying "from 0.92 to 0.019", and (Section 8 "Explaining Huginn's Empirical Resilience") "beyond iteration 16, update magnitudes fall below 0.03." Note that the Huginn numbers come from update norms, and it is unclear if they are the relative metric.
**Where:** Section 8 "Gate Magnitudes Do Not Measure What They Seem"; Figure 5; Section 8 "Explaining Huginn's Empirical Resilience".
**Quote:** "The proper metric is relative update magnitude ||x(g)-x(g-1)||/||x(g-1)||." ; "In Huginn, update norms decay exponentially from 0.92 to 0.019." ; "beyond iteration 16, update magnitudes fall below 0.03."

# B. 2604.11791 (Mechanistic Analysis of Looped Reasoning LMs)

## B1
**Answer:** Appendix D.1, Algorithm 1 (pseudocode relayed in paraphrase). Input: per-token series of cosine similarity of each recurrence's residual stream to the final one (for norm series the tests are mirrored), over the last n recurrent firings (final firing excluded); 128 recurrences total. Steps: (1) subtract least-squares linear fit; (2) Hann window, RFFT magnitude, drop DC bin, dominant bin k*, amplitude A = 4*M_k*/n; (3) classify, first match wins: FIXED POINT if at least rho*n samples have s_i >= 1 - tau (norm series: s_i <= tau); ORBIT if A >= tau/2 and (k*+1)/n >= 2/n (peak-to-peak >= tau, at least two cycles); SLIDER if fitted slope g > tau/n (rise of at least tau over the window; negated for norm series); UNKNOWN otherwise. Parameters tau = 0.05, rho = 0.9, set manually by visual inspection (absolute rates depend on them). The specific window length n was NOT FOUND as a number.
**Where:** Appendix D.1.
**Quote:** "We set threshold tau=0.05 and fixed-point fraction rho=0.9." ; "output residual stream after each of 128 recurrences is compared to the final residual stream." (paraphrase)

## B2
**Answer:** GSM8k test set, 128 recurrences; total token/example counts NOT FOUND. Huginn-0125, % of tokens (Table 3: Non-FP / Orbit / Slider / Unknown): Long Persona 0.14/0.13/0.00/0.01; Long Persona (Padded) 0.05/0.02/0.02/0.01; No System Prompt 0.02/0.01/0.01/0.00; Short Math 0.01/0.00/0.00/0.00. % of examples with at least one such token (Table 4): Long Persona 2.81/2.50/0.15/1.06; Padded 0.83/0.23/0.61/0.15; No System Prompt 0.76/0.53/0.15/0.08; Short Math 0.45/0.38/0.08/0.00. Retrofitted Llama: 0.00% non-FP at token level; 0.08% of examples with orbits (no system prompt). The footnote-1 "vast majority of tokens reach a fixed point" sentence was relayed by the first fetch but not confirmed on the second.
**Where:** Appendix D, Tables 3 and 4.
**Quote:** Table 3: "Percentage of tokens exhibiting each behavior type, by model and system prompt." Table 4: "Percentage of examples exhibiting each behavior type at least once on any question token, by model and system prompt."

## B3
**Answer:** Spectral radius of the recurrent-block Jacobian: Huginn-0125 0.24, Retrofitted Llama 0.48, Retrofitted TinyLlama 0.45, Retrofitted OLMo-2 0.52. Caveat (as relayed): the linear analysis only holds for Parcae/retrofitted models since Huginn normalizes the residual stream. Controlled Parcae 140M sweep uses scalar rho = 0.25, 0.5, 0.75, 1.0 (plus learned); rho = 1.0 gave drifting stages and degraded extrapolation. Figure 6 right panel (spectra) not readable.
**Where:** Section 3.2; Section 5; Appendix C "Isolating Stability Experiments".
**Quote:** "have spectral radius 0.24, 0.48, 0.45 and 0.52 respectively" ; "we instead replace this matrix with a single scalar rho"

# C. 2610.23036 (Towards Looped Models Done Right)

## C1
**Answer:** Metric: top-1 expert identity for the same token and physical layer at adjacent iterations. Mean switch rate 49.4%, every transition nonzero. Model: 500B-token Huginn-style MoE checkpoint (12 recurrent layers, 8 iterations, 25 experts, top-2 routing). Chance baseline: NOT FOUND (note that with 25 experts uniform chance of a top-1 switch would be about 96%, my arithmetic, not in the paper). The number is not in the main text; Section 4.3 only says Figure 11 shows top-2 activation distributions vary across iterations.
**Where:** Appendix C.
**Quote:** "Across adjacent iterations, the mean top-1 expert switch rate is 49.4%, and every transition has a nonzero switch rate." ; "The switch statistic compares the top-1 identity for the same token and physical layer at adjacent iterations."

## C2
**Answer:** Iteration 1 runs normally; iterations 2-8 reuse its top-2 expert indices, mixture weights recomputed from current hidden state. Six benchmarks, change in accuracy points: MMLU (57 subjects) -11.2, ARC-Easy -9.6, BoolQ -8.7, ARC-Challenge -8.3, PIQA -1.5, COPA -1.0. No per-task accuracy table in the text (Figure 12 only). Seeds: NOT FOUND (Section 5 mentions multi-seed replication as future need).
**Where:** Section 4.3, Figure 12, Appendix C.
**Quote:** "forcing iterations 2-8 to reuse the expert identities selected at iteration 1 reduces accuracy on all six evaluated tasks (Figure 12)." ; "The drop is largest on MMLU (-11.2 points), ARC-Easy (-9.6), BoolQ (-8.7), and ARC-Challenge (-8.3); PIQA and COPA decrease by 1.5 and 1.0 points."

# D. 2609.01924 (Looped Transformers under the Jacobian Lens)

## D1
**Answer:** Huginn-0125, n = 28 answers. Single-direction (argument concept) ablation, Appendix B Table 8: all interfaces 17/28 (61%); early interface only (second-to-last lens window) 28/28 (100%); last interface only 17/28 (61%); answer-token direction, all interfaces 0/28; unrelated-word control 28/28 (100%). Ten-direction pursuit-subspace ablation, Appendix E Table 11: all interfaces 1/28 (4%); early only 27/28 (96%); last only 0/28; random-atom control, all interfaces 26/28 (93%). Main text says ten-random-atom control leaves 87-97% intact on every model. Per-recurrence ablation sweep: NOT FOUND; the paper says a sweep over test-time recurrence count "remains future work."
**Where:** Section 7.2; Appendix B Table 8; Appendix E Table 11.
**Quote:** "Ablating the last window alone is exactly equivalent to ablating every window (17/28 kept in both conditions)." ; "For Huginn, the last window alone is as destructive as all windows together (0/28 vs. 1/28 kept)," ; "the second-to-last window remains a null (27/28)."

## D2
**Answer:** Attenuation: injected embedding scaled by alpha from onset recurrence k on; alpha <= 0.25 destroys output at every onset, 0/8 prompts recover baseline next token even when only the last four of sixteen recurrences are attenuated; alpha = 0.75 nearly harmless (7-8/8). Lens trace (alpha = 0, k = 8): answer rank holds through recurrence 7 (median 11), then 2,749 at recurrence 8 and about 40,000 afterwards (this trace detail came from the first fetch only). Swap: injected embedding replaced by that of a matched-length prompt differing by one word, both directions, from recurrence k (three pairs, k up to 12): output flips to the new answer in all 30 configurations. Old answer's rank decays within about 2 recurrences, new reaches near rank 1 within about 4 (first fetch only). A pure "cut" (alpha=0) is covered by attenuation; separate cut results NOT FOUND. Caveat from authors: nothing attributes persistence to the injection path specifically.
**Where:** Section 4.5 "The input-injection path".
**Quote:** "destroys the output at alpha<=0.25 for every onset" ; "0/8 prompts recover the baseline next token even when only the last four of sixteen recurrences are attenuated." ; "to the new input's own answer in all 30 configurations, including k=12."

## D3
**Answer:** Authors conclude recomputation from the injected input, not storage.
**Where:** Section 4.5 closing interpretation; Section 8 Conclusion.
**Quote:** "The state is therefore best described as continuous recomputation from the injected encoding with a ~2-recurrence memory, not a memory buffer." ; "content does not survive even one recurrence beyond its last refresh" ; Conclusion: reads and writes work only within a "~2-recurrence horizon of a lens's own target."
