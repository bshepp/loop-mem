# Background papers: 2406.16254 (Confidence Regulation Neurons) and 2310.07325 (DLA adversarial example / GELU-4L erasure)

Method note: both papers were read in full from the arXiv HTML (LaTeXML) versions, downloaded with curl and converted to text (equations recovered from MathML alttext). Section/figure references are to those versions. Figures themselves were not viewed; numbers that appear only in figures are marked NOT FOUND (in text). [inference] marks my own inferences.

---

# PAPER 1: arXiv 2406.16254, "Confidence Regulation Neurons in Language Models"

## 1. Bibliographic
- Title: Confidence Regulation Neurons in Language Models
- Authors: Alessandro Stolfo*, Ben Wu*, Wes Gurnee, Yonatan Belinkov, Xingyi Song, Mrinmaya Sachan, Neel Nanda (*equal contribution)
- Venue: NeurIPS 2024 (per the brief; the HTML page itself shows only arXiv metadata)
- Version read: arXiv v2, 08 Nov 2024 (HTML, latest). https://arxiv.org/abs/2406.16254v2 , https://arxiv.org/html/2406.16254
- Code (per paper footnote 2): https://github.com/bpwu1/confidence-regulation-neurons

## 2. Models and setup
- Models: GPT-2 Small and LLaMA2 7B in main text (Sec 1 footnote 1); GPT-2 Medium, Pythia 410M and 1B, Phi-2, Gemma 2B in Appendix F ("Pythia 160M" with/without dropout in App E). Token-frequency analysis: Pythia 410M main, GPT-2 Small and Pythia 1B in App G. Models up to 7B ("across a range of models, up to 7 billion parameters", abstract).
- Only final-layer MLP neurons studied ("our study focuses on the final-layer MLPs due to their direct path to the final LayerNorm and unembedding", footnote 3, Sec 2).
- Weight pre-processing (App C): fold LayerNorm gamma/beta into W_in; centre reading weights; centre writing weights W_out and beta_out; centre the unembedding W_U (softmax translation invariance). So the SVD is of the centred W_U.
- Data: C4 for all experiments; The Pile only for Pythia token frequencies; OpenWebText 500M-token subset as proxy for GPT-2 (App D, App G fn 10). Effect measurements on 256-token sequences: 100 sequences for GPT-2 and Pythia 410M, 50 for Phi-2 and GPT-2 Medium, 30 for LLaMA2 7B and Gemma 2B (App D). Sec 3.2 states mean activation computed over "a dataset of 25600 tokens from the C4 Corpus".

## 3. What was demonstrated (method + numbers + where)

### 3a. Definition and identification of the effective null space
- Matrix: SVD of the unembedding W_U (Sec 3.3: "we compute the singular value decomposition (SVD) of the unembedding matrix"). Centred W_U per App C. [inference: W_U is the d_model x vocab map; the paper does not state the orientation.]
- Threshold: there is NO formal numeric threshold on singular value magnitude. GPT-2 Small: visual observation "a sharp drop to values close to 0 around index 755" (Sec 3.3; d_model=768, vocab 50,257). The operational null space is then the span of the bottom-k right singular vectors, V0^T := <V^T_{:,d_model-k}, ..., V^T_{:,d_model}> (Sec 3.4).
- k per model:
  - GPT-2 Small: k = 12 (Sec 3.4, "with k=12"). Index 755 of 768 would be roughly 13 dims [inference; consistent with k=12 but the paper does not tie the two numbers].
  - All other models (GPT-2 Medium, Pythia 410M/1B, Phi-2, Gemma 2B), and the LLaMA2 7B panel (Fig 2f; the main text does not state k for LLaMA2): App F says "rho is computed by considering the the bottom 1% W_U singular vectors as null space". [inference: 1% of d_model; I did not look up d_model per model, and the paper gives no per-model dimension counts.] Per-model null-space dimension counts: NOT FOUND beyond the above (GPT-2 Small k=12; others "bottom 1%"). Singular-value spectra for the other models are not described in text.
- Identification of entropy neurons: high weight norm AND low variance of normalised logit attribution (Eq. 3; "variance of the normalized projection" of w_out onto vocab space via W_U), Sec 3.1, Fig 2a. In GPT-2 Small the paper says six entropy neurons were analysed (Sec 3.2: "six selected entropy neurons against ... 100 randomly selected neurons"; Sec 6.1 "six entropy neurons in GPT-2 Small"). Names given for these: 11.584, 11.2378, 11.2123, 11.2910, 11.2870 (and a sixth not listed in text I read).
- Neuron-to-null-space: cosine similarity between each neuron's output weights and the singular vectors of W_U: "all the entropy neurons write almost exclusively to directions within the effective null space" (Sec 3.3, Fig 2d). rho_i = ||V0^T w_out^(i)|| / ||w_out^(i)|| (Sec 3.4). Specific rho values per neuron: NOT FOUND in text (figure only).

### 3b. Separating direct from LayerNorm-mediated effect (exact procedure; Sec 3.2, Eqs 4-6, Fig 2b-c)
- Total effect TE(i): mean-ablate neuron i (set activation to its mean over a reference subset; mean computed over 25,600 C4 tokens), with the final LayerNorm recomputing normally. TE = expected absolute change in loss.
- Direct effect DE(i): same mean ablation, but "preventing the LayerNorm denominator from varying", i.e. the LayerNorm scale is frozen at its value from the clean run (the paper says "constraining the LayerNorm scaling coefficient to remain constant"). Footnote 4: softmax omitted "for readability" in equations.
- Mean ablation (not zero, not resample). Reference: random neurons (100 random neurons as baseline): no significant difference between TE and DE for random neurons; "for entropy neurons ... in some cases the direct effect represents only a small fraction of the total effect" (Sec 3.2, Fig 2c).
- LayerNorm-mediated fraction = 1 - DE(i)/TE(i) (Sec 3.4). The authors deliberately use this rather than an indirect effect, because a large indirect effect could flag high-norm neurons with large direct effects (fn 5).
- Correlation shown: neurons with largest rho have largest LayerNorm-mediated effect (Fig 2e, GPT-2 Small, k=12; Fig 2f LLaMA2 7B; Fig 7 other models). Correlation coefficient or counts: NOT FOUND in text.
- LayerNorm-mediated share of entropy neurons' effect: about 80% in GPT-2 Small, LLaMA2 7B and Phi-2; about 40% in Pythia and Gemma (App A), or "around 30-40%" (App F). Note these two appendices differ slightly (40% vs 30-40%).
- Entropy effect: entropy neurons change output entropy with little change in prediction (Fig 1: mean ablation of final-layer neurons across 4000 tokens). Clip-ablation of GPT-2 Small neuron 11.2378 during induction: up to 70% reduction in entropy (Sec 6.1, Fig 5b); 20% in natural induction (App H.1).
- Token frequency neurons (Sec 4) use an analogous procedure: freeze the logit component along the centred log-unigram direction (Eq. 7) in place of freezing LN scale.

### 3c. Evidence on whether the null space is a product of training (important)
- The only comparison offered is App E / Fig 6: Pythia 160M trained with vs without dropout on the residual stream: "the singular values of the model trained with dropout are generally lower"; "the difference in singular values between the two model versions is larger for the ~10 smallest values". Dropout-trained model has a subspace with "substantially reduced impact on the logits". This is described as a hypothesis validation ("We hypothesize that ... significantly affected by the application of dropout").
- NO comparison with random matrices, with the initial (step-0) matrix, or with training checkpoints is reported. I found no such experiment in the main text or any appendix (searched for "initiali", checked all appendices). So "training produces" is argued only by (i) the sharp drop in the trained spectrum, (ii) high-norm neurons persisting despite weight decay, (iii) the dropout comparison. [inference: absence of a control against init/random means incidental structure (e.g. rank/near-degeneracy of embeddings, or anisotropy) is not excluded by the paper.]
- Related literature cited: Cancedda [10] associates bottom singular vectors of W_U with attention sinks (Sec 3.4, Sec 7).

## 4. What was only hypothesised
- That entropy neurons' role is calibration/confidence regulation (inferred from high norm despite weight decay; "this leads us to infer ... may play a calibration role, as hypothesized by Gurnee et al.", Sec 1).
- That dropout causes a larger null space and that this encourages entropy neurons (App A: "which we hypothesize may encourage the formation of entropy neurons"; App E "does not rule out the existence of entropy neurons in models trained without dropout"). Single model pair (Pythia 160M).
- That model architecture/training hyperparameters explain variation in LN-mediated share (App A: "We believe ... may explain these inconsistencies. ... we do not explore these factors in detail").
- Induction head -> entropy neuron signal: "preliminary evidence" of an internal 'induction-has-occurred' signal (Sec 6.2, App I); intermediate components unidentified (App I.2: "We leave a more thorough investigation of this potential circuit to future work").
- Hedging interpretation: loss on confident-wrong tokens (Fig 4) is a correlational/ablation interpretation.
- Stated limitations (App A): only two component types, final-layer only, entropy as a rough proxy for confidence, no precise confidence definition, effects vary across models, not tested on QA/reasoning.

## 5. Claim checks (verbatim)

Brief wording: "training preserves an effective null space of the unembedding".

SUPPORTS (the paper does use "preserve" language, in two places):
- Sec 3.3: "This observation indicates a remarkable phenomenon within the model: the training procedure optimizes the weights to preserve what effectively functions as a null space within W_U. This finding is striking, as it suggests that the model deliberately limits its representational power by projecting a set of residual stream directions onto a small neighborhood of the 0-vector."
- Sec 3.1: "Since the optimization of the model's weights preserves these high-norm low-composition neurons (that are expensive in terms of weight decay penalty [48]), it is likely that these neurons are important and exert their effect through a different mechanism than directly modifying the logits."
- Sec 1 (contributions): "we find that the model learns a low-rank effective null space for the unembedding that entropy neurons write to, and the final LayerNorm scale is used to calibrate the output logits."

QUALIFIES:
- Sec 3.3: "We hypothesize that there is a subspace of the residual stream with an unusually low impact on the output that entropy neurons write onto." (framed as hypothesis; test = SVD + cosine similarity).
- App E: "We hypothesize that the presence of a null space in the model's unembedding matrix W_U is significantly affected by the application of dropout [66] during training." and "However, this does not rule out the existence of entropy neurons in models trained without dropout."
- App A: "we discovered that the application of dropout during training leads to the emergence of a larger null space (Appendix E), which we hypothesize may encourage the formation of entropy neurons."
- Sec 3.4: "In particular, we define the effective null space of W_U as the space spanned by its bottom k singular vectors" with "k=12" for GPT-2 Small and App F "the bottom 1% W_U singular vectors" for other models.

CONTRADICTS: nothing directly contradicts it, but there is no control showing the null space is absent at initialisation/for random matrices (none found), and App A says the effect "varies" across models.

Verdict: "training preserves an effective null space" is close to the paper's own wording in Sec 3.3 ("the training procedure optimizes the weights to preserve what effectively functions as a null space") and so is not an over-reading of the text. However it is an interpretive claim supported by observation of the trained spectrum plus one dropout comparison; the paper provides no init/random-matrix baseline. Safe citation: "the authors observe a sharp drop in W_U singular values (GPT-2 Small near index 755 of 768; k=12 used) and argue training maintains it; dropout comparison in Pythia 160M is the only causal-ish evidence". Also note the paper's claim is "effective null space" (small singular values, not zero), and it is about the unembedding W_U, not a linearisation of downstream layers.

## 6. Methodological lessons and caveats
- Direct vs mediated: freeze the normalisation scale (denominator) at clean-run value during the intervention; compare TE vs DE against random-neuron baselines (100 random neurons). Use mean ablation over a reference distribution. The same template works for any mediator (token-frequency direction frozen in Eq. 7).
- DLA is blind to norm-mediated effects: contribution (2) in Sec 1, Sec 3.2 ("conventional analyses... fail to account for the normalization effects").
- Do not use the indirect effect as the diagnostic; use 1-DE/TE and independent weight-space signature (rho) (fn 5).
- Null-space size is threshold-dependent (k=12 for GPT-2 Small, "bottom 1%" elsewhere); no principled cut-off is given. Any project using "weak singular-value tail" should state and sweep its cutoff. [inference]
- Relevance to project's architecture (RMSNorm + logit soft-cap):
  - RMSNorm: paper's only statement, fn 6 (Sec 3.4): "LLaMA actually uses RMSNorm [80] which differs from LayerNorm in the absence of re-centering and bias term. However, our experimental procedure is not affected by this difference." LLaMA2 7B (RMSNorm) shows the effect (about 80% LN-mediated share). Models without a final normalisation: NOT FOUND / not discussed. The mechanism relies on a final scale normalisation existing.
  - Logit soft-cap (e.g. Gemma 2-style tanh cap): NOT FOUND, not discussed; Gemma 2B (v1, no cap [inference, not in paper]) was studied. A soft-cap makes the logit effect of a norm change nonlinear, so the DE/TE decomposition would need to freeze scale and treat the cap as part of the downstream path. [inference]
  - The paper studies final-layer neurons only, writing to the residual stream read by the final norm+unembedding. It does not study residual directions that later layers (or a later loop pass) read; it says nothing about reuse of the null space by other components. In fact the null-space directions are used for their effect on the norm, i.e. they ARE "read" by the final normalisation (the scale uses the whole residual including the null-space component). [inference] This means that "low read by unembedding" does not imply "unread by output path"; norm reading must be controlled in the project's ablations.
  - Centring (App C) makes W_U's SVD ignore the all-ones direction; RMSNorm has no such centring. [inference]
  - Non-GPT-2 models differ in LN-mediated share (30-40% Pythia/Gemma vs 80%), so the null space is not equally "functional" everywhere.
- Mean-ablation caveat: ablating an activation to its mean changes norm; they handle this explicitly by freezing the scale for the direct effect.
- Induction analysis uses BOS ablation (attention redirected to first token) and mean attention-output ablation as complementary "remove token-specific content while retaining generic signal" controls (Sec 6.2, App I.2): mean-ablation retained activations (~9 -> ~8) while BOS ablation dropped them to ~4, so a mean ablation can preserve a coarse signal and under-estimate dependence. Useful pitfall for mean vs resample choice. [inference on applicability]

## 7. Provenance
- Read in full: all main text, Appendices A-I (through I.3 start) from https://arxiv.org/html/2406.16254 (v2). Last part of Appendix I.3 (DFA results discussion) after the point "taking the dot product of the output of each component ... after applying LayerNorm" was not read in detail and is not relevant.
- Not accessed: figures (numeric values in Fig 2d-f, Fig 6, Fig 7 not visible), supplementary code. Venue (NeurIPS 2024) taken from the brief, not verified from the page.

---

# PAPER 2: arXiv 2310.07325, "An Adversarial Example for Direct Logit Attribution: Memory Management in GELU-4L"

## 1. Bibliographic
- Title: An Adversarial Example for Direct Logit Attribution: Memory Management in GELU-4L
- Authors: Jett Janiak, Can Rager, James Dao, Yeu-Tong Lau (equal contribution; all independent affiliation)
- Version read: arXiv v4, 14 Dec 2024 (HTML, latest), CC BY 4.0. https://arxiv.org/abs/2310.07325 , https://arxiv.org/html/2310.07325
- Acknowledgments: work produced during ARENA 2.0 and MATS Spring 2023; used Neel Nanda's GELU-4L and TransformerLens.

## 2. Models and setup
- Model (Sec 2.6): GELU-4L (Nanda 2022): GPT-2-style transformer, 4 layers, learned positional embeddings, layer normalization, GELU MLP, separate (untied) embedding and unembedding, d_model = 512, trained on 22 billion tokens (80% web text, 20% Python code). Number of heads per layer: the text says layer 2 has 8 heads ("6 out of 8 attention heads in layer 2"); total/other specs NOT FOUND.
- Residual stream positions (Sec 3.1): resid_pre_0, resid_mid_L (after attention in layer L), resid_post_L (after MLP).
- Data: random samples from the model's training data: 300 samples for projection ratios (Sec 3.1), 30 samples with top-2 predictions at every position for DLA correlation (Sec 3.4), 300 patched examples for adversarial prompts (Fig 5).
- Single model, single head (L0H2) (Conclusion).

## 3. What was demonstrated (method + numbers + where)

### 3a. Erasure definition and metric (Sec 2)
- Three steps: "(1) A writing component adds its output to the residual stream. (2) Subsequent components read this information to perform their function. (3) An erasing component removes the writing component's output from the residual stream, by reading it and writing out a negative version." (Sec 2)
- Projection ratio (Eq. 1; formula not rendered in the HTML text, described as "the proportion of vector [a] present in vector [b]"): measured with one vector set to residual-stream activations at each layer and the other the output of a given head/MLP (Sec 2.1); for erasers, one vector is the writer's output and the other other components' outputs (Sec 2.2). [inference: the standard form is (a·b)/(b·b), i.e. a scalar projection of the residual onto the writer's output normalised by the writer's norm squared, which fits "close to 1 = fully present"; the formula itself is NOT FOUND in the text I extracted, verify against the PDF before quoting it.]
- Causality (Sec 2.3): activation patching with zero ablation of the V-composition path: for an erasing head, compute its value vectors from a residual stream where the writer's output is set to zero (subtract L0H2's output from the value input of L2H2). Only the V-input is modified; the query/key inputs are not.

### 3b. (i) Erasure results
- Writer: L0H2 (Sec 3.1). Projection ratio of residual onto L0H2 output: about 0 at resid_pre_0, about 1 after L0H2 writes (resid_mid_0) and stays close to 1 until resid_post_1; between resid_post_1 and resid_mid_2 "attention heads appear to remove the information that L0H2 originally wrote, resulting in a much smaller projection ratio, close to 0." (Fig 1)
- Erasers (Sec 3.2, Fig 2): "6 out of 8 attention heads in layer 2, numbered 2 to 7, have consistently negative projection ratio"; in aggregate "responsible for erasing 90.7% of the output of L0H2". Footnote: distribution of projection ratio between the sum of erasing-head output and L0H2: quantiles 25% = -1.128, 50% = -0.907, 75% = -0.700.
- Only attention heads of layer 2 are named as erasers; MLPs/other layers: Fig 2 covers components in layers 1-3; text claims only layer 2 heads. Other erasers: "We note that the projection ratio goes down after layer 2, suggesting that components in subsequent layers are involved in the erasure as well" (Sec 3.3) but not identified (NOT FOUND).
- Causal dependence (Sec 3.3): with V-composition patched, projection ratio after layer-2 attention is 0.91 (patched) vs 0.12 (clean), "indicating that around 85% of the erasure in layer 2 is dependent on V-composition." In Fig 3 the erasing heads' median projection ratio goes close to zero when patched.
- The erasure is conditional on the writer being present (it depends on reading L0H2's output); it is not a fixed bias. Unit is median over samples/positions (Fig 1 shows medians and 25th/75th quantiles).

### 3c. DLA failure (Sec 3.4, 3.5)
- Sec 3.4: DLA contributions to the top-2 logit difference from L0H2 and from the layer-2 erasing heads (DLA applied only to the part of the erasers' output attributable to V-composition with L0H2, via difference between normal run and run with L0H2 output zeroed; Sec 2.4): r = -0.702; best-fit slope -0.613 "indicating that on average, the erasing heads remove about 61% of L0H2's apparent contribution to the final logits, as measured by DLA." (Fig 4)
- Sec 3.5 adversarial examples: tokens " bottom", " State", " __", " Church" whose unembedding directions align with L0H2's output; prompts: "It's in the cupboard, either on the top or on the" (top-2 " bottom"/" top", logit diff 1.07); "I went to university at Michigan" (" State"/" University", 1.89); "class MyClass:\n\tdef" (" __"/" get", 3.02); "The church I go to is the Seventh-day Adventist" (" Church"/" church", 0.94). Patching L0H2's input with randomly sampled unrelated text (same number of tokens, 300 examples) leaves its DLA-measured logit difference unchanged: "we conclude that L0H2 does not directly contribute to the model predictions in prompts 1 to 4, despite significant DLA values." As a control, four other heads with highest DLA for the respective prompts were "severely affected by the patch, as expected" (Fig 5 bottom).
- Authors' recommendations (Conclusion): test effects across varied prompts, "particularly those with different correct next token completions, as averaging over many prompts can cancel out spurious results", and complement DLA with activation patching "to measure both direct and indirect effects".

### 3d. (ii) Reuse
- NOT DEMONSTRATED. The paper does not show that the freed direction is subsequently written to by, or read by, other components for other content. All experiments track a single writer (L0H2), its erasure, and DLA. No analysis of what occupies the L0H2 direction after erasure, no measurement of residual-stream "bandwidth" or occupancy, no test that capacity is the reason for erasure.

## 4. What was only hypothesised
- Memory management as a motivation comes from prior work: "Prior work suggests that language models manage the limited bandwidth of the residual stream through a 'memory management' mechanism, where certain attention heads and MLP layers clear residual stream directions set by earlier layers." (Abstract); "The authors speculated that some model components perform a memory management role, clearing residual stream dimensions set by earlier components to free some of this bandwidth." (Sec 1, re Elhage et al. 2021).
- The authors' own claim is narrower: "Our study provides concrete evidence for this erasure phenomenon in a 4-layer transformer, identifying heads that consistently remove the output of earlier heads." (Abstract). They do not claim to have shown the purpose (freeing bandwidth) or reuse.
- Why L0H2 is written then erased: NOT FOUND (what L1/MLP-0/1 read it for in the interim is not analysed, step (2) of their definition is assumed, not shown).
- Generalisation: "our study focused on a single model and a specific attention head. Further research is needed to determine the extent to which these phenomena generalize across different model components and model sizes." (Sec 4)

## 5. Claim checks (verbatim)

Brief wording: "components erase earlier outputs; freed subspace reused".

Half (i), "components erase earlier outputs": SUPPORTED, narrowly (one head, one model). Quotes:
- "We find that 6 out of 8 attention heads in layer 2, numbered 2 to 7, have consistently negative projection ratio, implying that they are writing to the residual stream in the direction opposite to L0H2. In aggregate, they are responsible for erasing 90.7% of the output of L0H2." (Sec 3.2)
- "...indicating that around 85% of the erasure in layer 2 is dependent on V-composition." (Sec 3.3)

Half (ii), "freed subspace reused": NOT SUPPORTED by this paper's results. Closest text (motivation only):
- "The authors speculated that some model components perform a memory management role, clearing residual stream dimensions set by earlier components to free some of this bandwidth." (Sec 1, attributing to Elhage et al. 2021)
- Their own contribution list is: "Defining erasure, a form of memory management in transformer models and proposing projection ratio, a metric for quantifying erasure; Presenting a concrete example of erasure in a 4-layer transformer; Demonstrating that DLA can yield misleading results when erasure is present." (Sec 1). Reuse of the freed subspace is not among them.
- The paper calls the phenomenon "a concrete example of memory management" (Conclusion) although what is shown is erasure only; citing it as evidence of reuse would be an over-claim.

## 6. Methodological lessons and caveats
- Measure persistence of a component's output across the residual stream with a projection ratio at every residual checkpoint (resid_pre/mid/post), with medians and 25-75% quantiles over hundreds of samples.
- Establish the reading by an eraser causally: zero-ablate only the V-composition path from writer to eraser (not the whole component), compare projection ratio clean vs patched (0.12 vs 0.91). Note zero ablation (not mean) is used; the writer's output is subtracted from the eraser's value input. [inference: for "does component X read direction d", the analogous test is to remove d from X's input only.]
- DLA pitfalls: DLA assumes the residual direction is conserved to the unembedding; if later components erase it, DLA of the writer overstates its effect. Control: patch the writer's input with unrelated text (resample-like, matched length) and check whether DLA changes; compare against other high-DLA heads as positive controls; use prompts with different correct completions.
- Caveats: one model, one head; small 4L model with LayerNorm; projection ratio is median across positions (distribution is wide: IQR -1.128 to -0.700 for the summed erasers, ratios beyond -1 occur); the erasure decomposition is incomplete (layer 2 heads ~90%, plus unspecified later components); the 85% figure refers to attention heads' V-composition path only; the DLA anticorrelation r=-0.702 uses 30 samples; projection ratio formula not visible in the extracted HTML; no hyperparameters on threshold for "consistently negative".
- Relevance to the project [inference]: the paper offers a measurement recipe (projection ratio + V-composition patching), not evidence that residual directions are "reused" as scratch space; it also did not test removal of the direction downstream (e.g. ablating the freed direction and checking effects on later components).

## 7. Provenance
- Read in full: the complete HTML text of https://arxiv.org/html/2310.07325 (v4), including Methods, Results, Conclusion, Acknowledgments, References. The paper has no appendix.
- Not accessed: figures (e.g. numerical values behind Figs 2-5), the PDF (Eq. 1 not rendered in extraction), GELU-4L model card (specs beyond Sec 2.6 not checked; number of heads not stated in text other than layer 2 having 8).
