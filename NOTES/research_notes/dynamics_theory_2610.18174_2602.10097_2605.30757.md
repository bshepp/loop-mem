# Dynamics and theory of looped / recurrent-depth models: three papers (digest vs experiments E1-E10)

Compiled 2026-11-24. All three papers were read in full from the arXiv HTML (LaTeXML) versions, downloaded with curl and converted to text locally (including appendices). Section/equation/table numbers below are the papers' own. Inferences are labelled [inference]. Anything the source does not say is marked NOT FOUND.

Local copies (untrusted data, never executed) were kept in a session scratch directory and are not part of the repository.

Note on method: a first pass with the WebFetch summariser returned several wrong details (an "11B" FLOP-equivalence, a reversed 162/218 settle time, a garbled "period 44"). Everything below was re-checked against the full text.

## Summary verdict table

| Exp | 2610.18174 (Park, Rusch) | 2602.10097 (Kaissis et al.) | 2605.30757 (Zhang) |
|---|---|---|---|
| E1 trajectory metrics | Partial (settling time to root, relative fixed-point residual; no cos/KL/classification) | Partial (cos(h_t,h_{t+4}), k-means transition graph, PCA, on one toy model/probe) | Not done |
| E2 perturbation growth | Partial (decomposition-based prediction of perturbation response near fixed points, alpha-scaling of one mode; not a generic growth ratio) | Not done | Not done |
| E3 Jacobian spectrum | Done for FPRM/HRM/EqR/QRR at solved fixed points (leading mode + complement spectral radius). Method details (full matrix vs Arnoldi) NOT FOUND | Not done | Not done |
| E4 loop sweeps beyond trained count | Not done (QRR/FPRM run to caps of 35k/3k steps, but as halting/convergence, not as a sweep of accuracy vs loops) | Partial (Sudoku test loops 4-64, Nanochat tau 2-16; extrapolation beyond train mean mostly saturating) | Not done (T=16 fixed) |
| E5 pass-phase probe/ablation | Not done | Partial, indirect (Nanochat influence grows geometrically towards last 4 steps; "loop step counter" hypothesis, no probe/ablation) | Not done |
| E6 MoE routing | Not done | Not done | Not done |
| E7 scratch-subspace stored vs recomputed | Not done (closest: projecting out one eigen-direction during rollout, A.4.4) | Not done | Not done |
| E8 position-based storage | Not done | Not done | Conceptual only (memory accounting M = n d p vs s d p) |
| E9 content probing per pass | Not done | Partial (answer-token hidden state clustered into 4 discrete states; proxy lookup to parity) | Not done |
| E10 toy looped transformers | Not done (puzzle reasoners) | Partial (parity, Fan et al. setup, 1 block, d=256, 64 heads) | Partial (pointer chasing, associative recall; compressed-slot loop vs sequence-state loop control) |

---

# 1. Paper: "Looped Reasoning Finishes Earlier Than You Think" (arXiv 2610.18174)

## 1.1 Bibliographic
- Title: Looped Reasoning Finishes Earlier Than You Think. Authors: Sumin Park (ELLIS Institute Tubingen, MPI-IS), T. Konstantin Rusch (ELLIS Institute Tubingen, MPI-IS, Tubingen AI Center, Liquid AI).
- Version read: arXiv:2610.18174v1 [cs.LG], 13 Oct 2026, HTML. Licence of paper: arXiv.org perpetual non-exclusive license. [arXiv HTML](https://arxiv.org/html/2610.18174)
- Code: https://github.com/camail-official/Quotient_Recurrent_Reasoner_QRR ("Official implementation"; GitHub licence field "Other", LICENSE file present, last push 2026-10-09). Files: `models/` (gauge_transformer.py, gauge_layers.py, integrator.py, qrr_model.py ...), `config/{sudoku,maze_hard,maze_unique,miniarc}.yaml`, `evaluate.py`, `pretrain.py`, `dataset/`, `checkpoints/`. README lists "model, training and evaluation code for the four QRR tasks". There is NO Jacobian / Anderson / spectral-analysis script in the file tree (checked by repo listing, not by reading every file). [inference] The spectral analysis of Sec. 3, 4.4 and A.4 is likely not released.

## 1.2 Models and setup
- Models analysed: HRM (27M), TRM (7M), EqR (7M), FPRM (fixed-point reasoner of Movahedi et al. 2026, 7M), and the authors' QRR (7M) (Table 1a). Spectral/intervention analysis is done on FPRM (main text), HRM (App. A.4.1, A.4.2) and QRR (Sec. 4.4); EqR is used for root finding (Table 2a).
- Tasks: Sudoku-Extreme (train 1,000 base puzzles x 1,000 augmentations; HRM protocol), Maze-Hard (30x30, 1,000 train / 1,000 test, no augmentation), Maze-Unique (perfect tree mazes, unique solution, 1,000/1,000), Mini-ARC (5x5, 149 tasks x 100 augmentations; Pass@1 with voting). (Sec. 5, App. A.5.1, Table 6.)
- State dimension: NOT FOUND as a single number. QRR: S token states h_s in C^d, real y_s in R^{2d}, plus a momentum state of the same shape. QRR trunk uses L_layers = 2. Per-native-step layer-forwards: QRR 2, FPRM 2, HRM 24 = 2(2*4+4), EqR 42 = 3(6+1)*2 (Table 5). Models are small puzzle reasoners, not language models.
- Not a language model; no Huginn or other recurrent-depth LM is analysed. Related LM work is only cited (Geiping et al. 2025; Pappone et al. 2025; Blayney et al. 2026; Kim 2026).

## 1.3 Experiments and results

### Local spectral decomposition (Sec. 3.1, App. A.1, A.2)
- Trained recurrence z_{t+1} = f(z_t), solution root z* with f(z*) = z*. Displacement delta_t = z_t - z*; delta_{t+1} = J delta_t + O(|delta|^2), J = Df(z*) (Eq. 1).
- U in R^{D x m}: orthonormal basis of the left-invariant subspace of an oscillatory eigenspace of J (J^T U = U S^T), S = U^T J U (reduced block). u_t = U^T delta_t, e_t = Q delta_t, Q = I - U U^T. Dynamics (Eq. 4): u_{t+1} = S u_t, e_{t+1} = A e_t + B u_t, A = QJQ, B = QJU.
- Lemma 3.1 (exact Sylvester decomposition): if sigma(A) and sigma(S) are disjoint, unique P with PS - AP = B, and e_t = A^t (e_0 - P u_0) + P S^t u_0 (Eq. 5).
- Oscillatory specialisation (Eq. 6): sigma(S) = {r e^{+-i omega}}, S = M (r Q_omega) M^{-1}, 0 < omega < pi.
- Theorem 3.2 (rate inheritance), under rho(A) < r <= 1, B != 0, u_0 != 0: if r < 1, e_t -> 0, limsup |e_t|^{1/t} = r > rho(A) (Eq. 8), and settling time tau_delta(e) = log(1/delta) / (-log r) + O(1) (Eq. 9); if r = 1, e_t stays bounded and does not converge to any constant, with E(e) >= |u_0| |B|_F / (sqrt2 kappa_2(M) (1+|A|_2)) (Eq. 10). Corollary A.1: alternating mode S = -r, lim |e_t|/r^t = |(-rI-A)^{-1} b u_0|; for r = 1 an alternating two-cycle approached.
- Settling criterion (Eq. 7): tau_delta(e) = inf{ t : |e_k|_2 <= delta for all k >= t }.

### How the modes are identified and how the Jacobian is obtained
- Roots are found by Anderson acceleration (history m = 6, Tikhonov regularisation 1e-8, beta = 1, fp64), fixed budget, returning the iterate with smallest residual. Solved maps: one FPRM recurrent step, two HRM H-cycles, three EqR cycles; for QRR the gauge-aligned map. Only "certified" roots that decode to the ground truth are used (A.5.2, Sec. 4.4).
- "For each solution root, we identify a leading oscillatory eigenspace of the local Jacobian, construct its left-invariant basis U" (Sec. 3.2). App. A.4.3: roots are retained where the leading mode is oscillatory (complex-conjugate pair or real negative flip); r >= rho(A) holds by construction; separation measured by r - rho(A).
- NOT FOUND: how J is computed (full matrix vs JVP + Arnoldi vs power iteration), the Jacobian dimension, or any eigensolver name. The text only says "Jacobian eigendecomposition at a fixed point", i.e. eigen-analysis of J = Df(z*); it does not use DMD or Koopman fits on trajectories. [inference] With D in the tens of thousands (81 cells x width) a full dense Jacobian is possible but unconfirmed.
- Rates are reported as |lambda|^{1/L}, L = recurrent layer-forwards per native step (Sec. 4.4), to compare models with different compute per step.
- For QRR, Jacobian is of the quotient map (gauge tangent directions projected out, Prop. A.2).

### Numbers on the spectral gap (App. A.4.3, Fig. 8)
- Median margin r - rho(A): 0.0176 (FPRM), 0.035 (HRM); minima 2.2e-4 (FPRM), 1.5e-4 (HRM).
- Oscillation angle |omega|: FPRM median 179.7 degrees (alternating flip, S = -r); HRM median 3.9 degrees (slow spirals).
- Dominance score D = log r_comp / log r_slow (Sec. 4.4): D = 1 matched timescales; FPRM strongly dominated; QRR near 1. Settling time (lfwd) with leading mode factored out: FPRM 218 -> 162, QRR 138 -> 130 (Sec. 4.4 text, Fig. 5c); HRM median 768 -> 672 (App. A.4.2), QRR quotient 138 -> 130. (Direction as written in the paper: removing the mode shortens settling.)

### Causal intervention to test the slow mode (Sec. 3.2, Fig. 2, App. A.4.1, Fig. 6)
- Take a native-trajectory state z_{t0} once it is in the local linear regime. Decompose delta_0 = e_0 + U u_0. Build z^{(alpha)} = z* + e_0 + alpha U u_0 with alpha in {1, 1/2, 0} (Eq. 12), keep e_0 fixed, then resume the unmodified nonlinear recurrence.
- Prediction with no fitting to the rollout: Delta e_hat_k^{(alpha)} = alpha Q J^k U u_0 = alpha (P S^k - A^k P) u_0 (Eq. 13). FPRM alternating case: alpha P (-r)^k u_0 + o(r^k) (Eq. 14).
- Compared against measured Q(z^{(alpha)}_{t0+k} - z^{(0)}_{t0+k}) (Eq. 15) and settling-time gain Delta tau_pred vs Delta tau_obs on an identity-line plot. Result as stated: prediction matches the nonlinear response and settling-time gain (FPRM Fig. 2; HRM spiral Fig. 6); removing the coordinate "preserving the decoded output". Per-sample agreement statistics (R^2, counts of roots) are NOT FOUND in the text (only figures).

### Functional vs merely slow (App. A.4.4, Table 4)
- Intervention: for each trajectory estimate a 1-D alternating direction U from preceding recurrent updates; from time t0 onward modify every update d_t as z_{t+1} = z_t + [I - (1-alpha) U U^T] d_t (Eq. 98), alpha = 1/2. Early = before the decoded output stabilises (and stays equal for the rest of the rollout); late = after. Control: suppress a non-oscillatory direction with matched removed energy. Paired against unmodified rollouts, bootstrap CIs over boards.
- Table 4: oscillatory suppression early: -5.9 pp final accuracy, 95% CI [-13.1, -0.6]; energy-matched control early: -1.1 pp [-2.8, 0.0]; oscillatory suppression late: 0.0 pp [0.0, 0.0]. Early suppression also delays output stabilisation.
- Interpretation by the authors: the same alternating form "can still participate in the earlier reasoning computation"; the mode is rate-limiting late (post-stabilisation) but functional early. So the paper's separation of functional vs slow is timing-based (before vs after output stabilisation), not spectral.

### Convergence and halting diagnostics
- Root convergence: tau_root = first step after which root-relative distance stays below delta = 1e-3 for a persistence window of about 96 recurrent layer-forwards (48 native steps for FPRM and QRR, 4 trajectory steps for HRM, 2 steps = 84 lfwd for EqR) (A.5.2). Reported in lfwd = l_m x native steps.
- Quotient residual (Eq. 19): r_G(z) = inf_g |T(z;x) - g.z| / (|z| + eps); halts when below a calibrated threshold for a persistence window. Thresholds (Table 6): Sudoku r_G < 0.03 (W=1), Maze-Hard 0.075 (W=1), Maze-Unique 0.15 (W=1), Mini-ARC 0.08 (W=2). Caps: 35,000 (Sudoku), 3,000 (Maze), 100 (Mini-ARC).
- FPRM halts on a fixed-point residual in raw latent space; the text says FPRM's residual oscillation keeps the raw state non-stationary until damped by its step-size controller (Sec. 4.2).

### "Finishes earlier than you think", quantitatively
- Sudoku-Extreme root reach tau_root median [IQR] in lfwd (Table 2a): HRM 1,032 [744, 1,272] (55.2% correct root); EqR 672 [546, 966] (86.1%); FPRM 234 [152, 396] (90.4%); QRR 122 [108, 148] (89.6%).
- Adaptive halting (Table 2b): Sudoku FPRM coverage 100%, halt step 122 [39, 295], acc@halt 91.1, false halt 8.9%; QRR 98.0%, 27 [23, 63], 99.9, 0.1%. Maze-Unique FPRM 96.4%, 36 [27, 76], 98.2, 1.8; QRR 98.0%, 42 [32, 61], 98.5, 1.5.
- Table 1b (A100, Sudoku): per-LFWD latency 34.7 ms (QRR) vs 22.3 ms (FPRM); peak memory 2.88 vs 2.14 GB; halt step p50/p95 27/865 vs 122/3,769; runtime p50/p95 1.9/60.0 s vs 5.4/168.1 s.
- [inference] The title's claim is operational: the answer/quotient state has converged well before a raw-state residual criterion fires, because gauge-orbit (phase) motion keeps the raw state moving.

### QRR (Sec. 4, A.3)
- Token-local gauge symmetry G = U(1)^S: each real y_s in R^{2d} is read as h_s in C^d, one shared phase per token; recurrent map T equivariant, readout invariant. Relative transport U_{s<-t} = gamma_s gamma_t^*; gauge-invariant attention scores a_st = Re[U_{s<-t} q_s^dagger k_t]/sqrt(d); covariant phase carrier for input injection (Eq. 21); G-SwiGLU (Eq. 22); momentum second-order update p_t = beta m_t + (1-beta) F_t, beta = sigma(b_H), y_{t+1} = y_t + p_t, m_{t+1} = p_t (Eqs. 23-24). Proposition A.2: B_G = 0, so gauge motion cannot force the quotient dynamics. y_0 random (truncated normal, unit-norm 4-dim real cells), m_0 = 0. Training: deep supervision, 6 recurrent steps/segment, TBPTT depth 6, max DS segments 12/24/24/8.
- Results (Table 1a): Sudoku-Extreme exact QRR 97.9 vs FPRM 91.5 (official) / 83.7 (reproduced), EqR 89.9, TRM 75.7, HRM 55.4; Maze-Hard 85.8 (FPRM 86.4, TRM 85.3, HRM 74.5); Maze-Unique 97.0 (FPRM rep. 94.7, EqR 88.9); Mini-ARC Pass@1 62.4 (FPRM rep. 57.1, HRM 56.4).
- Ablations (Table 3, Sudoku): global U(1) 91.3 exact, 0.0% coverage (never halts); first-order without momentum 87.8, 79.6% coverage, tau_halt 28; FPRM trunk + momentum 77.0, false halt 23.0%, tau_halt 12,650.
- Halting vs difficulty (A.4.5, 42,023 held-out boards): Spearman rho(halt latency, blank count) 0.356 (QRR) vs 0.201 (FPRM); vs solver backtracks 0.365 vs 0.202.

## 1.4 Claim checks (verbatim)
Supports "an orbit may be functional or just a slowly decaying mode" (the brief's summary is accurate and is the paper's own framing):
- "An observed orbit or alternating trajectory may support recurrent computation, or instead reflect a slowly decaying mode that unnecessarily prolongs latent settlement after the remaining dynamics already converged." (Sec. 2.3)
- "The key distinction is therefore not the geometry of the motion itself, but whether and how it influences the recurrent computation." (Sec. 1)
- "In FPRM, suppressing the alternating mode before semantic stabilization degrades task performance, showing that slow oscillatory motion can still support reasoning (Appendix A.4.4)." (Sec. 1)
Caveats / contradicting or limiting passages:
- "This does not, however, justify suppressing oscillatory motion throughout the entire reasoning trajectory." (Sec. 4) The slow-mode result is local, near solution roots.
- "QRR does not assume any correspondence between these gauge directions and the slow modes identified in other reasoners." (Sec. 4) The gauge construction is not shown to remove the FPRM/HRM modes; the paper says QRR "still retains oscillatory modes in quotient space".
- On cyclic structure in language models: "Other mechanistic studies find cyclic fixed-point trajectories, where recurrent layers repeatedly trace a stable cycle in latent space, as well as persistent non-stationarity even after successive state differences become small (Huang et al., 2026; Blayney et al., 2026)." (Sec. 2.3; citation only, not tested here)
- "looped Transformers with the same architecture, objective, and task performance can settle into different dynamical phases, including bounded non-stationary motion generated by complex-conjugate Jacobian modes (Kim, 2026)." (Sec. 2.3; citation, arXiv 2608.26556, not read here)

## 1.5 Overlap with E1-E10
- E1: partial. Settling criterion tau_delta, relative fixed-point residual, persistence windows; no cosine between consecutive states, KL of decoded distributions, norms, recurrence cos(h_k, h_{k-j}), or converged/cyclic/drifting/chaotic classifier. Trajectories qualitatively named (alternating flip, spiral).
- E2: partial. Linear prediction of response to a perturbation of one eigen-coordinate (alpha-scaling) at a fixed point, checked against nonlinear rollout. Not a generic random-perturbation growth ratio and only in the local linear regime.
- E3: done at fixed points of small reasoners (leading eigenvalue modulus r, angle omega, complement radius rho(A), gaps, dominance score). Not done: JVP/Arnoldi at operating points that are not fixed points, multi-pass products, finite-time (singular-value) growth.
- E4: not done in the sense of a loop-count sweep; though halting caps up to 35k steps show convergence far past training (training uses 6 steps x up to 12-24 segments). [inference]
- E5, E6, E8, E9, E10: not done. E7: closest analogue is removal of one direction (Eq. 98) vs an energy-matched control, but not "stored vs recomputed" interventions (clear/swap/latch).

## 1.6 Reusable methods and caveats
- Reusable for E3: Sylvester decomposition (Lemma 3.1) with S = U^T J U, A = QJQ, B = QJU; test rho(A) < r; predicted settling time log(1/delta)/(-log r). Reusable for E2: Eq. 13 prediction vs measured rollout with alpha in {1, 0.5, 0}. Reusable for E7-like control: Eq. 98 with energy-matched control direction and paired bootstrap over boards. Dominance score D, and normalising rates per layer-forward, |lambda|^{1/L}.
- Caveat: all fixed-point-based; solved by Anderson acceleration, so only works where a fixed point exists (relevant to E3: the target model's operating points are not fixed points). Left-invariant basis plus orthogonal projector Q is exact only for normal-ish J; the paper uses Q = I - UU^T with orthonormal U of the left-invariant subspace, so A is not an invariant-subspace restriction in the non-normal case [inference].
- Caveat: puzzle reasoners with random init y_0 and fixed input re-injection; no language-model tokens, no per-token memory state, no MoE.
- Caveat: the paper's functional-vs-slow test is temporal (before vs after output stabilisation) and one-directional (1-D flip in FPRM).
- Caveat: abstract says "Code is available at here"; the code link target resolved via the HTML to the GitHub repo above (found by the WebFetch summary and verified by the repo's README stating the paper title).

## 1.7 Provenance
- Read in full: HTML text including all appendices A.1-A.5 and Tables 1-6 (85k characters). Figures were not viewable (only captions and text). Not accessed: PDF; code files beyond the repo listing and README.

---

# 2. Paper: "Step-resolved data attribution for looped transformers" (arXiv 2602.10097)

## 2.1 Bibliographic
- Title: Step-resolved data attribution for looped transformers. Authors: Georgios Kaissis (HPI, Univ. Potsdam), David Mildenberger (TUM, MCML), Juan Felipe Gomez (Harvard), Martin J. Menten (TUM, MCML, Imperial), Eleni Triantafillou (Google DeepMind).
- Version read: arXiv:2602.10097v1 [cs.LG], 10 Feb 2026, HTML. Licence: CC BY 4.0. [arXiv HTML](https://arxiv.org/html/2602.10097)
- Code: https://github.com/gkaissis/step-decomposed-influence-oss (Apache-2.0; `src/sdi/{estimators,runner,sketch}.py`, `examples/toy_looped_transformer_sdi.py`, tests; pip package `step-decomposed-influence`). The repo contains the SDI estimator only. The parity/Sudoku/Nanochat experiment scripts are not in the file listing. [inference] The period-4 analysis (cosines, PCA, k-means) is therefore not released.

## 2.2 Models and setup
- Looped model definition (Sec. 2): read-in w_in, body w_body applied tau times, h_t = F(h_{t-1}, e_inj; w_body), read-out w_out; input injection additive / concatenative / null.
- Scalability model (Sec. 4, App. D.1): nanochat-style looped GPT, 135.1M parameters, sequence length 128, tau = 32; prelude-core-coda with 2 prelude blocks, a recurrent core of 4 blocks applied tau times, 2 coda blocks, effective depth 2 + 4*32 + 2 = 132 blocks. The paper states "FLOP-equivalent to a 1B-parameter model at sequence length 128" (Sec. 4; not 11B). Synthetic random tokens; float32; full BPTT (bptt_k = None).
- Parity model (Sec. 4, App. D.2): the LoopedTransformer of Fan et al. (2024), causal, one decoder block (n_layer = 1), d_model = 256, 64 attention heads, linear read-in (linear_embedding = True), additive input injection at every iteration, vocabulary 6 (bits 0/1, "=" token 2, pad 3). For n bits sequence length T = n + 2, loops tau = T = n + 2 iterations, but the state at iteration n (batch_nums) is read out; later iterations are ignored. Length curriculum 2 to 21 digits; test length 40 (OOD), 100% accuracy.
- Sudoku model (App. D.3): non-causal (bidirectional) one-block looped transformer, d_model = 128, 4 heads, learned positional embeddings, no input injection; Poisson log-normal training loop counts, mean 32, clipped to 1 <= r <= 64; SATNet Sudoku (10,000 boards, 9x9x9), easiest 80% train / hardest 20% test by blank count; evaluated at fixed loop budgets 4-64.
- Nanochat (App. D.5): recursive GPT-style chat model, 328.3M parameters (abstract text says "330M"), prelude (2 blocks) + recurrent core (4 blocks) + coda (2 blocks) + input-injection adapter, truncated BPTT k = 4, training loops Poisson log-normal mean 4; stages: pretraining, mid-training, SFT; analysed at fixed r in {2,...,16}; GSM8K cross-influence; TracIn checkpoints 82 (mid) / 71 (SFT).
- Not a Huginn-0125 or Inkling-style model.

## 2.3 Experiments and results
- Method (Sec. 3): SDI_t(z, z') = sum_k eta_k grad_{w_body} l(w_k; z) . phi_t(w_k; z'), with phi_t the step-t contribution to the body-gradient of the test example, so sum_t I_t = TracIn (Eq. 6, conservation identity). Sketch-during-backprop with CountSketch (vector params) and TensorSketch (matrix params; gradients as sums of outer products delta_{t,j} x a_{t,j} over tokens j). Variance bound Var <= (4/m^2 + 6/m) |g|^2 |p|^2 (Lemma 1), claimed tighter than Pham and Pagh's 8/m.
- Scalability (Sec. 4): batch size 4 -> 40 at m = 2048 on one 48GB RTX A6000; relative errors at m = 2048: SDI 0.0388 +- 0.0030, TracIn 0.0220 +- 0.0052 (10 trials); log-log slope -0.489; conservation error ~1e-7; +2.55 +- 0.002 s per checkpoint at batch 40; ~1,000x less memory than full per-example per-step gradients (48 tensors, |w_body| ~ 100M).
- Parity period-4 (Sec. 4, "SDI as a MechInterp hypothesis generator", Fig. 1, App. D.2): see 2.4.
- Sudoku loop scaling (Fig. 2): harder puzzles are more compute-sensitive; accuracy gains up to about tau ~ 32 (training mean; caption), gains up to about 64 in the text before saturating ("increasing loops yields gains up to about tau approximately 64 before saturating" in Sec. 4 text; the Fig. 2 caption says "up to about the training-mean depth tau ~ 32 ... we include >32 loops to show the plateau"; the two passages differ slightly). Harder puzzles keep higher SDI energy deeper (slower decay).
- Sudoku influence (Table 1): self-influence vs blanks Spearman rho = 0.428 (p < 0.001); hard train (missing >= 45) median self TracIn 0.451 [0.303, 0.787] vs easy (<= 42) 0.225 [0.155, 0.367]; cross mass C(z) 4.43 vs 3.07; rho(C, self-influence) = 0.919; SDI late mass (steps 17-32) 24.0-25.3% across groups.
- Nanochat (Fig. 3): influence concentrated in late steps; "SDI increases nearly exponentially with t with the last step alone usually contributing >= 50% of the total influence." GSM8K performance plateaus for all test-time tau > 4.

## 2.4 Claim checks (verbatim): the "period-4 cycle on parity"
Status: FOUND in the paper (Sec. 4, "SDI as a MechInterp hypothesis generator", Fig. 1 and App. D.2). The brief's attribution is correct, with these specifics.
- "As shown in Figure 1A, SDI exhibits a sawtooth-like oscillation with apparent period 4, a final peak at step n after which it drops to zero (since later loop iterations are causally unused and shown only for demonstration)."
- "In parallel, we track the model's forward dynamics via the logit margin at the answer token across loop iterations, which displays the same period-4 structure with sharp margin increases lagging SDI peaks by one iteration (Figure 1A)."
- "We find strong recurrence at period 4 with E cos(h_t, h_{t+4}) ~ 0.95 and a clear 4-state cycle in PCA space (Figure 1B)." Fig. 1B caption: "PCA phase portrait of the answer-token hidden state across loop iterations, coloured by a k=4 discretization, revealing a four-state limit cycle."
- "Discretising {h_t} by k-means with k=4 yields an almost-deterministic transition graph with a single dominant cycle except for an initial transient self-loop", with empirical transition matrix rows [0 0 1 0; 0 0.09 0 0.91; 0 1 0 0; 1 0 0 0].
- Proxy: replace the linear readout with nearest k-means centroid at the readout step plus a state-to-parity lookup learned on a calibration set (256 alternating examples, random length 2-40); "100% accuracy on held-out alternating inputs across a wide range of lengths, including lengths beyond the training curriculum", and "approx 93% accuracy" on the actual length-40 test set without refitting the discretisation (App. D.2: eval on 1024 alternating examples).
Details:
- Model: Fan et al. (2024) causal looped transformer, 1 block, d_model 256, 64 heads, additive input injection; tau = n + 2 = 42 loops for n = 40 (bits), readout at iteration 40.
- Task: parity of n random bits; the period-4 analysis is on a single "probe" input: the alternating string 0101... (and 1010...) of length 40 (T = 42).
- Detection: (i) SDI trajectory summed over 512 training examples (SDI_Sigma(t)) at sketch m = 2048, (ii) autocorrelation of the logit-margin curve, (iii) cos(h_t, h_{t+4}), (iv) 2D PCA of {h_t}, (v) k-means k = 4 and the empirical transition matrix (App. D.2).
- Where the cycle is: in the answer-position hidden state h_t after each loop iteration (forward dynamics), and the period-4 signature also shows in the logit margin and the SDI profile. It is a cycle of a driven trajectory on an alternating input, with additive input injection present at every iteration. It is not shown for random inputs, and no stability analysis or Jacobian is computed.
- [inference] Because the probe is itself periodic with period 2 and input is re-injected every pass, the period-4 hidden-state cycle may be input-driven rather than an autonomous limit cycle of the one-pass map; the paper calls it a "limit cycle" in a Fig. 1B caption but tests nothing about autonomy.
- Related claim (Nanochat): "These results lead us to the hypothesis that the model implicitly encodes a 'loop step counter' in the latent state: SDI reveals that—even without an explicit step embedding—the transformer seems able to represent progress through the loop because the model 'knows what the four last loop steps are'." Hypothesis only; not probed.
What individual iterations compute: no per-iteration function is assigned. Evidence is only influence timing: late-step concentration (Nanochat; hard Sudoku late mass), the parity 4-state cycle, and the paper's remark that early-step SDI is zero by construction under truncation.

## 2.5 Overlap with E1-E10
- E1: partial (cos(h_t, h_{t+4}) recurrence, PCA phase portrait, k-means state graph, logit margin per pass) on one probe of one toy model. No step-size/norm/KL metrics, no classification across inputs.
- E2, E3, E6, E7, E8: not done.
- E4: partial (Sudoku loops 4-64 vs training mean 32; Nanochat tau 2-16 vs training mean 4; plateaus, no collapse analysis, no loops "far beyond").
- E5: not done (only hypothesis of a step counter and influence timing).
- E9: partial (discrete latent states mapped to parity by lookup table; accuracy 100% on alternating inputs, ~93% on length-40 test set).
- E10: partial (parity toy with ground-truth intermediate parity; one tied block; no random vs fixed loop count comparison, no untied baseline, no memory-induction intervention).

## 2.6 Reusable methods and caveats
- Reusable for E1: unrolling and recording the answer-position state per pass, cos(h_t, h_{t+p}) for a candidate period p, PCA + k-means (k = number of cycle states) + empirical transition matrix; period detection via autocorrelation of the margin curve. Logit-margin-per-iteration as a cheap functional trace.
- Caveat: single hand-picked alternating probe; detection method is visual/ad hoc (k fixed to 4 a priori); the 0.95 is an expectation over (unspecified) t on that probe. No code released for this analysis. SDI itself is not a dynamics tool, and the Jacobian is never used.
- Caveat: Fig. 2 caption versus text disagree slightly on where Sudoku gains saturate (32 vs 64).

## 2.7 Provenance
- Read in full: HTML text of main body, Discussion, Appendix D (all subsections) and the proof sections skimmed (A-C: related work, sketch background, variance proof; not read in detail since not relevant). Figures not viewable. Repo: README and file listing only.

---

# 3. Paper: "Chain-of-Thought and Compressed Looped Transformers: A Memory-Budget Separation" (arXiv 2605.30757)

## 3.1 Bibliographic
- Title as above. Author: Haozhou Zhang (Dept. of Mathematics and Statistics, University of Idaho; zhan3063@vandals.uidaho.edu).
- Version read: arXiv:2605.30757v1 [cs.LG], 29 May 2026 (the PDF/HTML front page also carries the date "August 24, 2026", unexplained). Licence: arXiv.org perpetual non-exclusive license. [arXiv HTML](https://arxiv.org/html/2605.30757)
- Code: NOT FOUND (no repository link or code statement in the text; "grep" for github/code/release found nothing relevant).

## 3.2 Models and setup (formal)
Notation: n input length, d width, p bits per activation, s compressed slots, T loop iterations, l generated CoT tokens, M persistent mutable bits carried between reasoning steps. M excludes parameters, the read-only input and temporary within-step workspace (Sec. 3). Regime assumed: log-precision p = O(log n) and logspace-uniform parameters (Merrill and Sabharwal 2023).
- Def. 3.1, compressed latent loop CLL[s,d,p,T]: mutable state z_t in (F_p^d)^s, s persistent slots, z_0 = init_theta(x) (fixed learned memory, or computable from input in O(s d p + log n) space); update z_{t+1} = B_theta(z_t; x); the s slots act as attention queries against the n read-only input tokens as keys/values, key/value for position i are logspace-computable from x_i, position and parameters; "the block never materialises or updates an n-position hidden sequence"; slot-to-slot self-attention allowed; output decoded from z_T; "no per-input-token persistent state is carried between iterations"; M_CLL = s d p.
- Def. 3.2, sequence-state loop SSL[d,p,T]: state H_t in (F_p^d)^n (full hidden sequence, padding/scratch positions count in n), H_{t+1} = B_theta(H_t) full self-attention over all n positions; M_SSL = n d p. "This is the standard looped Transformer of Giannou et al. (2023); Saunshi et al. (2025)".
- Def. 3.3, CoT scratchpad: M_CoT = Theta(l log|Sigma|), Theta(l) for fixed vocabulary; counts written tokens, not KV caches.

## 3.3 Theorems and results (as stated)
- Lemma 4.1: one CLL update computable in deterministic work space O(s d p + log n), z on work tape and x on a read-only tape.
- Theorem 4.2: CLL[s,d,p,T] is in DSPACE(O(s d p + log n + log T)); in particular if s d p = polylog(n) and log T = polylog(n) then CLL is in DSPACE(polylog n). The displayed bound assumes O(p)-space p-bit arithmetic; general logspace-uniform arithmetic adds an additive poly(p) term.
- Proposition 4.3: for SSL, M = n d p and SSL[d,p,T] in DSPACE(O(n d p + log n + log T)), Theta(n) for fixed d, p; with imported constructions (Giannou et al. 2023; Saunshi et al. 2025; Li et al. 2024; Merrill and Sabharwal 2024) P-complete tasks such as the circuit value problem lie within the sequence-state endpoint, so under P not-contained-in DSPACE(polylog n), SSL is not in DSPACE(polylog n). The O(n d p) bound is "memory-rich rather than tight: we do not claim every SSL needs linear space".
- Theorem 4.4: assume P not-subset DSPACE(polylog n) and L is P-complete under logspace reductions. "No logspace-uniform compressed-loop family with s d p = polylog(n), log T = polylog(n) decides L." Polynomial-length CoT decides L under standard expressivity results (Li et al. 2024; Merrill and Sabharwal 2024).
- Lemma E.1 (LOOP[M] in DSPACE(O(M + log n + log T))) and Remarks E.2-E.3: converse is intuition only; governing quantity is M versus space need w(n).
- Complexity assumption: P not-subset DSPACE(polylog n) (standard, unproven).
- Authors' stated limits (Sec. 6): "It does not lower-bound full sequence-state loops, loops with appended scratch positions, stochastic decoding, or architectures whose persistent state grows with the context." Also: "the intermediate budgets between the s d p compressed and n d p sequence-state regimes, where many practical looped language models sit, are the most relevant targets."

## 3.4 Regime of a model whose recurrent state is the full residual stream at every position
- It is the sequence-state loop (memory-rich) regime, M = n d p, which is outside the theorem. The paper's own words: "Full sequence-state loops carry n d p persistent bits and lie in a different, memory-rich regime, so what the bound isolates is the limited persistent memory rather than recurrence in general." (Sec. 1) and "The separation is specific to the compressed case." Standard looped Transformers per Def. 3.2 ("the standard looped Transformer of Giannou et al.; Saunshi et al.") fall in this regime.
- [inference] Inkling 2 Mini (full residual stream at every token position, middle 12 layers x 3 passes) maps to SSL-like per-sequence state; but in autoregressive decoding each token position's state is also cached as KV, so n includes the context. This gives no lower bound on memory capacity for the model and no per-position-bit statement; the paper's formal result does not constrain it, and the paper says nothing on mixture-of-experts. Paper also notes that sharing a KV cache across loop depth "decouples memory from the number of recurrent iterations, but it does not by itself make the persistent state small relative to the input or context length" (Sec. 6).

## 3.5 Empirical sweeps (Sec. 5, App. F)
Common setup (App. F): Adam, lr 3e-4, batch 64, 12,000 steps; evaluation exact accuracy on 5,120 held-out examples (20 batches of 256); seeds 0-9 (pointer chasing), 0-4 (associative recall); no runs excluded. Parameter counts NOT FOUND (widths, heads, blocks only).
- Pointer chasing (Sec. 5.1, Fig. 1, Tables 1-2): functional graphs on n = 16 cells, 4-hop chains, d = 64, 4 heads, T = 16 iterations; k in {1,2,4,8} concurrent chains; s in {1,2,4,8,16} slots; correct only if all k endpoints match. The compressed loop attends to a cell table recomputed from the read-only input; SSL control updates hidden vector at all n cells.
  - Subdiagonal s < k: mean accuracy 0.041, max cell mean 0.129; std 0.00-0.02 for k in {2,4,8} below the diagonal. Example cell k=2, s=1: mean 0.13 (std 0.02).
  - SSL control: mean 0.999 for k = 2, 4, 8; k = 1 mean 0.936 (nine of ten seeds about 1.00, one failed).
  - Reliable cells: k = 2 with s >= 2 (s = 2,4,8 mean about 1.00); k = 4 with s in {4,8}. Seed-dependent cells: k=1, s=1 (six high, four low seeds; mean 0.70, std 0.26), over-provisioned s = 16 column unstable (k=2, s=16 mean 0.94, std 0.07; k=8, s=16 ranges near failure to near-perfect).
  - Caveat from paper: s is a "register count, not a literal bit budget"; "The theory does not assert a trainable threshold at s = k."
- Associative recall (Sec. 5.2, Fig. 2, Tables 3-5): inline multi-query associative recall, vocabulary 64, four queries per example, d = 128, four blocks, gated linear attention with a short causal depthwise conv; state dimension m in {4,8,16,32,64,128}; N in {8,16,24}; per-query-token accuracy; five seeds. m_crit = smallest m with accuracy >= 0.9: N=8 median 8 (range 4-16); N=16 median 32 (16-64); N=24 median 64 (32-128). Controls: full softmax attention mean >= 0.999 in every cell; vanilla linear attention at best m: main text states only "solves only the smallest association load and remains low for larger loads". The specific values N=8 0.98, N=16 0.11, N=24 0.09 come from a summariser pass and were NOT individually confirmed against the control table (I did not read that table row); treat as unverified. Verified in Table 3: gated linear attention N=24, m=64 about 0.88-0.96 per seed (mean about 0.91), m=32 about 0.66-0.95, m=4 about 0.09-0.13.
  - Not a looped model: a recurrent-state-size sweep of gated linear attention; paper presents it as a probe of "the same persistent-memory axis".

## 3.6 Claim checks (verbatim)
- Abstract: "a loop with a small recurrent state remains a small-space reasoner even when run for many steps."
- Abstract: "The separation is specific to compressed loops, as full sequence-state loops carry state at every input position and live in a memory-rich regime closer to explicit scratchpads."
- Sec. 5 caveat: "The experiments are finite-size probes of the state-budget effect rather than tests of the asymptotic theorem, and they do not prove task-level lower bounds for Sudoku, pointer chasing, or associative recall." (Sec. 6)
- Relevant to the brief's hypothesis: Sec. 2 cites Blayney et al. (2026) as "reporting cyclic fixed points and attention stabilisation across recurrences" and says these "support the view that recurrence can reorganise computation without necessarily increasing the amount of persistent state."

## 3.7 Overlap with E1-E10
- E1-E7, E9: not done.
- E8 (position-based storage): not done empirically; conceptually, the sequence-state accounting M = n d p says per-position state is the memory-rich resource. Nothing on which positions are used or low-information positions.
- E10: partial. Toy tasks with a controllable working-memory load (k chains, N pairs), compressed (s slots) vs sequence-state loop control; fixed T = 16 (no random loop count, no untied baseline); the compressed loop is a hand-built slot architecture, not a standard looped LM. "Inducing memory via a protected register or gated carry" is not tested; s slots are the memory, and gated linear attention is used only in the recall sweep.

## 3.8 Reusable methods and caveats
- Reusable for E10: a controllable-load design in which task load (k or N) and persistent state budget (s or m) vary independently with recurrence depth and training budget fixed, report 10-seed (or 5-seed) distributions rather than means (success/failure mixtures), and m_crit as the smallest budget reaching 0.9 accuracy (reported as median and range). Seed-level bimodality is a warning for toy training (use many seeds).
- Caveat: formal results are asymptotic, conditional, and say nothing about the SSL regime; theory gives an upper bound (what a small-state loop cannot do), not a statement that a full-sequence-state loop uses its memory or how it stores it. It does not address dynamics (fixed points, cycles, eigenvalues) at all.
- Caveat: single-author preprint, v1, unreviewed [inference: no peer-review information in the source]; unexplained "August 24, 2026" date.

## 3.9 Provenance
- Read in full: main text (Sec. 1-6), Appendix E and the Proposition 4.3 proof; seed tables read for pointer chasing k = 1, 2 and partly 4 (tables beyond that, and Appendices A-D proofs, skimmed or not read line by line). Figures not viewable. No code repository.

---

# Cross-paper takeaways for E1-E10 (all [inference] unless cited above)
1. The only existing spectral methodology in this set is 2610.18174's fixed-point linearisation (Anderson-solved roots, leading oscillatory eigenspace, Sylvester split, alpha-scaling intervention). It needs a fixed point, so for E3 on Inkling 2 Mini or Huginn at non-fixed operating points one needs the finite-time version (singular values of multi-pass products) which none of the papers provide.
2. The period-4 parity cycle (2602.10097) is real but thin: one alternating probe, one small model, k-means with k fixed to 4, input re-injected each pass. It supports E10-style toy tests, and a cycle detector (cos at lag p, PCA, state graph), but no spectral evidence.
3. 2605.30757 gives accounting (M = s d p vs n d p) and an experimental design for E10, but explicitly places full-residual-stream loops outside its theorem. It neither supports nor contradicts the dynamical-memory hypothesis.
4. No paper here covers E5, E6 (MoE), E8, or the stored-vs-recomputed scratch interventions of E7.
