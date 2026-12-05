# Phase 1 summary: toy models with known answers

Phase 1 asks one question: when memory is known to exist in a looped model, does each of our probes find it, and
when it is known not to exist, does the probe stay quiet? The answer decides how far each probe can be trusted on
Huginn and Inkling. The phase also sets the classification thresholds, which are now frozen.

Every claim is tagged `[measured]` (from a run in this repository), `[replicated]` (a published result reproduced
here) or `[inferred]` (an interpretation); the numbers in every table are `[measured]`. Numbers come from
`tables.md` in this folder, which is generated from the per-model files in `battery/`, `thresholds_fit.json` and
`much_less_fit.json`. The counts in F3 and F4 are those of `thresholds_fit.json` (`by_set`), which labels its own
sample of trajectories; the table "Trajectories and reference labels" of `tables.md` is the battery's sample of
the same models, and its counts differ. Audited against these files on 2026-12-05 (`NOTES/decisions.md`, D133):
one statement was corrected (the last bullet of this note), and four ranges could not be traced to a generated
file and are listed there.

## In brief

- Most probes recover the known answer: content probes, the pass-index probe, cycle detection by recurrence, the
  whole-state swap test, the clear test, the latch test, and the Jacobian code. `[measured]`
- Ten failure cases were found and are listed below with the same weight as the successes. The three that matter
  most for the real models:
  1. A linear probe can miss a value the model demonstrably uses, and can find a value in directions the output
     layers cannot read. `[measured]`
  2. A one-pass perturbation ratio below 1 does not mean the dynamics are stable: it is 0.41–0.57 on a prompt whose
     trajectory is chaotic and whose Jacobian has six eigenvalues above 1. `[measured]`
  3. Probe-derived subspaces under-capture: swapping or clearing only the directions a linear probe reads often does
     nothing where the same intervention on the whole state changes the answer. `[measured]`
- Thresholds are frozen (`thresholds.yaml`). On held-out toy runs the trajectory classifier agrees with the
  reference at balanced accuracy 0.90 (32 passes) and 0.91 (64 passes). Its errors are almost all abstentions: at 64
  passes, 11 of 4,567 labelled toy trajectories and 0 of 672 synthetic ones get a wrong label. `[measured]`
- One prediction of mine failed: the toy model trained to count passes does not drift in the brief's sense, and the
  classifier never calls it drifting. `[measured]`

## What was run

38 models, all trained on the workstation's CPU, two seeds each (`train_manifest.json`).

| | |
|---|---|
| Architectures | `iter`: Huginn-like (state from the previous pass re-enters with the input injected again). `msg`: Inkling-like (every pass restarts from the input layers' output and reads a gated message from the previous pass's two block sums). `untied`: unlooped baseline of equal depth |
| Tasks | pointer traversal (10 nodes, up to 4 hops), running parity (12 bits), addition with carries (8 digits), a pass counter modulo 5, a pass counter that counts up to 16 |
| Variants | fixed pass count (4 or 6); pass count sampled per batch (1–6, 1–8, 1–12 or 1–16) |
| Size | 157,514–176,394 parameters (looped), 401,738–664,202 (untied). Smaller than the "few million" of the brief: width was cut to 64 so the sweep could run on the CPU (decision D28) |
| Solved (98% at the trained counts) | 37 of 38. `par-untied-untied-s1` reached 96% and is reported as unsolved; it is used for content probes only |

Ground truth comes from the tasks, not from the probes: the value of every intermediate quantity is known for every
prompt, the earliest pass at which a value can exist is known from how far one pass can move information, and the
long-run class of every trajectory comes from an independent 2,048-pass run in float64 with a perturbed twin.

## Each probe against ground truth

| Probe or test | Ground truth | Result | Failure cases |
|---|---|---|---|
| Linear content probe, parity and carries | A value at position i can exist after pass k only if i is within 2k positions of the start | Accuracy 0.999–1.000 where the value can exist (sampled-count models; 0.94–1.00 for fixed-count), 0.45–0.53 for parity where it cannot (chance 0.50) `[measured]` | None in looped models. The untied baseline computes later than the limit allows `[measured]` |
| Linear content probe, pointer chain | j-hop queries are first answered correctly at pass j (sampled-count models) | Node after j hops is first decodable at pass j for j = 1, 2 in all four sampled models and for j = 3 in the Inkling-like ones; for j = 4 at pass 4 in one Inkling-like seed and at pass 3 in the other, which already answers 84% of 4-hop queries after three passes `[replicated]` (the staircase of arXiv 2610.24135) | **F1.** In the Huginn-like sampled models the nodes after 3 and 4 hops never reach the decodability bar (selectivity at most 0.48) although the model answers those queries at 94–100% `[measured]` |
| Non-linear probe (one hidden layer) | Same | Reads the answer at the last pass at 0.95–1.00 in all eight looped pointer models; shuffled-label control 0.09–0.11 `[measured]` | Weaker on one seed for intermediate nodes (0.61–0.76 where the other seed gives 0.96–0.99) `[measured]` |
| Pass-index probe | The counting model must carry the pass number; settled models carry none | 0.97–1.00 on the counter that counts up (control 0.08–0.12). On converging models only the first one or two passes are told apart; 0.92–0.95 on the fixed-count pointer models, whose four passes each do different work `[measured]` | None found. A high score marks a state that has not settled, which is not the same as counting `[inferred]` |
| Coda lens against logit lens | The model's own output | Agree on parity and the modulo-5 counter (accuracy gap at most 0.02). Logit lens reads 0.10–0.60 where the coda lens reads up to 1.00 on Huginn-like pointer models `[measured]` | **F2.** The logit lens is not a usable readout when the output layers are doing work; the coda lens is the primary readout from here on `[measured]` |
| Trajectory classifier (frozen thresholds) | Reference class from the 2,048-pass float64 run | Held-out balanced accuracy 0.74 / 0.90 / 0.91 at 16 / 32 / 64 passes `[measured]` | **F3–F6**, below |
| Recurrence (cycle detection) | The modulo-5 counter must cycle with period 5 | Reference period 5 in 64 of 64 counter trajectories; classified cyclic in 64 of 64 from 16 passes on; recurrence at lag 5 is 1.00 while lags 1–4 are −0.24 to 0.72 `[measured]` | **F3.** Cycles longer than 8 passes are outside the brief's recurrence range and stay unclassified |
| Perturbation ratio | The value the Jacobian implies for a small perturbation | Measured and predicted agree within 3.6% at all 192 operating points of the 32 looped models `[measured]` | **F7.** Below 1 on a chaotic prompt |
| Jacobian spectrum | Dense eigenvalues; the trajectory's class | Arnoldi matches the dense spectrum to 1.4e-5 or better. Settled prompts: spectral radius 0.16–0.97 in 19 of 19. Chaotic prompt: 1.71 `[measured]` | **F8.** Cycles and unsettled states are not visible in a one-pass spectrum |
| Swap test, whole state, pointer task | If the content is held, the output must be the node reached from the donor's link along the receiver's table (computed exactly); if recomputed, the receiver's own answer | Fixed-count models: of 36 swaps, 11 are made before the walk has started and leave the receiver's own answer (0.94–1.00); of the 25 that change the answer, 23 match a held prediction at 0.92–1.00 and two (4-hop queries, one seed) at 0.47 and 0.73. Huginn-like sampled models: own answer kept at 0.89–1.00 when more passes remain than the walk has hops `[measured]` | The Inkling-like sampled models do neither cleanly (below) |
| Swap test, pass counters | The count is not in the input, so it must be in the state | A later pass given an earlier pass's state outputs the shifted count at 1.00 in 36 of 36 in-range cases (in 8 of them the shift is a whole period, so the prediction equals the unshifted one); a state from another prompt carries the donor's start value at 0.83–1.00 `[measured]` | A shift that asks for a count of 20, beyond the trained 16, gives 0.00–0.24 `[measured]` |
| Swap and clear tests on a probe-derived subspace | Same as the whole-state versions | Match the whole-state result in the model where that subspace holds 76–84% of the state's variance `[measured]` | **F9.** Elsewhere they under-capture, and the matched random control stops being a control |
| Clear test, whole state, parity and addition | After clearing, position i can be right again only once enough passes have run | Huginn-like parity: positions within reach 0.99–1.00, beyond reach 0.49–0.58, last position right again exactly six passes later `[measured]` | Inkling-like parity recovers more slowly than a restart would (see "A mean message is not an empty one") |
| Latch test | The cleared states sit at a fixed point (reference class converged) | Restoring update 19 to 15,000 times larger when cleared than when intact, cosine with what was removed 0.91–1.00, in 16 of 16 models `[measured]` | Not tested against a state known not to be at an attractor: the toy has none at these positions |
| Scratch-subspace test | One subspace is scratch by construction in the Inkling-like toy (the output layers cannot read it); the subspace the output layers read is not | Accepts the by-construction subspace in 1 of 4 models and none of the 52 other candidates `[measured]` | Low sensitivity: in 3 of 4 models condition 3 does not beat every control |
| Message necessity (Inkling-like) | With no message a pass repeats pass 1, so the run restarts (exact by construction) | Counters fall to 0.00 without the message, except when the restart lands on the same phase (1.00, 4 of 4 such cases) `[measured]` | None |

## Failure cases

**F1. A linear probe misses a value the model uses.** In the Huginn-like sampled pointer models a linear probe reads
the answer from the last pass's state at 53–62%, where the model's own output is 94–100% correct and a
one-hidden-layer probe reads 95–99%. `[measured]` The output layers are not linear, so "not linearly decodable" is
not evidence of absence. `[inferred]` Both probes are reported from here on.

**F1b. A linear probe finds a value where the output cannot read it.** In `ptr-msg-fixed-s0` the probe for the final
answer reads it at 100%, yet mean-ablating the probe's subspace after the last pass changes the output by a KL of
8e-10, while ablating the same subspace between passes changes it by 0.28. `[measured]` The directions the probe
found presumably lie in the half of the state the output layers do not read (they take the sum of the two block
sums, and the difference is invisible to them). `[inferred]`

**F2. Logit lens.** See the table. `[measured]`

**F3. Long cycles.** The fixed-count pointer models, run far past their trained four passes, settle into cycles at
some positions, mostly of period 10 (periods from 2 to 15 occur). With the brief's recurrence range of 1 to 8 the
classifier cannot see the long ones: 54–55 of the 69 cyclic trajectories in the fitting seed are left unclassified
at 32–64 passes. `[measured]`

**F4. Slow chaos.** Of 41 toy trajectories the reference calls chaotic, the classifier finds 5 at 64 passes, calls 2
cyclic and leaves 34 unclassified. The synthetic chaotic maps are found in 168 of 168. The toy's chaos separates
more slowly than the fitted rate of 0.1 per pass. `[measured]`

**F5. Long drift becomes "converged".** A constant step is a shrinking share of a growing state, so at 128 passes all
168 synthetic drift trajectories have a relative step below the convergence threshold and take that label (they are
all labelled drifting at 8 to 64 passes). `[measured]` The analysis code now reports, next to every label, which
rules each trajectory meets, so a trajectory labelled converged that still meets the drift rule is counted.

**F6. The counting model does not drift (a failed prediction).** I labelled the counter that counts up as drifting
by construction. It is not: its state moves by 0.3–1.5 times its own norm per pass (medians), with consecutive
updates at cosines between −0.6 and 0.4 within the 16 trained passes (down to −0.73 later). It encodes the count as a sequence of unrelated states, not as steady movement along a
direction. The classifier leaves all 64 of its trajectories unclassified at 8 and 16 passes, which is the correct
reading of what the state does. `[measured]` Run past its trained range it ends in cycles of period 6, 9, 12 or 13,
or in no recognisable class. `[measured]`

**F7. Perturbation ratio below 1 on a chaotic prompt.** For `ptr-iter-fixed-s1` the reference class of the measured
prompt is chaotic and the full-sequence Jacobian at pass 64 has spectral radius 1.71 with six eigenvalues above 1.
The ratio of output to input difference for random perturbations is 0.41–0.57. A random perturbation in 896
dimensions almost entirely misses six expanding directions. `[measured]` The brief's reading "below 1 is contraction"
holds per random direction and says nothing about the worst direction; the same caution applies to the published
0.892 for Huginn. `[inferred]`

**F8. What a one-pass spectrum does not show.** The modulo-5 counters cycle while their one-pass Jacobian has
spectral radius 0.57–0.75 and no eigenvalue above 0.9; the product over the five passes of the cycle has spectral
radius 0.06–0.24, a stable cycle. `[measured]` And a state that is still moving can have a contracting one-pass
Jacobian: `ptr-iter-fixed-s0` moves by 0.97 of its norm per pass at pass 64 with spectral radius 0.45. `[measured]`
The brief expected cycles to show as complex pairs near the unit circle. That happened once, in a different
situation: a slowly oscillating, unsettled prompt (`ptr-msg-sampled-s0`) has a complex pair at modulus 1.026.
`[measured]` Inkling at three passes is not at a fixed point, so a one-pass spectrum there cannot decide stability
by itself. `[inferred]`

**F9. Probe-derived subspaces, and the control that is meant to check them.**
- Swapping one link's probe subspace reproduces the whole-state swap in `ptr-iter-fixed-s0` (share matching the exact
  prediction 1.00) and mostly fails in the Inkling-like fixed models (0.12–0.50 in 11 of 14 swaps; 0.85–1.00 in the
  other three, all of them with one pass remaining).
  Swapping all links' subspaces together (27–45 dimensions) changes as many answers as the whole-state swap in the
  Huginn-like models (0.30–0.60 against 0.32–0.60) and fewer in the Inkling-like ones (0.31–0.66 against 0.70–0.73).
  `[measured]`
- Clearing up to 16 linear directions of the parity value wipes it in the Huginn-like models and has no effect in the
  Inkling-like ones (accuracy 0.97–1.00) or in any addition model. The search for directions hit its cap of 16 in
  all 16 models, so the value was still linearly decodable after 15 had been removed. `[measured]`
- When the candidate subspace holds most of the variance (64–89% for parity in the Huginn-like models), a random
  subspace of matched variance overlaps it (0.33–0.40 against 0.25 by chance) and has the same effect. The control
  then cannot separate "this subspace" from "any large part of the state". `[measured]` Overlap and variance share
  are reported next to every control from here on.

## Stored or recomputed: what the toy models turned out to do

The brief treats this as the distinction that matters most. The toy models cover both sides, which is what makes the
swap and clear tests checkable. `[measured]` throughout:

- **Recomputed, and rewritten at the speed of the original computation.** Parity and addition models sit at a fixed
  point from which every value can be rebuilt from the input. In the Huginn-like parity models, after clearing the
  whole state the answers return as a wave of two positions per pass, never faster.
- **Refreshed every pass (a pipeline).** The Huginn-like sampled pointer models keep the whole chain of intermediate
  nodes and rebuild every link at every pass. A swapped state is flushed when more passes remain than the walk has
  hops (own answer kept at 0.89–1.00) and gets through only when few remain (0.09–0.60 match the swap's prediction).
- **Held.** In the fixed-count pointer models the answer follows the swapped state (at 0.92–1.00 in 23 of the 25
  swaps that change it). In the counters the count exists nowhere but the state, and shifting the state in time
  shifts the output with it.
- **Held and not recovered.** The Inkling-like sampled pointer models follow the message. After a swap they keep their
  own answer on 2-hop queries only when three or more passes remain (0.71–0.97), and on 3- and 4-hop queries not
  even with five passes left (0.10–0.16). They match the swap's exact prediction in 0.09–0.83 of cases, so the
  outcome is neither clean recomputation nor a clean hand-over.

Two further observations bear on Inkling, which was trained at a fixed three passes. `[measured]`:

- Fixed-count pointer models have no fixed point at the answer. They are right at four passes (0.98–1.00 at every
  hop count) and mostly wrong on multi-hop queries at three or six: accuracy is at most 0.50 in 22 of the 24
  model-by-hop-count cells (the two exceptions are 0.91 and 0.99). Far past four passes, only 15–19 of 64 query
  positions settle; the rest cycle, are chaotic or have no class.
- Settling is not the same as staying right. The Inkling-like sampled pointer models converge at 444 of 448
  positions, yet their accuracy falls from 1.00 at six passes to 0.61–0.73 at 16–64. The Huginn-like ones hold
  0.97–0.99.
- A mean message is not an empty one. In the Inkling-like parity models, replacing the state by its mean leaves the
  last position wrong for five further passes and right after six in only 46–92% of prompts, with positions within
  reach at 0.82–0.99. Giving the next pass no message at all is an exact restart.

## Thresholds

Frozen in `thresholds.yaml` on 2026-11-30. The selection rule was written before any toy data existed; one amendment
to it (two flaws found on synthetic systems) predates any toy trajectory being classified, and both are recorded in
the file. Fit and held-out sets are split by seed. `[measured]`

| Threshold | Value | Meaning |
|---|---|---|
| `tail` | 3 | passes at the end of the window that every rule looks at |
| `max_lag` | 8 | longest recurrence lag (fixed in advance from the brief) |
| `converged_step` | 0.01 | largest relative step in the tail below this: converged; return distance at some lag below this: cyclic |
| `drift_update_cosine` | 0.95 | consecutive updates at least this aligned, and |
| `drift_step_ratio` | 0.9 | smallest over largest update in the tail at least this: drifting |
| `chaos_rate` | 0.1 | separation rate of a twin started 1e-4 away, per pass, above this: chaotic |
| scratch test "much less" | 0.05 | effect after the last pass over effect between passes below this |
| probe decodable | 0.5 | selectivity (fixed in advance) |

Balanced accuracy over the classes present, by how many passes the classifier sees:

| Passes seen | Fit | Held out | Held-out recall: converged | cyclic | drifting | chaotic |
|---|---|---|---|---|---|---|
| 8 | 0.580 | 0.498 | 0.602 | 0.000 | 0.724 | 0.664 |
| 16 | 0.787 | 0.741 | 0.965 | 0.603 | 0.724 | 0.672 |
| 32 | 0.911 | 0.902 | 0.993 | 0.912 | 1.000 | 0.704 |
| 64 | 0.917 | 0.914 | 0.994 | 0.949 | 1.000 | 0.712 |
| 128 | 0.667 | 0.665 | 1.000 | 0.956 | 0.000 | 0.704 |

The score averaged over 16, 32 and 64 passes is 0.871 on the fitting seeds and 0.852 held out; 120 of 2,400 grid
points lie within the tie margin, so several nearby settings would do as well. `[measured]`

Right, abstained and wrong, both seeds together:

| Passes seen | Toy models: right | abstained | wrong | Synthetic systems: right | abstained | wrong |
|---|---|---|---|---|---|---|
| 8 | 2,697 | 1,918 | 16 | 358 | 310 | 4 |
| 16 | 4,341 | 267 | 23 | 537 | 135 | 0 |
| 32 | 4,419 | 122 | 26 | 648 | 24 | 0 |
| 64 | 4,457 | 99 | 11 | 648 | 24 | 0 |
| 128 | 4,460 | 96 | 11 | 504 | 0 | 168 |

What these numbers support, and what they do not. `[measured]` unless marked:

- **Converged** is reliable from 16 passes. Three passes (Inkling as shipped) are too few for any class: they give
  two steps between states, and the rules look at a tail of three. `[inferred]`
- **Cyclic** is reliable for periods up to 8 (the counter, the synthetic cycles) and blind beyond (F3).
- **Drifting** is validated on synthetic maps only, and only up to 64 passes (F5, F6).
- **Chaotic** is validated on synthetic maps; on trained toy models it finds 5 of 41 (F4).
- Trajectories without a reference class (quasi-periodic maps, unsettled pointer positions) are left unclassified in
  319 of 337 cases at 64 passes; 13 of the 18 that get a label are the up-counter's long-run cycle, called cyclic.

The scratch test's cut-off: the grid value 0.05 is the only one that scores best on the cases declared in advance
(balanced accuracy 0.875 on the fitting seed, 1.000 held out, 12 cases). One declared case is wrong at every cut-off:
the answer subspace of F1b. Adding the case defined after the preview (the subspace the output reads) gives the same
cut-off (0.917, 1.000, 16 cases). Twelve to sixteen cases is a small basis. `[measured]`

## Checks on the measurements themselves

- The two re-runs made for clean provenance (the threshold fit, and the Jacobian and scratch sections of the battery)
  reproduce the first pass exactly, to the six significant digits stored. `[measured]`
- "No message" in the Inkling-like toy equals a restart exactly, and editing the state a pass reads equals the
  corresponding hook on the real implementation; both are unit tests. `[measured]`
- The perturbation ratio at 10% of the state norm (the size used in arXiv 2609.19934) is within 3.7% of the
  small-perturbation value at all 192 operating points. `[measured]`

## What this changes for the next phases

All `[inferred]`:

1. Lead with whole-state swaps and their exact predictions. Use subspace swaps to localise afterwards, and print the
   control's overlap and the candidate's variance share with every result.
2. Report a linear and a non-linear probe side by side, and check any decodable subspace against the output
   layers before calling it "used".
3. Do not read stability from a random-perturbation ratio or from a one-pass spectrum away from a fixed point. Use the
   twin-separation rate over many passes, and Jacobian products along the trajectory where a cycle is suspected.
4. On Huginn, expect the classifier to abstain on slow chaos and long cycles; report the unclassified share and what
   the statistics of those trajectories look like, as the brief already requires.
5. On Inkling beyond three passes, treat "the state settles" and "the output stays right" as two separate
   measurements. The toy shows one without the other.

## Limits

- Two seeds per configuration; "held out" means the second seed. Counts such as "1 of 4 models" are small.
- The models are tiny and the tasks are small instances. The pointer task was cut to 10 nodes and 4 hops after
  larger instances did not train on the CPU (D28).
- Jacobians and perturbation ratios are for one prompt per model.
- The running-parity models do not cycle; they converge. The cycle the brief expected to check against is provided
  by the modulo-5 counter instead.
- The verdict rule of the scratch test (D35) and one of its calibration cases (D34) were written after toy results
  had been seen. Neither used any data from Huginn or Inkling.

## Added 2026-12-03: three re-checks on the trained toys

Run after Phase 3, on the workstation, with the models of Phase 1 as they are. Nothing was retrained and no
threshold was touched. Predictions were written first (`NOTES/decisions.md`, D81) and are scored in D82: eight of
sixteen held.

**The scratch-subspace test with controls of the right size** (`scratch_controls_v1/`). On Inkling, controls
matched in variance pooled over the passes turned out to be 1.4 to 3.5 times smaller in edit than their
candidates. The same construction was used here. Run again on the eight pointer-task models with those controls,
with controls matched in variance within a pass, and with every control's edit rescaled to the candidate's size:

- On the toys the mismatch is small: a candidate's edit is 0.99 times its median control's at the median (0.40 to
  2.92 over 56 candidates and the states edited). `[measured]`
- The table above stands. With any of the three kinds of control the test accepts the subspace that is scratch by
  construction in one model of four, and none of the other 52 candidates. Of 112 verdicts on conditions 3 and 4,
  8 change with edits of matched size and 4 with controls matched within a pass. `[measured]`
- The controls are not reproducible to the last bit: in this re-run with the original seeds, one of 56 verdicts
  differs from the stored one because the 20 controls of one model came out as other subspaces. `[measured]` The
  construction completes a basis with an SVD whose null-space vectors are arbitrary. `[inferred]` A candidate
  that beats 19 or 20 of 20 controls can therefore flip between runs.
- The frozen `scratch_much_less_ratio` does not depend on any of this: it was fitted on each candidate's own
  two effects, with no control in it.

**One pass more than trained** (`extra_pass_v1/`): the twelve message-passing toys of the pointer, parity and
addition tasks, run to two passes beyond the count n the fixed-count toys were trained with.

| Toy | Trained at | Accuracy with n-1, n, n+1, n+2 passes | State of pass n+1 is most like | How far it goes back along the last pass's signature |
|---|---|---|---|---|
| pointer, seed 0 | 4 | 0.32, 1.00, 0.26, 0.32 | pass 3 | 0.86 |
| pointer, seed 1 | 4 | 0.50, 1.00, 0.43, 0.50 | pass 3 | 0.74 |
| pointer, seed 0 | 1 to 6 | 0.96, 1.00, 1.00, 1.00 | pass 4 | -0.26 |
| pointer, seed 1 | 1 to 6 | 0.86, 1.00, 1.00, 1.00 | pass 4 | -0.16 |
| parity, both seeds | 6 | 0.93 to 0.94, 1.00, 1.00, 1.00 | pass 6 | -0.18 |
| addition, both seeds | 6 | 1.00 throughout | pass 6 | (the signature is under 0.01 of the state) |

`[measured]`

- **A pointer toy trained at a fixed count is right at that count and at no other.** After the last trained pass
  it cycles with period 2 in what marks the pass: the state of pass 5 is put at pass 3 by a pass-index probe
  (78% and 68% of positions) and that of pass 6 at pass 4 (89% and 73%), without the right answer. `[measured]`
- **The same toy trained with a sampled count holds its answer** and its state moves on in the same direction.
  `[measured]`
- **The parity and addition toys converge**, fixed count or sampled: by pass n the state has stopped moving and
  further passes change nothing. `[measured]`
- So what an extra pass does depends on whether the task is solved by settling or by a sequence of different
  steps. Where it is a sequence and the count is fixed in training, the trained count is a peak and one phase of
  a cycle, which is one of the three answers the brief's first question allows for Inkling. `[inferred]`

**The "where found" test on toys with known answers** (`where_found_v1/`): the test Phase 3 ran on Inkling's
Jacobian directions, on eight message-passing toys (1,617 direction sets from dense Jacobians).

- **Persistence reads the eigenvalue.** The share of a cleared direction still missing in the next state follows
  the modulus (rank correlation 0.97 in raw coordinates, 0.94 in the reader's view), for edits of 19% of the
  state at the median. Of the sets with modulus below 0.5, 97% stay below 0.6. `[measured]`
- **The test returns zero where the output cannot read.** The antisymmetric part of a direction, which the output
  layers cannot read by construction, changes the output by at most 7.5e-9 nats in 1,617 cases; its controls by
  up to 4.7 nats. `[measured]`
- **Content known to be carried lies along the leading directions, without an eigenvalue near 1.** In the counter
  toys the leading directions lie 0.44 to 0.54 inside the subspace that separates the counts (mid-spectrum
  directions 0.09 to 0.19; chance 0.03 to 0.07), and the direction most inside it has an eigenvalue of 0.46 and
  0.66 at the median. `[measured]` A value held against small errors is held by a contracting map. `[inferred]`
- **The test often returns nothing for content that is known to be carried.** Clearing the count's direction in
  what the next pass reads changes the counter toys' output by 3e-9 nats (`cnt_lin`) and 3e-7 nats (`cnt_mod`)
  at the median, which is the rounding of float32. It is above every control at 34 of 128 operating points, and
  in the `cnt_mod` toys it reaches 1.7 and 5.5 nats at single points. `[measured]` Corrected on 2026-12-05: this
  bullet said "by less than 1e-6 nats" without "at the median". A null in output effect from this test does not
  show that a direction carries nothing. `[inferred]`
