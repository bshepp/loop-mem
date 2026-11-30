# Phase 2 summary: replication on Huginn-0125

Phase 2 asks whether the harness, run on a model that other groups have already studied, finds what they found.
This note states what matched, what did not, and what that implies for trusting the harness on Inkling.

Every claim is tagged `[measured]` (from a run in this repository), `[replicated]` (a published result reproduced
here) or `[inferred]` (an interpretation). All numbers come from generated tables: `local_v1/tables.md` (the
pilot), `slow_modes_v1/tables.md` (the predictions), `swaps_v1/tables.md` (the swap tests) and
`midpoint_v1/tables.md` (two checks made afterwards).

**What this note rests on.** A pilot on the workstation's CPU (19 prompts, 575 token positions) and three small
runs that followed it. That is enough to say which behaviours occur and whether the instruments agree with each
other. It is not enough to estimate how often a rare behaviour occurs. The full run needs a GPU and has not been
made.

## In brief

- The published picture is reproduced. Most positions reach a fixed point that does not depend on the initial
  state, and a few prompts end on an orbit. `[replicated]`
- The harness adds what the Huginn literature does not report: eigenvalues of the one-recurrence map, prompt by
  prompt. At a prompt's last position the leading one has modulus 0.76 to 0.88. Where the rate at which the step
  shrinks on the trajectory and the eigenvalue can both be measured, they agree to within 0.004. `[measured]`
- Ten predictions about those eigenvalues were written down and committed before the run that tested them. Eight
  held and two missed: one eigenvalue is a spiral where I predicted a straight approach, and one is inside the
  unit circle where I predicted outside. Both misses are described below with the same weight as the hits.
  `[measured]`
- Positions that have not settled by recurrence 512 are more common here than published: 9 of 575 positions, in 2
  of 19 prompts, against 0.05 to 0.14% of tokens. The sample is small, and the published detector would probably
  not count orbits as small as these, so this is not yet a disagreement. `[measured]`, the last part `[inferred]`
- The classifier with the frozen thresholds under-counts. It labels 566 of 575 positions converged, while 27 are
  still moving at recurrence 512. `[measured]`
- The swap tests find recomputation, not storage, which is the known answer for Huginn. `[replicated]`
- Implication: the trajectory measures, the Jacobian code and the swap tests can be used on Inkling as they are.
  The main cautions that carry over: a spectrum taken at one state says little about a trajectory that is not at
  a fixed point, and the classifier's "converged" has to be reported next to a count of positions that are still
  moving.

## What was run

| | |
|---|---|
| Model | `tomg-group-umd/huginn-0125` at revision `bb6621b6`, official weights, float32, CPU. Its repository code was read and pinned by hash before use (`NOTES/architecture_huginn.md`) |
| Pilot (`local_v1`) | 19 prompts from `data/prompts_v1.jsonl`: three each of arithmetic, two-hop questions, pointer chasing, prose and code, and two each of two controls (repeated text, shuffled text). 9 to 48 tokens. 512 recurrences from a seeded random initial state, with a twin started 1e-4 away. 575 positions: the first position of each prompt is left out, because it does not depend on the prompt |
| On part of the pilot | Perturbation table: 14 prompts. Jacobian at the last position, recurrences 16 and 64: 7 prompts, and of the whole-sequence map on the two of at most 16 tokens. Second initial state: 5 prompts |
| Predictions (`slow_modes_v1`) | 5 prompts, 10 positions, 256 recurrences: leading eigenvalues of the map at one position |
| Swap tests (`swaps_v1`) | 58 ordered pairs of prompts of equal token length, among 34 prompts. The swap is made after recurrence 32 and followed for 8 |
| Check made afterwards (`midpoint_v1`) | 2 prompts, started at and near the mean state of their orbit, 192 recurrences |
| Thresholds | `thresholds.yaml` as frozen in Phase 1, unchanged |
| Precision | Weights and forward pass in float32; Jacobian products in float32; Arnoldi in float64. The noise level of the relative step is about 8e-7 |

The pilot was planned for 42 prompts and ended at 19. I ran test suites next to it, the workstation ran short of
memory, and the pilot was stopped (D52). Its 19 records are complete. The prompts were taken in rounds across the
categories, so the 19 are balanced.

Against the approved plan for this phase:

| Planned | Done |
|---|---|
| One 512-recurrence trajectory per prompt | 19 prompts of a pilot; the full set waits for a GPU |
| Several initial states per prompt | Two, on 5 prompts |
| Class fractions against arXiv 2604.11791 | Computed; too few prompts to compare rates |
| Perturbation ratio with a sensitivity table | Done on 14 prompts |
| Jacobian spectra at recurrences 4, 8, 16, 32, 64, per position and whole-sequence | Recurrences 16 and 64 at the last position (7 prompts), whole-sequence on 2, and 10 chosen positions at 64 and 256 |
| Clear and swap tests on the loop state | Swap tests on 58 pairs. The clear test was not run on Huginn; a second initial state and a swapped-in state both replace the whole state, which is the harsher version of it `[inferred]` |

## What matched

| Published | Here | Verdict |
|---|---|---|
| Trajectories converge to a fixed point, orbit, or drift in one direction ("sliders"). Three prompts, qualitative (Geiping et al., arXiv 2502.05171) | 566 of 575 positions are labelled converged at 512 recurrences, and the median relative step reaches the float32 noise level by recurrence 96. Two prompts end on an orbit: in `twohop-0155` the state at position 10 turns by about 2.3 radians per recurrence and every later position keeps moving too, and `prose-0048` alternates between two states from position 26 on. No position is labelled drifting at 512 `[measured]` | Convergence and orbits `[replicated]`. No slider in 19 prompts `[measured]` |
| The end state does not depend on the initial state (same paper, up to five initial states, qualitative) | On 5 prompts a second initial state ends at a median relative distance of 8.7e-7, which is noise, with the same top-1 token at every position in 5 of 5. The largest distance, 0.035, is at the orbit positions of `twohop-0155` `[measured]` | `[replicated]` |
| The relative update falls "from 0.92 to 0.019" over 32 steps and is "below 0.03" beyond step 16 (Dau et al., arXiv 2609.19934) | Median 0.865 at recurrence 2, 0.046 at 16, 0.0024 at 32; means 0.860, 0.048, 0.0042 `[measured]` | The fall to recurrence 16 `[replicated]`. At 32 ours is 5 to 8 times smaller (next section) |
| A perturbation shrinks: "per-iteration noise ratio" 0.892 at 32 steps, procedure not fully stated (same paper) | 0.84 to 0.85 per recurrence over 32 recurrences when every position is perturbed (median of 14 prompts; 0.73 to 0.95 across prompts), whether the perturbation is 1% or 10% of the state and whether it is injected at recurrence 4, 16 or 32. Over a single recurrence, 0.65 to 0.66. Perturbing the last position only, 0.74 to 0.75 over 32 `[measured]` | Below 1 `[replicated]`. The same kind of quantity, not the same number |
| Swapping the injected input flips the final output in 30 of 30 cases; the old answer's rank decays within 2 recurrences. "Continuous recomputation from the injected encoding with a 2-recurrence memory, not a memory buffer" (Wang and Reid, arXiv 2609.01924) | In 58 pairs, a state continued with another prompt's input is nearer that prompt's trajectory than its own after 2 recurrences in 40 pairs, after 3 in 17 and after 4 in 1. The receiver's own final token is the top-1 output in 17 of 57 pairs after one recurrence and in 3 of 57 after eight; the donor's in 10 and then 33 `[measured]` | Recomputation, and the crossover at two to three recurrences `[replicated]`. The new output arrives more slowly here (next section) |

Two remarks on the table.

The state-swap and injection-swap halves of the swap table are one computation read from two sides: the state of
one prompt continued with the input of another. Where both orders of a pair were run (40 of the 58) the numbers
are identical. They are not two independent tests. `[measured]`

What looks like a slider in a short window can be slow convergence. With 128 recurrences in view, 39 positions
labelled converged also meet the classifier's drift rule; with 512 in view, none does. `[measured]` One prompt,
`shuffle-0088`, approaches its fixed point along a line (a real positive eigenvalue of 0.968, below) and is at the
noise level by recurrence 256. The published sliders were seen in runs of 64 to 128 steps; whether they are of
this kind cannot be told from here. `[inferred]`

## What did not match, or cannot be compared

**How often positions fail to settle.** Published (Blayney et al., arXiv 2604.11791, 128 recurrences): 0.05 to
0.14% of tokens, 0.83 to 2.81% of examples. Here, with the frozen classifier: at 128 recurrences 11 of 575
positions (1.9%) in 3 of 19 prompts are not labelled converged; at 512, 9 positions (1.6%) in 2 of 19 prompts (95%
interval for 2 of 19: 3% to 31%). `[measured]` That is higher than published, and three things stand between it
and a disagreement. The sample is 19 prompts. The prompts are different. And the detectors are different: the
published one works on the cosine between a token's state and its final state, with a threshold of 0.05, while the
orbits found here move the state by 2 to 10% of its length per recurrence, which changes that cosine by about
0.005 or less. The published detector would probably not count them. `[inferred]` The full run should apply the
published detector, whose code is public, next to ours.

**What the classifier calls converged.** The frozen rule is a relative step below 1% over the last three
recurrences. At recurrence 512, 27 positions still move by more than 1e-5, twelve times the noise level: the 9
that the classifier labels cyclic or unclassified; 14 more positions of `prose-0048`, which alternate with a
constant step of 0.15 to 0.99% up to the last recurrence and are labelled converged; and 4 positions of
`arith-0020`, still spiralling in with a step of 2e-5 to 4e-5. `[measured]` The thresholds stay frozen. From here
on both numbers are reported: the classifier's label, and the count of positions whose step is above the noise
level.

**Step size at recurrence 32.** Published 0.019; here 0.0024 (median) to 0.0042 (mean). `[measured]` The published
curve levels off after step 16, while ours keeps shrinking by about 0.83 per recurrence until it reaches float32
noise near recurrence 96. Which state, which norm and which arithmetic the published number uses is not stated.
Half-precision arithmetic might put a floor at that level; that is a guess, and the full run can test it by
running the forward pass in bf16 once. `[inferred]`

**The ratio 0.892.** No choice of size, injection point or horizon that we tried gives a median of 0.892; single
prompts range up to 0.95. `[measured]`

**How fast the new output arrives after an injection swap.** Published: the new answer is near rank 1 within 4
recurrences, in all 30 cases. Here the donor's token is the top-1 output in 20 of 57 pairs after 4 recurrences and
33 of 57 after 8. `[measured]` The published pairs differ by one word and ours are unrelated prompts, and "near
rank 1" is weaker than top-1, so the two are not the same measurement. For scale: from a random initial state the
model has its final top-1 token at 81% of positions by recurrence 8, and after a swap the distance to the
trajectory being rebuilt falls by 0.83 to 0.85 per recurrence from a start of 1.2, against 0.80 per recurrence
from a start of 0.69 for a random initial state. `[measured]` A swapped-in state is rebuilt at the usual pace from
a worse starting point. `[inferred]`

**The published spectral radius of 0.24** (arXiv 2604.11791) is of the linear part of the update, which its
authors say does not strictly apply to Huginn because Huginn normalises its state. Our eigenvalues are of the
whole one-recurrence map. They are different objects and are not compared. `[inferred]`

## Eigenvalues of the one-recurrence map

The Huginn literature reports no per-prompt spectra, so there is nothing published to replicate here. The check is
internal: two independent measurements of the same number, and predictions made in advance.

**At the last position.** For 7 prompts, at recurrences 16 and 64, the leading eigenvalues of the map at the last
position have modulus 0.76 to 0.88. Almost all are complex pairs, and none is above 0.9. For the whole-sequence
map on two prompts: 0.86 to 0.89. `[measured]`

**The step shrinks at the rate of the leading eigenvalue of the whole sequence.** On the two prompts where the
whole-sequence spectrum was computed, the largest step shrinks per recurrence by 0.878 and 0.890 late in the run,
and the leading eigenvalue has modulus 0.882 and 0.891. `[measured]`

**The slowest mode can sit at an earlier position.** Huginn is causal, so the Jacobian of the whole-sequence map
is block lower triangular and its eigenvalues are those of the maps at the single positions (checked densely on a
small model built from the same code). On 6 of the 7 prompts the step at the last position shrinks more slowly, by
0.06 to 0.20 per recurrence, than the eigenvalue of the last position's own map allows. `[measured]` The slow mode
then belongs to an earlier position, and every later position inherits it. `[inferred]`, tested next.

**Ten predictions.** From the pilot's step sizes alone, I named for five prompts the position where the slow or
unsettled mode should sit, and gave a range for the leading eigenvalue there and at the position before it. The
ranges were committed before the run (D43, D46, D52).

| Prompt | Position | Predicted | Found | |
|---|---|---|---|---|
| `code-0036` | 36 | modulus 0.975 to 0.985 | 0.979 | held |
| `code-0036` | 35 | below 0.90 | 0.869 | held |
| `shuffle-0088` | 10 | 0.965 to 0.973 | 0.968 | held |
| `shuffle-0088` | 9 | below 0.955 | 0.762 | held |
| `twohop-0155` | 10, at the mean state of the orbit | 0.98 to 1.10, angle 1.9 to 2.6 radians | 1.027, angle 2.34 | held |
| `twohop-0155` | 9 | below 0.90 | 0.801 | held |
| `prose-0048` | 26, at the mean state of the orbit | negative real, 1.0 to 1.5 | negative real, 0.873, Arnoldi not converged | **missed** |
| `prose-0048` | 25 | below 0.97 | 0.809 | held |
| `arith-0020` | 8 | positive real, 0.980 to 0.990 | complex pair, modulus 0.986, angle 0.37 | **missed** |
| `arith-0020` | 7 | below 0.90 | 0.804 | held |

`[measured]` In all five prompts the position before the named one has a leading eigenvalue well inside the unit
circle, and in four of the five the named position has one within 0.05 of it or outside it.

Where a position is settling slowly, the trajectory and the Jacobian give the same rate and the same turn:

| Prompt, position | Step shrinks per recurrence by | Leading modulus | Angle between late steps | Angle of the eigenvalue |
|---|---|---|---|---|
| `code-0036`, 36 | 0.979 | 0.979 | 0.28 | 0.26 |
| `shuffle-0088`, 10 | 0.969 | 0.968 | – | 0 (real) |
| `arith-0020`, 8 | 0.985 | 0.986 | 0.38 | 0.37 |

`[measured]` The angle for `shuffle-0088` is not given because its step is at the noise level before the stretch
over which the angle is taken.

## The two misses

**`arith-0020`, position 8.** I predicted a real positive eigenvalue, a state sliding straight towards its fixed
point. The modulus is as predicted and the eigenvalue is a complex pair: the state spirals in, turning by 0.37
radians per recurrence. `[measured]` The mistake was in my reading of the pilot: a cosine of 0.9 between
consecutive steps is already a turn of about 0.4 radians. `[inferred]`

**`prose-0048`, position 26.** I predicted that a state alternating between two values sits around a
fixed point that repels, with a negative real eigenvalue of modulus at least 1 at the midpoint. The eigenvalue
found there is negative and real with modulus 0.873, from the one Arnoldi run of the ten that did not converge.
`[measured]`

**A check made afterwards.** An eigenvalue says what the map does to a state near the point where it was taken,
and that can be tried without a Jacobian: start the model at the mean state and follow it. This check was designed
after the predictions were scored, so it tests nothing in advance. What each outcome would mean was written down
before it ran (D53, D54).

| Prompt, position | The eigenvalue at the mean state says | Started at the mean state, the model |
|---|---|---|
| `twohop-0155`, 10 | It leaves: modulus 1.027, turning by 2.34 radians per recurrence | Leaves. The step grows by 1.037 per recurrence over recurrences 8 to 40, turning by 2.31 radians, and the state is on the orbit again by about recurrence 100 |
| `prose-0048`, 26 | It stays: modulus 0.873 | Leaves. The steps flip sign and grow from 1.6% of the state to the cycle's 10.4%, and the state is on the two-state cycle again by recurrence 24 |

`[measured]` On `twohop-0155` the eigenvalue describes what the model does. On `prose-0048` it does not. Starts a
quarter and half of the way from the mean to the cycle also end on the cycle, and no start settled. So the
picture behind the prediction, a point between the two states that repels, fits what the model does `[inferred]`,
and the number predicted for it was still not found: the miss stands.

**Why the eigenvalue was wrong there.** One more measurement, also made afterwards. The state at the mean was moved
along the direction of the flip by a share of its length, the map was applied, and the response per unit of
displacement was compared with the Jacobian's own product with that direction, which needs no Arnoldi run. The
table gives the factor by which the displacement comes back along the same direction; -1 is a flip that neither
grows nor shrinks.

| Displacement (share of the state's length) | Towards the cycle state of recurrence 256 | Towards the other one |
|---|---|---|
| Small enough: the Jacobian's product | -0.961 | -0.961 |
| 0.1% | -0.957 | -0.965 |
| 1% | -0.925 | -1.001 |
| 3% | -0.865 | -1.089 |
| 5% (the cycle's states are at 5.2%) | -0.818 | -1.178 |
| 10% | -0.738 | -1.275 |

`[measured]`

Two things were wrong at once. `[inferred]`

- The Arnoldi estimate that had not converged was probably too low. Along the flip direction the Jacobian
  multiplies a small displacement by -0.961, and that direction is close to an eigenvector (the product is within
  0.06 of a multiple of it), so the leading eigenvalue is likely near -0.96, not -0.873.
- The Jacobian, however exactly computed, describes displacements of about 0.1% of the state. At 1% the response
  already differs from it by 6 to 7%, and on one side it passes -1, the point where a flip stops shrinking.

Along the flip direction even the exact product is inside the unit circle, so the modulus of 1.0 to 1.5 that I
predicted is not there. The cycle lives at a scale that the Jacobian at the mean state does not describe.

On `twohop-0155` the same comparison agrees with the Jacobian's product to 0.4% at a displacement of 0.1% and to 3
to 4% at 1%, and differs from it by 11 to 21% at 5%, about the radius of the orbit (4.7%). `[measured]`

**A spectrum at one state of an orbit.** At position 10 of `twohop-0155` the leading modulus is 1.082 at the state
of recurrence 64, 0.781 at the state of recurrence 256 and 1.027 at the mean state. At position 26 of `prose-0048`
it is 0.778 at the state of recurrence 256. `[measured]` A single state on a trajectory that never settles can
show a contracting map. Phase 1 found the same on the toy models (failure case F8).

## What this implies for trusting the harness

**Supported.**

- *Trajectory measures.* Step size, update cosine, twin distance and the decoded output reproduce the published
  picture, with six decades between a first step and the float32 noise level. `[replicated]`
- *The Jacobian code on a real model.* Its eigenvalues agree with rates and angles measured on trajectories that
  never touch a Jacobian, and it located the slow mode at the predicted position in all five prompts.
  `[measured]`
- *Comparing a Jacobian product with a real displacement.* The comparison written for Inkling (D49) was made on
  Huginn at two positions: for a displacement of 0.1% of the state the two agree to 0.3 to 0.7%. `[measured]`
- *The swap tests do not manufacture memory.* On Huginn they return "recomputed", the known answer. In Phase 1
  the same tests found memory in toy models built to have it. Both directions are now covered. `[measured]`

**Cautions that carry over to Inkling.**

- *One spectrum is not the long-run behaviour.* Inkling's three passes never reach a fixed point, so every
  spectrum there is taken at a moving state. It describes the map at that state and nothing more. The Phase 3
  Jacobian run already moves the state along the leading directions and compares the response (D49); that direct
  check, not the eigenvalue alone, is what a stability claim will rest on. On Huginn it went both ways: where the
  eigenvalue said the state leaves, it left at the predicted rate and angle; where it said the state stays, it
  left anyway. On Huginn the linear description was good to 1% for displacements of 0.1% of the state and off by
  3 to 7% for displacements of 1%; the size up to which it holds on Inkling has to be measured, not assumed.
- *An Arnoldi run that has not converged is not a result.* The one such run here reported 0.873 where the
  Jacobian's own product along the flip direction gives 0.961. Such runs are already recorded as unconverged;
  from here on their eigenvalues are left out of any claim.
- *"Converged" is a label with a 1% tolerance.* A persistent cycle smaller than that is labelled converged. On any
  run past Inkling's shipped loop count, the count of positions above the noise level is reported beside the
  label.
- *My readings of trajectories were wrong twice in ten.* Predictions keep being written down before the run that
  tests them, so that this stays visible.

**Not tested by this phase.** Probes and subspace interventions: Huginn has no stored value for them to find, so
their validation is Phase 1 alone. The GPU path. Prompts longer than 48 tokens.

## Limits

- 19 prompts of a planned 42, themselves a pilot for the full set; one run each, except 5 prompts with a second
  initial state.
- Rates of rare behaviours cannot be estimated from this sample.
- Jacobians were computed at the last position in the pilot and at 10 chosen positions afterwards, not at every
  position; 4 to 8 eigenvalues each. In the pilot's tables the eighth eigenvalue of a run is not reliable (D41);
  nothing here uses it.
- The two checks made after the predictions were scored cover two prompts and one position in each. They explain
  one miss; they were not predicted.
- The swap follow-up takes a prompt's final token at recurrence 64, the pilot at 512.
- The model answers few of the task prompts: its top-1 first answer token is right on 2 of 3 arithmetic prompts, 2
  of 3 pointer prompts and 0 of 3 two-hop prompts. Nothing here is a claim about how it computes an answer.

## Open for the full run

1. All prompts on a GPU, with the published detector next to ours, to settle the rate of positions that do not
   settle.
2. The forward pass once in bf16, to test whether that explains the published step size at 32.
3. Spectra at every position for a sample of prompts, since the slow modes are not at the last one.
