# Phase 2 summary: replication on Huginn-0125

Phase 2 asks whether the harness, run on a model that other groups have already studied, finds what they found.
This note states what matched, what did not, and what that implies for trusting the harness on Inkling.

Every claim is tagged `[measured]` (from a run in this repository), `[replicated]` (a published result reproduced
here) or `[inferred]` (an interpretation); the numbers in every table are `[measured]` unless a row cites a
published value. All numbers come from generated tables (audited against them on 2026-12-05,
`NOTES/decisions.md`, D133: one sentence on the swap table was made exact, and six figures could not be traced
to a generated file and are listed there):

| Folder | Run | Tables |
|---|---|---|
| `gpu_v1/` | the full prompt set on a cloud GPU, float32 | `tables.md`, `d59_scores.md`, `published_detector.md`, `compare_local_v1.md` |
| `gpu_bf16_v1/` | 210 of those prompts in bf16 | `published_detector.md`, `step_by_precision.png` |
| `seeds_v1/` | several initial states per prompt | `tables.md`, `d63_scores.md` |
| `gpu_smoke_v1/` | the first GPU run: 14 prompts of the pilot | `compare_local_v1.md` |
| `local_v1/`, `slow_modes_v1/`, `swaps_v1/`, `midpoint_v1/` | on the workstation's CPU: the pilot, the eigenvalue predictions, the swap follow-up, two checks made afterwards | `tables.md` in each |

**What this note rests on.** The full run: every prompt of version 1 of the prompt set (1,827 prompts, 68,821
token positions), 512 recurrences each, in float32. Rates from it are given with intervals. The eigenvalue
sections rest on far fewer prompts (14 in the full run, 5 in the prediction run) and say so where they are used.
The prompts are ours, not the GSM8k questions of the published work.

## In brief

- **The published picture is reproduced at scale.** 98.7% of positions are labelled converged at 512 recurrences,
  and the median step is at float32 rounding noise from recurrence 96 on. Of 229 prompts started from two initial
  states, 223 end at the same state. `[replicated]`
- **The published rate of tokens that do not reach a fixed point is reproduced with the published detector, and
  it counts less than it sounds.** On our prompts that detector finds 0.08% of positions (published: 0.05 to
  0.14%). `[replicated]` Our classifier leaves 1.3% of positions unsettled, in 7.1% of prompts, and 6.2% of
  positions are still moving above rounding noise at recurrence 512. The published detector calls nearly all of
  them fixed points: it does not see a cycle smaller than about 0.3 of the state's length. `[measured]`
- **The published step size at recurrence 32 is what bf16 arithmetic gives.** In bf16 the step stops shrinking at
  0.013 of the state's length; in float32 it falls to 1e-6. I had predicted that bf16 would not account for the
  published 0.019. It does, and that prediction failed. `[measured]`
- **The end state is not always the only one.** Published: the end state does not depend on the initial state.
  Of 351 prompts started from four or more initial states, 302 end at one state from every start. In 4 the
  starts settle to one of two states from some position on, and both states are stable. In three of those four
  the predicted next token differs: after "a great white", one end state predicts " shark" and the other
  " whale". `[measured]` That is about 1% of prompts, and a floor: four starts miss an end state that few starts
  reach. `[inferred]`
- **Predictions written before the runs.** Five before the full run: four held, and one held in one half and
  failed in the other (the bf16 point above). Ten about eigenvalues before the prediction run: eight held and two
  missed. Seven before the run from several initial states: four held, two missed, and one held in its claim and
  missed in its number. Misses are described with the same weight as hits. `[measured]`
- **Eigenvalues of the one-recurrence map,** which the Huginn literature does not report. At a prompt's last
  position the leading one has modulus 0.69 to 0.91 (14 prompts, five recurrences each). On the four settled
  prompts where the whole-sequence spectrum was computed, the rate at which the step shrinks agrees with the
  leading eigenvalue to within 0.004. On the one that never settles, the leading eigenvalue is outside the unit
  circle at all five states sampled. `[measured]`
- **The classifier with the frozen thresholds under-counts in float32 and fails in bf16.** In float32 it labels
  3,365 positions converged that still move at recurrence 512. In bf16 it labels 3% of positions converged,
  because the rounding floor of the step sits above its 1% threshold. `[measured]`
- **The swap tests find recomputation, not storage,** which is the known answer for Huginn. `[replicated]`
- **Implication.** The trajectory measures, the Jacobian code and the swap tests can be used on Inkling as they
  are, in float32. The cautions that carry over are at the end of this note.

## What was run

| | |
|---|---|
| Model | `tomg-group-umd/huginn-0125` at revision `bb6621b6`, official weights. Its repository code was read and pinned by hash before use (`NOTES/architecture_huginn.md`) |
| Full run (`gpu_v1`) | All 1,827 prompts of `data/prompts_v1.jsonl`: 300 arithmetic, 342 two-hop questions, 300 pointer chasing, 300 prose, 285 code, and 150 each of two controls (repeated text, shuffled text). 9 to 209 tokens. 512 recurrences from a seeded random initial state, with a twin started 1e-4 away. 68,821 positions: the first position of each prompt is left out, because it does not depend on the prompt. One L40S, float32 |
| On part of the full run | Second initial state: 229 prompts (every eighth). Perturbation table: 140 prompts (20 per category). Swap tests: 114 pairs of prompts of equal token length. Jacobian at the last position at recurrences 4, 8, 16, 32 and 64: 14 prompts (2 per category), and of the whole-sequence map on the 4 of at most 16 tokens |
| Kept for a later detector | For every prompt, recurrence and position: the relative step, and the cosine to the states after 128 and after 512 recurrences |
| bf16 run (`gpu_bf16_v1`) | 210 of the same prompts (30 per category), weights and forward pass in bf16, statistics on a float32 copy of the states. Trajectories only. One A10G |
| Several initial states (`seeds_v1`) | `prose-0253` from 32 seeded initial states, then the first 350 prompts of the full run's order (50 per category) from 4 each; two of the four are the full run's two. 256 recurrences, float32. End states are compared position by position. Where two settled end states differ: the leading eigenvalues of the one-position map at each, starts on the line between them, and starts mixed from two initial states. One A10G |
| First GPU run (`gpu_smoke_v1`) | The first 14 prompts of the pilot, on an A10G, to compare the device with the workstation |
| Pilot (`local_v1`) | 19 prompts, 575 positions, on the workstation's CPU. Jacobian at the last position at recurrences 16 and 64 on 7 prompts |
| Eigenvalue predictions (`slow_modes_v1`) | 5 prompts, 10 positions, 256 recurrences: leading eigenvalues of the map at one position |
| Swap follow-up (`swaps_v1`) | 58 ordered pairs of prompts of equal token length, among 34 prompts. The swap is made after recurrence 32 and followed for 8 |
| Check made afterwards (`midpoint_v1`) | 2 prompts, started at and near the mean state of their orbit, 192 recurrences |
| Thresholds | `thresholds.yaml` as frozen in Phase 1, unchanged |
| Precision | Except in the bf16 run: weights and forward pass in float32; Jacobian products in float32; Arnoldi in float64. The noise level of the relative step is about 1e-6 |

The full run was made by three jobs on the same hardware and code. The first ran 60 prompts with each twin as a
run of its own. The second ran the twin in the same batch as the run it shadows and stopped at its time limit
with 1,712 prompts. The third ran the last 115. No prompt was left out for memory. The 19 prompts of the pilot
are in the full run, 15 of them with the twin in the batch: at all 575 positions and all eight windows the class
is the pilot's, the step agrees to 0.13% wherever it is above 1e-3, and the decoded top-1 token is the same in
all 8,625 decodes. `[measured]`

Against the approved plan for this phase:

| Planned | Done |
|---|---|
| One 512-recurrence trajectory per prompt | Done, all 1,827 prompts |
| Several initial states per prompt | Two on 229 prompts; four on 350 more, and 32 on one (`seeds_v1`) |
| Class fractions against arXiv 2604.11791 | Done, with the published detector next to ours |
| Perturbation ratio with a sensitivity table | Done on 140 prompts |
| Jacobian spectra at recurrences 4, 8, 16, 32, 64, per position and whole-sequence | At the last position on 14 prompts and whole-sequence on 4, at all five recurrences; 10 chosen positions at 64 and 256 in the prediction run. **Not done:** every position for a sample of prompts |
| Clear and swap tests on the loop state | Swap tests on 114 pairs, and on 58 in the follow-up. A cleared state is a new initial state: that is the run from several initial states |

## Predictions for the full run, scored

Written and committed before any GPU run (`NOTES/decisions.md`, D59).

| | Predicted | Found | |
|---|---|---|---|
| G1 | On 14 pilot prompts the GPU gives the pilot's class at every window and position, and the same step to 1% where it is above 1e-3 | Same class at all 436 positions and eight windows; steps within 0.1%; same top-1 token in all 6,540 decodes | held |
| G2 | At 512 recurrences our classifier leaves 0.5 to 4% of positions unsettled, in 3 to 31% of prompts | 1.28% of positions (95% interval 0.94 to 1.67%), 7.1% of prompts (6.0 to 8.4%) | held |
| G3 | The published detector calls at most 0.3% of positions something other than a fixed point, and calls a fixed point at least 80% of the positions ours leaves unsettled at 128 | 0.08%; 97.5% | held |
| G4 | The mean step at recurrence 32 is between 0.002 and 0.008 | 0.0049 (median 0.0029) | held |
| G5 | In bf16 the step has a floor: its median is above 1e-3 from recurrence 128 on, where float32 is below 1e-5 | 0.0129 against 1.3e-6 | held |
| G5 | The bf16 mean at 32 stays under 0.010, so bf16 does not account for the published 0.019 | 0.0153, against 0.0055 in float32 on the same 210 prompts. I had written that 0.013 to 0.029 would mean it does account for it | **missed** |

`[measured]` The interval for positions resamples whole prompts. Positions of one prompt are not independent: a
position on an orbit keeps every later one moving. An interval that treats positions as independent would be
several times narrower and wrong.

## What matched

| Published | Here | Verdict |
|---|---|---|
| Trajectories converge to a fixed point, orbit, or drift in one direction ("sliders"). Three prompts, qualitative (Geiping et al., arXiv 2502.05171) | 67,940 of 68,821 positions (98.7%) are labelled converged at 512 recurrences, 708 cyclic, 172 unclassified, 1 drifting. The median step reaches float32 noise by recurrence 96. 130 prompts (7.1%) have a position that is not labelled converged. Two examples from the pilot: in `twohop-0155` the state at position 10 turns by about 2.3 radians per recurrence and every later position keeps moving too, and `prose-0048` alternates between two states from position 26 on `[measured]` | Convergence and orbits `[replicated]` |
| Sliders (same paper, runs of 64 to 128 steps) | With 32 recurrences in view our rule labels 322 positions drifting; with 64, 97; with 128, 1; with 256, none; with 512, 1. The published detector labels 32 positions sliders at 128 recurrences and 1 at 512 `[measured]` | What drifts in a short window has almost always settled in a long one: slow convergence, not a third kind of end state `[measured]` |
| The end state does not depend on the initial state (same paper, up to five initial states, qualitative) | On 229 prompts a second initial state ends at a median distance of 2.2e-6 of the state's length, which is noise. 223 prompts end within 0.1% at every position. In five the two runs differ only at positions that are still moving. In one both runs settle, to different states `[measured]` | `[replicated]` as the rule. Exceptions in about 1% of prompts (the two sections on end states below) |
| The relative update falls "from 0.92 to 0.019" over 32 steps and is "below 0.03" beyond step 16 (Dau et al., arXiv 2609.19934) | float32, all prompts: median 0.878 at recurrence 2, 0.049 at 16, 0.0029 at 32; mean 0.052 at 16 and 0.0049 at 32. bf16, 210 prompts: mean 0.057 at 16, 0.0153 at 32, 0.0137 at 64 `[measured]` | The fall to recurrence 16 `[replicated]`. The level at 32 `[replicated]` in bf16 only (section below) |
| 0.05 to 0.14% of tokens and 0.83 to 2.81% of examples do not reach a fixed point in 128 recurrences (Blayney et al., arXiv 2604.11791) | The published detector on our runs: 52 of 68,821 positions (0.08%) in 14 of 1,827 prompts (0.77%) `[measured]` | `[replicated]` for tokens. Just under the published range for prompts; ours average 39 tokens and are probably shorter than GSM8k questions in the chat template `[inferred]`. What the number counts: section below |
| A perturbation shrinks: "per-iteration noise ratio" 0.892 at 32 steps, procedure not fully stated (Dau et al.) | 0.85 per recurrence over 32 recurrences when every position is perturbed (median of 140 prompts; 0.73 to 0.96 across prompts), whether the perturbation is 1% or 10% of the state and whether it is injected at recurrence 4, 16 or 32. Over a single recurrence, 0.65 to 0.66. Perturbing the last position only by 10%, 0.76 over 32 `[measured]` | Below 1 `[replicated]`. The same kind of quantity, not the same number |
| Swapping the injected input flips the final output in 30 of 30 cases; the old answer's rank decays within 2 recurrences. "Continuous recomputation from the injected encoding with a 2-recurrence memory, not a memory buffer" (Wang and Reid, arXiv 2609.01924) | In 114 pairs, a state continued with another prompt's input is nearer that prompt's trajectory than its own after 2 recurrences in 76 pairs, after 3 in 33, after 1 in 3 and after 4 in 2. The receiver's own final token is the top-1 output in 24 of 105 pairs after one recurrence and in 4 of 105 after eight; the donor's in 29 and then 67 `[measured]` | Recomputation, and the crossover at two to three recurrences `[replicated]`. The new output arrives more slowly here (next section) |

Two remarks on the table.

The full run makes each swap in one direction: a prompt's state is continued with an earlier prompt's input, and
the earlier prompt's state with its input. In the follow-up, both orders of a pair were run for 40 of the 58
pairs; for those the two halves of the swap table are one computation read from two sides. So the halves
mirror each other (41 and 16 pairs at 2 and 3 recurrences against 40 and 17; 36 of 57 against 33 of 57 at the
end) and are not two independent tests; the 18 pairs run one way make the small differences. `[measured]`

The perturbation of the last position by 1% reaches the noise level within 32 recurrences, which inflates its
ratio over that horizon (0.80); the 10% figure is the one given. `[measured]`

## What the published detector counts

The detector of Blayney et al. takes, for each token, the cosine between its state and its state after 128
recurrences over the 32 recurrences before. A token is a fixed point when at least 90% of those cosines are 0.95
or more. It was re-implemented here from the authors' public code and tested on series whose label can be worked
out by hand. Running the authors' own function next to it was blocked by this session's permission check, so that
comparison has not been made. Their paper states the closeness as 0.05; their notebook sets 0.01. Both are in the
tables; the paper's is used here.

| At 128 recurrences | Positions not settled | Prompts with one |
|---|---|---|
| Published (GSM8k questions, bf16) | 0.05 to 0.14% | 0.83 to 2.81% |
| Published detector, our prompts, float32 | 52 of 68,821 (0.08%) | 14 of 1,827 (0.77%) |
| The same with the notebook's closeness of 0.01 | 110 (0.16%) | 32 (1.75%) |
| Our classifier, frozen thresholds | 923 (1.34%) | 147 (8.05%) |

`[measured]` The two detectors are counting different things:

- Of the 923 positions our classifier does not call converged at 128 recurrences, the published detector calls
  900 fixed points. `[measured]`
- At recurrence 512, 873 positions still move by more than 1% of the state's length every recurrence. The
  published detector, applied to the 32 recurrences before 512, flags 11 positions. `[measured]`
- A cosine of 0.95 between two states of equal length is a distance of 0.32 of that length. `[inferred]` Among
  the 873 positions the median step is 2.1% of the state's length and the 90th percentile 6.8%; 4% of them move
  by more than 10%. `[measured]` Orbits of that size stay inside the detector's tolerance.

So the published rate is reproduced, and it is the rate of tokens whose state keeps moving by a large part of its
own length. It is not the rate of tokens that fail to reach a fixed point. By the step itself:

| Step at recurrence 512 above | Positions | Share | Our label at 512 |
|---|---|---|---|
| 1e-5 (about eight times the noise level) | 4,246 | 6.17% (95% interval 5.0 to 7.3%) | converged 3,365, cyclic 708, unclassified 172, drifting 1 |
| 1e-4 | 3,960 | 5.75% | converged 3,079, the same others |
| 1e-3 | 3,109 | 4.52% | converged 2,228, the same others |
| 1e-2 | 873 | 1.27% | cyclic 705, unclassified 167, drifting 1 |

`[measured]` 168 prompts (9.2%) have a position above 1e-5.

**Where positions fail to settle.** By our classifier at 512 recurrences, prompts with an unsettled position: 64
of 300 prose (21%), 45 of 285 code (16%), 11 of 300 pointer (3.7%), 7 of 342 two-hop (2.0%), 3 of 150 shuffled
text (2.0%), none of 300 arithmetic and none of 150 repeated text. By length: 5 of 664 prompts of at most 16
tokens (0.8%), 39 of 613 of 17 to 48 (6.4%), 69 of 470 of 49 to 96 (14.7%), 17 of 80 longer ones (21%).
`[measured]` Category and length are confounded in this prompt set (the arithmetic and two-hop prompts are the
short ones), so neither is shown to be the cause.

**Precision does not change the published detector's verdict.** On the 210 prompts run in both precisions it
flags the same three prompts at 128 recurrences (18 positions in bf16, 16 in float32) and the same two positions
in the same two prompts at 512. `[measured]`

## The step at recurrence 32, and bf16

![Step by recurrence in float32 and in bf16](gpu_bf16_v1/step_by_precision.png)

Published: the relative update falls to 0.019 at step 32 and levels off after step 16. In float32 it does not
level off: the median step shrinks by about 0.85 per recurrence until it reaches rounding noise near recurrence
96. In bf16, on the same 210 prompts from the same seeded initial states, it stops at 0.013:

| Recurrence | float32 mean | float32 median | bf16 mean | bf16 median |
|---|---|---|---|---|
| 16 | 0.0541 | 0.0512 | 0.0568 | 0.0536 |
| 32 | 0.0055 | 0.0034 | 0.0153 | 0.0140 |
| 64 | 0.0012 | 3.0e-5 | 0.0137 | 0.0130 |
| 128 | 6.7e-4 | 1.4e-6 | 0.0135 | 0.0129 |
| 512 | 5.6e-4 | 1.3e-6 | 0.0133 | 0.0129 |

`[measured]` The float32 mean stays near 6e-4 because of the positions on orbits; the median is the typical
position.

The published curve has the shape of the bf16 one, and its value at 32 (0.019) is near the bf16 mean here
(0.0153) and about four times the float32 mean. The paper does not state its arithmetic. bf16 is how this model
is usually run: the authors' evaluation commands and notebooks use it, and so does the analysis code of two other
groups (`NOTES/research_notes/`). So the published number was most likely computed in bf16. `[inferred]` The
remaining difference between 0.0153 and 0.019 is not explained; the prompts differ.

I predicted the opposite (G5): a floor, but below 0.010 at recurrence 32, so that bf16 would not account for the
published number. The floor is there and it is higher than I expected.

Two consequences. `[measured]`

- In bf16 the frozen classifier is of no use on this model: it labels 224 of 8,176 positions converged at 128
  recurrences and 250 at 512, because a step that never falls below 1.3% never meets its 1% threshold.
- Any measurement of a small step, a slow decay or a fixed point needs float32. The Inkling runs are in float32
  for this reason (`NOTES/decisions.md`, D21, D62).

## One prompt with two end states

The published account is that the end state does not depend on the initial state. In the full run 229 prompts
were started from a second initial state, and in one of them, `prose-0253`, both runs settle and settle
differently. A run made to look at this (`seeds_v1`; predictions in `NOTES/decisions.md`, D63) started that prompt
from 32 initial states.

The prompt is 47 tokens of *The Wealth of Nations*: "In an open country, too, of which the principal produce is
corn, a well-inclosed piece of grass will frequently rent higher than any corn field in its neighbourhood. It is
convenient for the maintenance of the cattle employed in". Position 26 is the token " rent".

- **Two end states, and only two.** All 32 starts settle at every position (largest last step 2.5e-6). Up to
  position 25 they end at one state. At position 26 they end at one of two states, 1.02 of the state's length
  apart: 23 starts at one (call it a) and 9 at the other (b). Every later position has two end states as well,
  0.88 of the state's length apart at position 27 and 0.13 at the last. `[measured]`
- **The output differs.** After " rent", end state a predicts " itself" and b predicts " for". The top-1 token
  differs at 6 of the 21 positions from 26 on. `[measured]`
- **Both attract.** The leading eigenvalue of the one-position map at position 26 is a complex pair of modulus
  0.849 at a and 0.835 at b; both Arnoldi runs converged. `[measured]`
- **One boundary between them.** Starts on the straight line from a to b end at a up to half of the way and at b
  from 0.55 of the way on. None ends anywhere else. `[measured]`
- **Which one is reached depends on the whole initial state.** Take a start that ends at a and one that ends at
  b. With the first's initial state before position 26 and the second's at position 26, the model ends at b.
  With the second's before and the first's at it, it ends at b again. Neither part decides alone. What the
  initial state holds after position 26 makes no difference, as it cannot in a causal model: that part is a
  check of the procedure, and it passes. `[measured]`, on one pair of starts.

In the full run the two runs of this prompt come within 0.13 of each other at position 26 by recurrence 8, part,
and are a constant 1.0157 apart from recurrence 96 to 512. `[measured]`

What this means for the two questions of the project. `[inferred]`

- *Memory.* For this prompt the loop holds one bit that the input does not determine and the initial state does,
  and holds it for as long as it was run. Everything else about the state is recomputed from the input, as the
  swap tests say. "Recomputed from the input" and "one end state" are different claims; the swap tests support
  the first and do not test the second.
- *Stability.* Each end state is stable: the map contracts around both. A measure taken at one end state (an
  eigenvalue, a perturbation ratio) says nothing about whether another exists. Only starting from somewhere else
  does.

## How common: 350 more prompts, four initial states each

The first 350 prompts of the full run's order, 50 per category, were each started from four initial states and
run for 256 recurrences. With `prose-0253` that is 351 prompts and 13,769 positions. In this section a start has
settled at a position when its last step is at most 1e-5 of the state's length, and keeps moving when it is above
1e-3.

| How the starts end | Prompts | Share (95% interval) |
|---|---|---|
| Every start settles at every position, all to one end state | 302 | 86.0% (82.0 to 89.3%) |
| At some position the starts settle to two different states | 4 | 1.1% (0.4 to 2.9%) |
| At some position some starts settle and others keep moving | 3 | 0.9% (0.3 to 2.5%) |
| At some position no start settles | 30 | 8.5% (6.1 to 11.9%) |
| None of these: at some position a start is between settled and moving | 12 | 3.4% |

`[measured]` No prompt is in two rows. In the 302, every start ends within 1.3e-5 of the first at every position
and gives the same top-1 token at every position.

**The four prompts with two end states.** In each, every start settles at every position (largest last step
4.7e-6), all starts end alike before the position named, and they end at one of two states from it on: 108
positions in all.

| Prompt | First position that differs | Starts at each | Distance there, and at the last position | Leading eigenvalue at each | Top-1 token differs at | On the line, the outcome changes between |
|---|---|---|---|---|---|---|
| `prose-0253`, 47 tokens | 26, " rent" | 23 and 9 | 1.02, 0.13 | 0.849, 0.835 | 6 positions | 0.50 and 0.55 |
| `prose-0119`, 61 tokens | 7, " white" | 2 and 2 | 0.75, 0.15 | 0.848, 0.809 | 6 positions | 0.40 and 0.45 |
| `arith-0170`, 12 tokens | 8, "7" | 2 and 2 | 0.71, 0.23 | 0.930, 0.892 | 2 positions | 0.30 and 0.40 |
| `code-0073`, 51 tokens | 20, an indent | 3 and 1 | 0.71, 0.013 | 0.888, 0.906 | none | 0.60 and 0.70 |

`[measured]` Distances are shares of the state's length. All eight Arnoldi runs converged.

- **Each is a pair of stable fixed points.** All eight leading eigenvalues are inside the unit circle, and every
  start on the line between two end states ends at one or the other. `[measured]`
- **The output can differ, and need not.** `prose-0119` is from *Moby-Dick*: "In the distance, a great white mass
  lazily rose". After " white", one end state predicts " shark" and the other " whale". `arith-0170` is
  "53123 + 2733 =": at the last position two starts predict " 5", the first token of the right answer, and two
  predict " 8". In `code-0073` the top-1 token is the same everywhere and the two end states are 1.3% apart by
  the last position. `[measured]`
- **Not one switch shared by the prompts.** The differences between the two end states point in unrelated
  directions in the four prompts: their cosines are between -0.02 and 0.03, where random directions give about
  0.014. Each is spread over many coordinates: the 100 largest of 5,280 hold 13 to 15% of its squared length.
  `[measured]`
- **What decides the outcome.** In the three prompts found by this run, a start mixed from two initial states
  ends where the start that supplied the positions before the split ends; what it holds at the split position
  does not matter. In `prose-0253` neither part decides (section above). `[measured]`, one pair of starts per
  prompt.
- The two end states are 0.713 of the state's length apart in both `arith-0170` and `code-0073`. With two
  prompts that may be chance; it is not explained. `[measured]`

**How common.** 3 of the 350 other prompts: 0.9% (95% interval 0.3 to 2.5%). `[measured]` It is a floor. In
`code-0073` one start of four reached the second end state, so a prompt whose second end state is reached less
often than that is mostly missed with four starts. `[inferred]` Two prose, one arithmetic and one code prompt are
too few to say anything about category or length.

**Some starts settle, others keep moving.** Three prompts, all shuffled text (3 of the 50 shuffled prompts, none
of the 301 others). In each, one start of four has settled at every position by recurrence 256 and others still
move, by up to 0.3 to 1.8% of the state per recurrence, at 16 to 38 positions. `[measured]` 256 recurrences do
not tell an orbit from a slow approach, and the full run, which followed one of the four starts to recurrence
512, shows a slow approach in two of the three:

| Prompt | The full run's start at 256 | The same start in the full run |
|---|---|---|
| `shuffle-0055` | moving, largest step 7.5e-3 | 5.2e-3 at recurrence 384 and 3.2e-3 at 512: shrinking by 0.3 to 0.4% a recurrence |
| `shuffle-0091` | between the two, 7.2e-4 | settled by recurrence 384 (1.1e-6) |
| `shuffle-0087` | settled | settled; the three starts that move were not followed further |

`[measured]` In `shuffle-0055` and `shuffle-0087` the settled start ends far from where the moving starts are at
recurrence 256: 0.4 to 0.7 of the state's length at the position where they are furthest apart. `[measured]` So
these two prompts have more than one place to go as well. Whether the moving starts end on an orbit, at a second
fixed point, or in the end at the same one has not been run. `[inferred]`

**Where no start settles.** In 30 prompts some position keeps all four starts moving (615 positions). The full
run, with one start and 512 recurrences, has a step above 1e-5 at recurrence 512 in all 30 and above 1e-3 in 27,
and our classifier leaves 27 unsettled. `[measured]` A position that does not settle is, in these 30, a property
of the prompt and not of the start. `[inferred]` The 12 prompts of the last row are slow: their largest step at
recurrence 256 is between 4.5e-5 and 6.4e-4, and in the full run 8 of them are below 1e-5 by recurrence 512.
`[measured]`

**The seven predictions for this run, scored.** Written and committed before it (`NOTES/decisions.md`, D63).

| | Predicted | Found | |
|---|---|---|---|
| S1 | The two starts of `prose-0253` again end alike before position 26 and 0.9 to 1.1 apart at it | Alike before 26; 1.016 apart at 26 | held |
| S2 | Over 32 starts, exactly two settled end states at position 26, the rarer reached by at least 4 | Two; 23 and 9 starts | held |
| S3 | Both end states attract: leading eigenvalue 0.85 to 0.91 at the first run's end state, below 0.95 at the other | 0.835 at the first run's end state, 0.849 at the other | Both attract: held. The range for the first: **missed** by 0.015 |
| S4 | On the line between the end states the outcome changes once, between shares 0.3 and 0.7, with no third outcome | Once, between 0.50 and 0.55; no third outcome | held |
| S5 (given 60%) | The outcome at position 26 follows the initial state before position 26, not the one at it | It follows neither: all four mixed starts end at the same state | **missed** |
| S6 | Of the other prompts, 1 to 10 have two settled end states | 3 of 350 | held |
| S7 (given 70%) | Fewer than 3 prompts have a position where some starts settle and others keep moving by more than 0.1% a recurrence | 3 | **missed** |

`[measured]` On S5: what I predicted for `prose-0253` is what the three prompts found later do, and it is not what
`prose-0253` does. On S7: the count is taken at recurrence 256 as the prediction was written, and it is 3. The
full run shows that in two of the three the moving start is settling slowly, so these three do not show that an
orbit depends on the start; the prediction was about the count and the count missed.

**What this adds.** `[inferred]`

- The published statement holds as the rule and fails for a small share of prompts. A rate measured from one
  start per prompt, such as the share of prompts with an unsettled position or the share answered correctly, is
  the rate for that start; for about 1 prompt in 100 another start gives another outcome.
- A second end state is found only by starting somewhere else. No measure taken along one run showed it.

## What did not match, or cannot be compared

**What the classifier calls converged.** The frozen rule is a relative step below 1% over the last three
recurrences. At recurrence 512, 3,365 positions that it labels converged still move by more than 1e-5, about
eight times the noise level, and 2,228 of them by more than 1e-3. 2,843 of the 3,365 are in prompts that also
have a position labelled unsettled; the other 522 are in 38 prompts that have none. `[measured]` The first kind
move with an orbit elsewhere in their prompt, by less than 1% of their length; the second are orbits smaller than
1% or positions still settling. `[inferred]` The thresholds stay frozen. Both numbers are reported everywhere:
the classifier's label, and the count of positions whose step is above the noise level.

**The ratio 0.892.** No choice of size, injection point or horizon that we tried gives a median of 0.892; single
prompts range up to 0.96. `[measured]`

**How fast the new output arrives after an injection swap.** Published: the new answer is near rank 1 within 4
recurrences, in all 30 cases. Here the donor's token is the top-1 output in 48 of 105 pairs after 4 recurrences and
67 of 105 after 8. `[measured]` The published pairs differ by one word and ours are unrelated prompts, and "near
rank 1" is weaker than top-1, so the two are not the same measurement. For scale: from a random initial state the
model has its final top-1 token at 83% of positions by recurrence 8, and after a swap the distance to the
trajectory being rebuilt falls from 0.99 to 0.32 of the state's length in 7 recurrences, about 0.85 per
recurrence. `[measured]` A swapped-in state is rebuilt at the usual pace from a worse starting point. `[inferred]`

**The published spectral radius of 0.24** (arXiv 2604.11791) is of the linear part of the update, which its
authors say does not strictly apply to Huginn because Huginn normalises its state. Our eigenvalues are of the
whole one-recurrence map. They are different objects and are not compared. `[inferred]`

**Prompts and template.** The published rates are for GSM8k questions in the chat template. Ours are plain text
from our own prompt set. The published detector's rate carries over; nothing here tests whether ours would on
their prompts. `[inferred]`

## Eigenvalues of the one-recurrence map

The Huginn literature reports no per-prompt spectra, so there is nothing published to replicate here. The check is
internal: two independent measurements of the same number, and predictions made in advance.

**At the last position.** In the full run, for 14 prompts at recurrences 4, 8, 16, 32 and 64, the leading
eigenvalue of the map at the last position has modulus 0.69 to 0.91; from recurrence 16 on, 0.735 to 0.894. Most
are complex pairs. All 90 Arnoldi runs converged. `[measured]`

**The step shrinks at the rate of the leading eigenvalue of the whole sequence.** On the four settled prompts
where the whole-sequence spectrum was computed (three in the full run, one more in the pilot), the largest step
shrinks per recurrence by 0.878, 0.890, 0.908 and 0.890 late in the run, and the leading eigenvalue at recurrence
64 has modulus 0.882, 0.888, 0.905 and 0.891. `[measured]`

**A prompt that never settles has an eigenvalue outside the unit circle.** `twohop-0154` is one of the four
prompts of the full run with a whole-sequence spectrum, and it is on an orbit: its largest step neither grows nor
shrinks between recurrences 384 and 512. The leading eigenvalue of its whole-sequence map has modulus 1.07, 1.26,
1.02, 1.03 and 1.07 at recurrences 4, 8, 16, 32 and 64, while its last position's own map stays at 0.72 to 0.76.
`[measured]` This was not predicted, and it is one prompt. Another settled prompt, `arith-0197`, also has a
leading modulus above 1 (1.15) at recurrence 4, when the state is still far from its fixed point, and below 1
from recurrence 8 on.

**The slowest mode can sit at an earlier position.** Huginn is causal, so the Jacobian of the whole-sequence map
is block lower triangular and its eigenvalues are those of the maps at the single positions (checked densely on a
small model built from the same code). On 11 of the 13 settled prompts of the full run the step at the last
position shrinks more slowly, by 0.03 to 0.23 per recurrence, than the eigenvalue of the last position's own map
allows; on the two arithmetic prompts the two agree. `[measured]` The slow mode then belongs to an earlier
position, and every later position inherits it. `[inferred]`, tested next.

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

**How many prompts settle slowly.** Of the 1,659 prompts of the full run that are settled at recurrence 512, 114
have a late rate within 0.05 of 1 (the frozen `jacobian_near_unit_circle`), measured on the trajectory. For a
settled prompt that rate estimates the leading modulus of the whole-sequence map. `[measured]`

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
  picture on 1,827 prompts, with six decades between a first step and the float32 noise level. `[replicated]`
- *The same results on three devices and two ways of running the twin.* The workstation's CPU, an A10G and an
  L40S give the same classes, steps and decoded tokens on the prompts they share. `[measured]`
- *A published detector applied to our runs gives the published number.* The kept series let a detector we did
  not design be run afterwards, and it lands inside the published range. `[replicated]`
- *The Jacobian code on a real model.* Its eigenvalues agree with rates and angles measured on trajectories that
  never touch a Jacobian, and it located the slow mode at the predicted position in all five prompts.
  `[measured]`
- *Comparing a Jacobian product with a real displacement.* The comparison written for Inkling (D49) was made on
  Huginn at two positions: for a displacement of 0.1% of the state the two agree to 0.3 to 0.7%. `[measured]`
- *The swap tests do not manufacture memory.* On Huginn they return "recomputed", the known answer. In Phase 1
  the same tests found memory in toy models built to have it. Both directions are now covered. `[measured]`

**Cautions that carry over to Inkling.**

- *Precision decides what can be seen.* In bf16 a step cannot be measured below about 1% of the state on this
  model, and a threshold frozen in float32 stops meaning anything. Inkling is run in float32, and any bf16 result
  would have to state its own noise floor first.
- *A detector's rate is a rate of what that detector can see.* Two detectors differed by a factor of 18 on the
  same runs, and both were right about what they count. Every rate in Phase 3 names its rule and is reported next to
  the plain count of positions above the noise level.
- *Positions are not independent draws.* Intervals for shares of positions resample prompts.
- *One spectrum is not the long-run behaviour.* Inkling's three passes never reach a fixed point, so every
  spectrum there is taken at a moving state. It describes the map at that state and nothing more. The Phase 3
  Jacobian run already moves the state along the leading directions and compares the response (D49); that direct
  check, not the eigenvalue alone, is what a stability claim will rest on. On Huginn it went both ways: where the
  eigenvalue said the state leaves, it left at the predicted rate and angle; where it said the state stays, it
  left anyway. On Huginn the linear description was good to 1% for displacements of 0.1% of the state and off by
  3 to 7% for displacements of 1%; the size up to which it holds on Inkling has to be measured, not assumed.
- *An Arnoldi run that has not converged is not a result.* The one such run here reported 0.873 where the
  Jacobian's own product along the flip direction gives 0.961. Such runs are recorded as unconverged and their
  eigenvalues are left out of any claim.
- *"Converged" is a label with a 1% tolerance.* A persistent cycle smaller than that is labelled converged. On any
  run past Inkling's shipped loop count, the count of positions above the noise level is reported beside the
  label.
- *An end state reached from one start is not shown to be the only one.* About 1% of Huginn prompts have a second
  stable end state, and it showed only when the model was started elsewhere. Where a run of Inkling past its
  shipped loop count settles, whether that state is the only one is a separate question that one start does not
  answer.
- *My predictions fail at a steady rate.* Two of ten about eigenvalues, one half of one of five about the full
  run, two of seven about the run from several initial states and the number in a third. They keep being written
  down before the run that tests them, so that this stays visible.

**Not tested by this phase.** Probes and subspace interventions: Huginn has no stored value for them to find, so
their validation is Phase 1 alone.

## Limits

- One run per prompt, except the prompts started from more than one initial state.
- The run from several initial states has four starts a prompt and 256 recurrences. It misses an end state that
  few starts reach, and it does not tell a slow approach from an orbit. The eigenvalues, the line and the mixed
  starts were taken on one pair of starts per prompt.
- The prompts are ours. The published rates were measured on GSM8k questions in the chat template; that
  replication was not run.
- The published detector is our re-implementation of the authors' code. It was not checked against their
  function on common input.
- Jacobians: at the last position on 14 prompts in the full run, at 10 chosen positions in the prediction run,
  the whole sequence on 5 prompts of at most 16 tokens. Not at every position; 4 to 8 eigenvalues each. In the
  pilot's tables the eighth eigenvalue of a run is not reliable (D41); nothing here uses it.
- The two checks made after the eigenvalue predictions were scored cover two prompts and one position in each.
  They explain one miss; they were not predicted.
- The bf16 run has trajectories only, on 210 prompts.
- Category and prompt length are confounded in the prompt set.
- The swap follow-up takes a prompt's final token at recurrence 64, the full run at 512.
- The model answers few of the task prompts: its top-1 first answer token is right on 51% of the arithmetic
  prompts, 18% of the pointer prompts and 19% of the two-hop prompts. Nothing here is a claim about how it
  computes an answer.

## Open

1. Spectra at every position for a sample of prompts, since the slow modes are not at the last one.
2. The published detector on GSM8k questions in the chat template, if the per-prompt rate (0.77% here, 0.83 to
   2.81% published) needs settling.
3. More starts per prompt on a sample, to turn the floor of about 1% of prompts with a second end state into an
   estimate.
4. The three shuffled-text prompts where one start settles and others keep moving: follow the moving starts
   further, to tell an orbit from a slow approach.
5. What decides the outcome in `prose-0253`, where neither the initial state before position 26 nor the one at it
   does alone.
