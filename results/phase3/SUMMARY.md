# Phase 3: Inkling 2 Mini as shipped

What the runs on the real model show for each prediction of section 2 of the brief, and what they do not show.
Written 2026-12-01 after the pilots, rewritten the same day after the runs on a GPU, and extended on 2026-12-03
with the spectra on eight prompts, the subspace tests on a GPU, and what three checks on the toy models say
about them, and on 2026-12-04 with the pass counter against the four conditions and the transplant repeated.
Every claim is tagged `[measured]`, `[replicated]` (reproduces a published result) or `[inferred]`; the
numbers in every table are `[measured]`. Audited against the run outputs on 2026-12-05 (`NOTES/decisions.md`,
D133): the corrections are listed there.

**What is at full size and what is not.** The capture, the harness checks, the step sizes, message necessity,
routing and the position tests rest on the full prompt set or a large part of it. The Jacobian spectra are
converged, on eight prompts of at most 14 tokens. The subspace tests are on 42 held-out prompts and on 86
directions of the spectra. The sections on the pass counter's replay and on the first transplant are pilots
(7 prompts; 6 receivers) and are marked so. Both have since been repeated at size: the replay on 35 held-out
prompts with 20 controls (Phase 4 note, "The hold test"), the counter's directions against the four
conditions on those prompts, and the transplant on 228 pairs with the whole answer as the measure (the two
sections added 2026-12-04). No verdict in the table of the five predictions rests on a pilot alone.

## What this note rests on

The model is the official checkpoint `thinkingmachines/Inkling-2-Mini` at revision `c9d0283`, loaded with stock
transformers, with weights and arithmetic in float32. Nothing here was run in bf16 or from a re-quantised build.
The pilots ran on a cloud CPU machine (32 vCPU, 256 GB), the later runs on one H200 GPU; both through Hugging
Face Jobs.

| Run | Plan step | What | Size |
|---|---|---|---|
| `gpu_v1` | 1, 2, 3, 5, 8, 10 | capture, message necessity, routing, positions, depth-wise reference | 2,467 prompts, 344,862 positions; necessity, routing and depth tests on 220 prompts (37,329 positions), position tests on 55 |
| `gpu_smoke_v1` | 1 | the CPU pilot's prompts on the GPU, to compare the two devices | 42 prompts, 1,265 positions |
| `jacobian_gpu_v1` | 6 | spectra of the pass maps, mode-wise check | 3 prompts of 7, 11 and 14 tokens; 50 Arnoldi vectors, 12 restarts |
| `jacobian_positions_gpu_v1` | 6 | the one-position spectrum at every position of one prompt | `arith-0197`, 7 positions, both operating points |
| `jacobian_whole_gpu_v1` | 6 | whole-sequence spectra with eigenvectors: the position and the direction of each leading eigenvalue | 8 prompts of 7 to 14 tokens (3 of them the first twelve tokens of longer prompts), 96 eigenvalues |
| `subspaces_gpu_v1` | 7 | four conditions, clear, latch, swap; the Jacobian directions where found and as subspaces | 86 direction sets on 8 prompts; 12 candidates on 42 held-out prompts; 20 controls each |
| `subspaces_matched_gpu_v1` | 7 | the same with every control's edit rescaled to the size of its candidate's | the same sets, candidates and control subspaces |
| `gpu_pass4_v1` | 4 | the capture at four passes: **extrapolation** | 220 prompts, 36,189 positions, capture only |
| `cpu_v1` | 1, 2, 3, 5, 8, 10 | the pilot of the capture | 42 prompts, 1,265 positions; necessity on 21 prompts, positions on 7 |
| `counter_cpu_v1` | 4 | pass-index probe and partial replay | probe: 29 prompts fitted, 13 held out; replay on 7 held-out prompts, 20 controls per candidate |
| `subspaces_cpu_v1` | 7 | four conditions, clear, latch, swap | 5 candidates, 3 held-out prompts, 20 controls per candidate |
| `content_cpu_v1` | 9 | capture for the content probes | 942 prompts, 17,211 positions |
| `content_probes_cpu_v1` | 9 | decoding of intermediate values | fitted on the workstation from the capture; no model |
| `transplant_cpu_v1` | 9 | transplant of a decoded value between prompts | 2 values, 6 receivers each, 20 controls |
| `jacobian_cpu_v1` | 6 | the pilot of the spectra | the same 3 prompts, about 100 products per Arnoldi run |
| `counter_readout_v1` | 7 | the pass counter's directions against the four conditions, with a mean and with a swap (added 2026-12-04) | 35 held-out prompts, 1,293 positions, 20 controls |
| `bridge_v1` | 9 | the transplant between two-hop prompts with the whole answer as the measure (added 2026-12-04) | 228 pairs on held-out cities (114 receivers), 20 controls |

Positions are counted with the first position of every prompt left out. A mean over positions is given with a
95% interval from resampling whole prompts, because the positions of one prompt are not independent. The
checkpoint was trained at three passes: anything said about one or two passes is **extrapolation** and is marked.

The numbers of the full capture are in `gpu_v1/tables.md` and `gpu_v1/d66_scores.md`; the comparison of the two
devices in `gpu_smoke_v1/compare_cpu_v1.md`; the spectra in `jacobian_gpu_v1/tables.md` and
`jacobian_whole_gpu_v1/d76_scores.md`; the subspace tests in `subspaces_gpu_v1/` and `subspaces_matched_gpu_v1/`
(`tables.md`, and `d77_scores.md` and `d79_scores.md`).

## In brief

- **The harness is exact, on both devices, and reproduces the published statistics.** The step-by-step driver
  gives the library's own logits on all 2,467 prompts (largest difference exactly 0). The GPU gives the CPU's
  result: the same top-1 token and the same experts everywhere, steps equal to 1e-6. `[measured]` Cross-pass
  readers weight block 3 at 0.73 to 0.90, and coordinate 2027 in block 3 is +33 and +30 after passes 1 and 2
  and -6 after pass 3, as Goodfire reported. `[replicated]`
- **Three passes are not an approach to a fixed point.** The state moves by 48% of its length from pass 1 to 2
  and by 100% from pass 2 to 3 (medians over 344,862 positions), and the second step is the larger one in every
  category of prompt. `[measured]`
- **The output depends on the cross-pass messages, most at pass 3.** Replacing them by their mean costs 0.23
  nats at pass 2 and 0.77 at pass 3: 21 times what the same replacement costs in the depth-wise input at pass
  3. Another prompt's messages cost 3.05 at pass 3. `[measured]`
- **Prediction 1 holds: the state carries a pass count.** One or two directions of the state, taken from the
  pass before, make pass 3 behave largely as pass 2. Matched random subspaces do nothing. `[measured]` 7
  prompts here; 35 held-out prompts in the Phase 4 note (the written state is read as a second pass at 88.7%
  of positions, against 0% for 20 controls).
- **Prediction 2 holds, with a small effect on the output.** 36% to 49% of the experts change from one pass
  to another, and forcing pass 1's experts on passes 2 and 3 costs 0.063 nats. `[measured]` These are the
  choices of the float32 run: in bfloat16 some core layer chooses other experts at 97% of positions (Phase 4
  note, added 2026-12-04).
- **A fourth pass does not repeat the last pass (extrapolation).** It writes the marker coordinate back, reads
  block 3 less and routes more like pass 1, and the loss rises by 0.23 nats. `[measured]`
- **Prediction 4 fails for punctuation and for repeated tokens.** Messages there matter no more than at random
  positions (80 and 22 cases). The first position matters 3 to 6 times as much as a random one; its state
  depends on the first token alone. `[measured]`
- **Prediction 5 is not supported.** No subspace that the loop keeps to itself was found. None of 86
  directions of the spectra, tested where they were found, and none of 12 candidate subspaces on 42 held-out
  prompts meets the conditions for a scratch register. The lead of the earlier version, a real eigenvalue near
  +1, was followed: its direction is not one. `[measured]` The pass counter's directions do not qualify either
  (added 2026-12-04): the input layers write them, and the output layers answer to a swap of their content
  three quarters as much as the next pass does. `[measured]`
- **Along the direction of a leading eigenvalue, the loop carries what it holds instead of rebuilding it.**
  Cleared at its own position, the content is still missing in the next state for 85 of 86 directions: 1.2
  times what was removed where the eigenvalue is near or above 1, 0.76 below, against 0.01 for matched random
  directions. Much of it is still missing a pass later. The same directions are written by the input layers
  and read by the output layers, and they change from prompt to prompt. `[measured]`
- **My matched controls were not matched in the size of the edit.** They matched the variance pooled over the
  passes, and mean ablation removed 1.4 to 3.5 times as much along a candidate as along its controls. A rerun
  with controls of matched size cut the candidates' lead in output effect from 23 to 35 times down to 2 to 3
  times. The lead that is left is real; the verdicts did not change. `[measured]`
- **Prediction 3 is partly supported (added 2026-12-04).** What pass 2 hands pass 3 decides a good part of a
  two-hop answer. With another prompt's whole message, the preference for that
  prompt's answer over the prompt's own moves 39% of the way to its value on that prompt (228 pairs), against
  17% with its depth-wise input. It is spread over the positions from the city on. The bridge-country subspace
  at the answer position carries 1.3% of the way, more than every one of 20 matched controls. Pass 1 hands
  pass 2 little (6%). `[measured]`
- **At the state pass 3 reads, the whole-sequence map enlarges some small changes, on every prompt examined.**
  Its leading eigenvalue is 1.02 to 2.44 on eight prompts. At the state pass 2 reads it is 0.95 or more on six
  of the eight. Neither state is a fixed point, so this describes one pass at that state, not repetition.
  `[measured]`
- **The eigenvalues above 1 have no fixed place.** Each belongs to one position. The 44 found (42 confirmed in
  place) sit at every position from 1 to 11 and never at the first. On the one prompt examined first they sat
  at the second token, which I took for a rule about where to look; it is not one: on a second prompt of the
  same form the leading one is at the sixth token. `[measured]`
- **The pass map is only piecewise smooth.** Of 94 directions, a change of 0.1% of the state flips an expert
  choice in 12, a change of 1% in 46, of 3% in 79, of 10% in 92. The Jacobian describes the map only up to
  the first flip. `[measured]`
- **Predictions written before the GPU runs:** 56 across eight runs. 45 held, 10 missed and one held in one
  half. `[measured]` The first 25 mostly said that the pilot's numbers would repeat at scale, and they did. The
  31 of the last three runs could go either way, and 10 of them missed.
- **The misses, by name.** Held in one half: the loss at four passes rose as predicted, and the output moved
  less than predicted (KL 0.264, where 0.3 or more was predicted). The ten misses: that the leading eigenvalue
  sits at one of the first three positions on most prompts (4 of 8), and that a real eigenvalue near +1 is
  common (1 of 5 new prompts). That mean ablation of one direction is a small edit (36 of 86 are over 3% of the
  state), and that the pass answers it as the Jacobian says for 30% to 70% of directions (29%). That the
  leading directions would not beat their controls in output effect, three times over (27, 17 and 25 of 41
  do). That the reader-weight directions and one pooled span would stop passing condition 3 with controls of
  matched size (they pass), and that rescaling would match every control's edit (11 of 12). For the two runs of
  2026-12-04, 7 of 11 held; the four misses: that the pass counter would pass the scratch-register test with a
  swap (three predictions: it fails conditions 1, 2 and 4), and that another prompt's whole message would move
  a two-hop answer more than half of the way (39%). `[measured]`

## Against the approved plan

| Step | Plan | Status |
|---|---|---|
| 1 | capture at 200k positions; hooks on and off give the same logits | done: 344,862 positions, logits identical on all 2,467 prompts; full states kept at a tenth of the positions |
| 2 | reproduce Goodfire's statistics | done on the full capture |
| 3 | message necessity per pass and per reader group | done on 220 prompts, 20 per category |
| 4 | pass counter: probe, partial replay, an extra pass | probe and replay on 7 prompts (pilot), repeated on 35 held-out prompts on 2026-12-03 (Phase 4 note); one four-pass run on 220 prompts (extrapolation). The research model: Phase 4 note |
| 5 | routing | switch rates on the full capture; interventions on 220 prompts |
| 6 | Jacobian spectra, singular values, mode-wise check | 8 prompts, all 28 whole-sequence and last-position Arnoldi runs converged; every position of one prompt; the position of each of 96 leading eigenvalues. **Not done:** prompts longer than 14 tokens |
| 7 | subspace tests | 12 candidates on 42 held-out prompts and 86 Jacobian directions where found, with controls matched in variance and again matched in size. The counter's subspaces (pilot: 3 prompts) were rerun on 35 held-out prompts on 2026-12-04 |
| 8 | positions | first position, punctuation and repeated tokens on 55 prompts |
| 9 | content: decode and transplant | decode on 942 prompts; transplant on 6 receivers per value (pilot), repeated on 228 pairs on 2026-12-04 |
| 10 | internal controls | depth-wise reference done on 220 prompts. The research model at one pass: its loss by pass count is in the Phase 4 note; no other comparison with it was made |

## Predictions for the GPU runs, scored

Each set was written and committed before its run (`NOTES/decisions.md`, D66, D68, D69, D72, D76, D77, D79; for
the two runs of 2026-12-04, D123, scored in D124 and in their sections below). The found values are
`[measured]`.

**The check run** (the pilot's 42 prompts on the GPU, against the CPU run).

| | Predicted | Found | |
|---|---|---|---|
| H1 | driver within 1e-3 of the library's forward on every prompt | exactly 0 on all 42 | held |
| H2 | top-1 token the CPU's in at least 99.5% of 3,921 entries | all 3,921 | held |
| H3 | the same experts in at least 99.9% of 47,052 entries, with a few different | all 47,052 the same | held; none differed |
| H4 | relative step: median relative difference under 1e-4, 99% within 1% | median 1e-7, largest 1.2e-6 | held |
| H5 | necessity KL beyond 1% of the CPU's at under 2% of the entries above 1e-3 nats | none of 8,468; largest 3.5e-4 | held |

One edited run does differ between the devices. In `code-0049`, with pass 1 reading the mean prelude output,
the KL from position 21 on differs by up to 18% (0.011 nats) at 10 positions. That is the pattern of one expert
choice decided differently by rounding and carried to the later positions: 1 of 63 depth-wise runs, none of 252
necessity runs. `[measured]` A number from one edited run at one position can move by this much between
devices; means over prompts do not. `[inferred]`

**The full capture.**

| | Predicted | Found | |
|---|---|---|---|
| C1 | driver within 1e-3 of the library's forward on every prompt | exactly 0 on all 2,467 | held |
| C2 | readers' mean weight on block 3 between 0.65 and 0.95 for every reader group and reading pass; coordinate 2027 of block 3 at +28 to +37 after passes 1 and 2, negative after pass 3; positive at 99% or more of positions, then at under 30% | 0.73 to 0.90; +33.0, +30.1, -5.8; 100%, 100%, 11.8% | held |
| C3 | the step from pass 2 to 3 larger than from pass 1 to 2, overall and in every category; medians 0.40 to 0.55 and 0.85 to 1.05 | larger in all 11 categories; 0.480 and 0.998 | held |
| C4 | mean message, all readers: 0.08 to 0.25 nats at pass 2, 0.4 to 0.9 at pass 3; another prompt's at pass 3: 1.8 to 3.2; at least 4 times the depth-wise replacement at pass 3; no single reader group half of the four together | 0.229 and 0.767; 3.05; 21 times; the largest single group 0.14 of the four | held |
| C5 | consecutive passes share 0.55 to 0.75 of their experts; forcing pass 1's experts costs 0.04 to 0.2 nats, less than the mean message at pass 3 | 0.638 and 0.598; 0.063 | held |
| C6 | at punctuation the mean message costs more than all 20 random sets in under 15% of cases; the same at repeated tokens (given 60%) | 5 of 80 cases (6%); 0 of 22 | held |

Two of the ranges were nearly missed: the mean message at pass 2 (0.229 against an upper limit of 0.25, with an
interval of 0.200 to 0.259) and another prompt's messages at pass 3 (3.05 against 3.2). No prediction was made
about prompt length or about the first position.

**The spectra.**

| | Predicted | Found | |
|---|---|---|---|
| J1 | at least 8 of 12 Arnoldi runs converge, at least 5 of the 6 one-position runs | all 12 | held |
| J2 | every converged one-position leading modulus between 0.35 and 0.95; 0.912 at `twohop-0215`, state of pass 1 (the state pass 2 reads) | 0.404 to 0.912; 0.912 | held |
| J3 | whole sequence at the state of pass 2 (the state pass 3 reads): leading modulus above 1 on at least two of three prompts | 1.634, 1.642, 1.329 | held |
| J4 | leading singular values of the one-position maps within 5% of the CPU pilot's | the same to four digits | held |
| J5 | a change of 0.1% follows the Jacobian in at least two thirds of the directions; at 10% an expert has changed in every direction | 17 of 18; 18 of 18 | held |

**The spectra at every position of one prompt.**

| | Predicted | Found | |
|---|---|---|---|
| K1 | at each operating point, each of the six leading eigenvalues of the whole-sequence map is among the six leading ones of some one-position map, to 0.01 | all twelve are | held |
| K2 | no one-position leading modulus more than 0.01 above the whole-sequence one | the largest are 1.001 and 1.634, the whole-sequence values | held |
| K3 | the modulus 1.634 belongs to a position before the last (which one was not predicted) | position 1, the second token | held |
| K4 (given 80%) | at that position a change of 0.1% along the leading direction follows the Jacobian | returned 1.635 times as large, against 1.634 | held |

**The four-pass run (extrapolation).**

| | Predicted | Found | |
|---|---|---|---|
| F1 | the readers of pass 4 put less weight on block 3 than those of pass 3, by 0.10 or more for at least two of the four groups | lower by 0.30, 0.11, 0.21 and 0.25: all four | held |
| F2 | driver within 1e-3 of the library's forward at 4 passes, on every prompt | exactly 0 on all 220 | held |
| F3 (given 60%) | coordinate 2027 of block 3 positive again after pass 4, above +10 | +25.1, positive at every position | held |
| F4 | loss at 4 passes higher than at 3 by 0.1 nats or more | 2.60 against 2.37 | held |
| F4 | KL from the 3-pass output to the 4-pass output 0.3 nats or more | 0.264 | **missed** |
| F5 | median relative step from pass 3 to 4 of 0.8 or more | 0.88 | held |

I expected the four-pass output to be further from the three-pass one than it is. For scale, the same KL from
two passes to three is 0.75. This KL is taken from the output with one pass fewer; taken from the four-pass
output it is 0.44 (the section on the fourth pass, below).

**Where the leading eigenvalues sit (`jacobian_whole_gpu_v1`).** Five of the eight prompts are new.

| | Predicted | Found | |
|---|---|---|---|
| W1 | the three earlier prompts' moduli agree with `jacobian_gpu_v1` to 0.01 | largest difference 4e-6 | held |
| W2 | on `arith-0197`, 1.001 and 1.634 at position 1, confirmed there | both | held |
| W3 | leading modulus above 1 at the state pass 3 reads on at least 4 of 5 new prompts | 5 of 5 | held |
| W4 | leading modulus 0.95 or more at the state pass 2 reads on at least 3 of 5 new prompts | 4 of 5 | held |
| W5 (given 55%) | the leading eigenvalue at the state pass 3 reads at position 1, 2 or 3 on at least 5 of 8 prompts | 4 of 8 | **missed** |
| W6 | no eigenvalue above 1 at position 0 | none | held |
| W7 (given 50%) | a real eigenvalue within 0.05 of +1 at the state pass 2 reads on at least 2 of 5 new prompts | 1 of 5 | **missed** |
| W8 | at least 90% of eigenvalues confirmed at a position | 91 of 96 | held |
| W9 | at 0.1% of the state's length, at least 85% of directions answer within 5% of the Jacobian | 82 of 94 | held |

**The subspace tests (`subspaces_gpu_v1`).** "Near or above 1" is a modulus of 0.95 or more.

| | Predicted | Found | |
|---|---|---|---|
| L1 | where found, persistence in the next state above all 20 controls for at least 70% of the sets near or above 1 | 41 of 41 | held |
| L2 | median persistence higher near or above 1 than for the rest | 1.20 against 0.76 | held |
| L3 | the edit is 0.3% to 3% of the state's length for at least 80% of sets | 50 of 86 | **missed** |
| L4 | the pass answers the edit within 20% of the Jacobian's answer for 30% to 70% of sets | 25 of 86 | **missed** |
| L5 (given 60%) | fewer than 30% of the sets near or above 1 exceed all controls in output effect | 27 of 41 exceed them | **missed** |
| L6 (given 45%) | at least half of the sets near or above 1 found at the state pass 2 reads are still missing more in the state of pass 3 than every control | 9 of 10 | held |
| L7 | no set near or above 1 meets all four conditions | 0 of 41 | held |
| G1 | neither pooled span meets all four conditions | neither | held |
| G2 (given 45%) | at least one pooled span passes condition 3 | both | held |
| G3 | reader-weight directions pass conditions 1 to 3 and fail 4 | so | held |
| G4 | gate directions pass condition 3 and fail 4 | so | held |
| G5 | no candidate qualifies | 0 of 12 | held |
| G6 | batched and one-at-a-time effects differ by less than 1e-4 nats | 8e-6 | held |

**The same with controls of matched size (`subspaces_matched_gpu_v1`).** Written after the first run showed
that the controls' edits were smaller than the candidates'.

| | Predicted | Found | |
|---|---|---|---|
| M1 | persistence above every control of matched size for at least 90% of the 86 sets | 85 of 86 | held |
| M2 (given 75%) | fewer than 30% of the sets near or above 1 exceed every control in output effect when the next pass reads the edit | 17 of 41 | **missed** |
| M3 (given 50%) | the same when the output layers read it | 25 of 41 | **missed** |
| M4 | median ratio of a direction's output effect to its median control's between 0.3 and 3 | 2.8 when the next pass reads the edit; 3.8 when the output layers do | held as scored, on the first reading; the prediction did not say which, and on the second it is a miss |
| M5 (given 65%) | the reader-weight directions no longer pass condition 3 | they pass | **missed** |
| M6 | the gate directions still pass condition 3 | they do | held |
| M7 (given 50%) | of the two pooled spans, only the one from the state pass 3 reads passes condition 3 | both pass | **missed** |
| M8 | no candidate qualifies | 0 of 12 | held |
| M9 | every candidate's edit within 5% of its median control's after rescaling | 11 of 12 | **missed** |

After the first run I expected the size of the edit to explain the candidates' lead. It explains most of it.

## Harness checks (steps 1 and 2)

The driver that runs the model one pass at a time gives the library's forward logits on every one of the 2,467
prompts; the largest difference is exactly 0. `[measured]` The same prompts on a CPU machine and on the GPU give
the same top-1 tokens and the same experts, and steps that agree to 1.2e-6 (table above). `[measured]`

Goodfire's two published statistics are reproduced on 344,862 positions. `[replicated]`

| Statistic | Published | Here |
|---|---|---|
| Later passes read block 3 over block 2 | "later loops tend to attend to Block 3 over Block 2" | mean weight on block 3: query 0.90 and 0.90, key 0.84 and 0.76, value 0.82 and 0.73, MoE 0.88 and 0.88 (read by pass 2 and by pass 3) |
| Coordinate 2027 in block 3 | positive after loops 1 and 2, negative after loop 3; +32.4 | +33.0 after pass 1, +30.1 after pass 2, -5.8 after pass 3 (positive at 100%, 100% and 11.8% of positions) |

By core layer the picture is less uniform than the means: read by pass 3, the value readers of core layers 2
and 3 put 0.48 and 0.31 on block 3, that is, more on block 2. `[measured]`

## The loop over three passes

| Part of the state | Pass 1 to 2: relative step, median (10th to 90th percentile) | Pass 2 to 3 |
|---|---|---|
| Both blocks | 0.48 (0.40 to 0.60) | 1.00 (0.87 to 1.14) |
| Block 2 | 0.57 (0.44 to 0.76) | 0.53 (0.39 to 0.74) |
| Block 3 | 0.37 (0.32 to 0.47) | 1.27 (1.11 to 1.50) |

The step does not shrink: block 3 changes more on the last pass than on the one before, in every one of the 11
categories (the median step from pass 2 to 3 is 0.82 for arithmetic prompts and 1.06 for long repeated text).
`[measured]` Three passes of this model are three different computations, not three iterations towards one
state. `[inferred]`

Output by pass count, over the 2,467 prompts of the full capture (on the 220 prompts of the later tests the
three losses are 2.94, 2.76 and 2.37). **Pass counts 1 and 2: EXTRAPOLATION (the checkpoint was trained at
3).** `[measured]`

| Pass count | Next-token loss (nats) | Top-1 same as at 3 passes |
|---|---|---|
| 1 (extrapolation) | 2.87 | 0.64 |
| 2 (extrapolation) | 2.66 | 0.72 |
| 3 | 2.23 | 1.00 |

## Message necessity (step 3) and the depth-wise reference (step 10)

A pass reads, in place of its own messages, the mean message of each reader, or the messages another prompt
produces at the same positions. KL is from the unedited output, mean over 37,329 positions of 220 prompts (20
per category), with 95% intervals. The mean message is taken over the first 110 prompts, which are among the
220. `[measured]`

| What replaces the message | Read by pass 2: KL | top-1 unchanged | Read by pass 3: KL | top-1 unchanged |
|---|---|---|---|---|
| Mean message, all four readers | 0.229 (0.200 to 0.259) | 0.78 | 0.767 (0.664 to 0.861) | 0.64 |
| Mean message, query only | 0.018 | 0.94 | 0.026 | 0.92 |
| Mean message, key only | 0.013 | 0.94 | 0.016 | 0.94 |
| Mean message, value only | 0.038 | 0.91 | 0.107 | 0.87 |
| Mean message, MoE only | 0.041 | 0.90 | 0.052 | 0.89 |
| Another prompt's messages | 0.520 (0.447 to 0.589) | 0.70 | 3.054 (2.508 to 3.533) | 0.31 |

No single reader group accounts for the effect: the four together cost seven times the largest single one at
pass 3. `[measured]`

The same mean replacement made to what a pass reads from the prelude (the depth-wise input) costs 0.145 at pass
1, 0.038 at pass 2 and 0.036 at pass 3. The message costs 6 times as much as the depth-wise input at pass 2 and
21 times as much at pass 3. `[measured]` The later passes depend more on what the previous pass sent than on a
fresh reading of the prompt. `[inferred]` In the pilot the two ratios were 2.2 and 8.2, on 21 short prompts and
with a mean taken over those.

By kind of prompt, the mean message read by pass 3 costs 0.90 to 1.29 nats on natural text (prose, code,
arithmetic, pointer and two-hop prompts; most on long prose), 0.44 and 0.29 on shuffled text, and 0.12 and 0.08
on repeated text. `[measured]` Where the next token can be copied from the prompt, the output hardly depends on
what the previous pass sent. `[inferred]`

## Pass counter (step 4, prediction 1)

Pilot scale in this section (7 prompts). The replay was repeated on 35 held-out prompts with 20 controls per
candidate on 2026-12-03: Phase 4 note, "The hold test" (the written state read as a second pass at 88.7% of
positions, controls 0%).

**Decoding.** A linear probe on the state names the pass on held-out prompts at 100% (403 positions; chance 33%,
shuffled-label control 34%). It does so from either block alone. Removing the two class-mean directions leaves a
probe at chance (33%); removing the probe's own directions, up to six, leaves it at 100%. `[measured]` No
random directions were removed for comparison.

**Partial replay.** Pass 3 reads the state of pass 2 with only a candidate subspace taken from pass 1. Means over
7 held-out prompts; ranges are over 20 matched random subspaces. `[measured]`

| Measure | Class means (2 dimensions) | Pass 2 minus pass 1 (1 dimension) | Random controls | Whole state |
|---|---|---|---|---|
| State written is read by the probe as pass 2's | 88% | 85% | 0% | 100% |
| Coordinate 2027 written in block 3 (unedited: about -4) | +24.8 | +24.7 | -4.1 to -4.0 | +30.0 |
| Readers' weight on block 3: share of the way to pass 2's | 0.68 | 0.68 | -0.01 to 0.01 | 1.00 |
| Experts shared with pass 2 | 0.76 | 0.76 | 0.66 to 0.67 | 1.00 |
| Output: KL from the three-pass model | 0.141 | 0.141 | 0.0001 to 0.0004 | 0.382 |
| Output: KL from the two-pass model (extrapolation: a two-pass run) | 0.231 | 0.232 | 0.436 to 0.440 | 0 |

The plan's prediction for a subspace that carries the count was: the edited pass writes a state that reads as
pass 2, routes like pass 2, and writes coordinate 2027 with pass 2's sign, while the output stays closer to the
three-pass model than to the two-pass model, and random subspaces do none of this. Every part holds. `[measured]`
A single direction is enough.

## A fourth pass (step 4). EXTRAPOLATION: the checkpoint was trained at 3 passes

One run at four passes on 220 prompts (20 per category, 36,189 positions), capture only. Everything about pass
4 in this section is out of distribution for this checkpoint. The driver gives the library's own logits at four
passes on all 220 prompts (largest difference exactly 0). `[measured]`

The plan's question: does a fourth pass repeat the last pass's behaviour, or revert? The table is over these
220 prompts, so two of its numbers differ slightly from the full capture's (key readers 0.77 here and 0.76
there; the coordinate positive at 12.6% of positions after pass 3 here and 11.8% there).

| | Pass 2 (a two-pass run is extrapolation) | Pass 3 | Pass 4 (extrapolation) |
|---|---|---|---|
| Readers' mean weight on block 3: query, key, value, MoE | 0.90, 0.84, 0.82, 0.88 | 0.89, 0.77, 0.74, 0.88 | 0.60, 0.66, 0.53, 0.63 |
| Coordinate 2027 of block 3 after the pass (after pass 1: +33.4) | +30.2 | -5.8 | +25.1 |
| Share of positions where it is positive | 100% | 12.6% | 100% |
| Relative step from the pass before, median | 0.48 | 1.00 | 0.88 |
| Experts shared with pass 1 | 0.64 | 0.52 | 0.56 |
| Next-token loss with this many passes (1 pass: 2.94) | 2.76 | 2.37 | 2.60 |
| Entropy of the output (1 pass: 2.78) | 2.67 | 2.28 | 2.74 |

`[measured]`

- **It reverts.** Pass 4 writes the marker coordinate back to +25, where pass 3 had cleared it. It does not act
  as a last pass. `[measured]`
- **It reads differently.** Every reader group puts less weight on block 3 than at pass 3, by 0.11 to 0.30. At
  core layers 6 and 7, where passes 2 and 3 put all their weight on block 3, the query readers of pass 4 put
  0.14 and 0.15. `[measured]` That is what was predicted if the marker in block 3 is part of what steers the
  readers; it does not show that the marker alone does it, since the state of pass 3 differs from that of pass
  2 in more than the marker. `[inferred]`
- **The output moves back towards fewer passes.** The loss at four passes is 0.23 nats above the loss at three
  and the output is as spread out as at one or two passes. Measured from the four-pass output, the two-pass
  output is nearer than the three-pass one (KL 0.28 against 0.44; from the three-pass output to the four-pass
  one it is 0.264, the figure scored above); the top token agrees slightly more often
  with the three-pass output (0.78 against 0.76). On repeated text and arithmetic prompts the loss does not
  rise. `[measured]`
- **It routes more like pass 1 than pass 3 did.** Pass 4 shares 0.56 of its experts with pass 1 and 0.52 with
  pass 3; pass 3 shares 0.52 with pass 1. `[measured]`

Taken with the partial replay (pilot size here; 35 held-out prompts in the Phase 4 note): the behaviour of the
last pass (clearing the marker, sharpening the output) belongs to a pass that reads a state marked as the
second pass's. A pass that reads the cleared state behaves like an earlier pass. Nothing but the state it
reads sets which step a pass carries out. `[inferred]`

A toy of the same loop shape does the same, and its twin does not (Phase 1 note, addition of 2026-12-03). Two
message-passing toys trained at exactly 4 passes on a task of distinct steps are right at 4 passes and at no
other count; the state of their fifth pass goes back to where the third was, and the sixth to where the fourth
was, without the right answer. The same toys trained with a sampled count hold their answer at 5 and 6 passes.
Toys whose task is solved by settling do not break at all. `[measured]` For Inkling that is one worked case of
how a count fixed in training can make the trained count a peak and one phase of a cycle. It says what to look
for at five and six passes; it does not say that Inkling does it. `[inferred]` Run on 2026-12-03: Inkling
does (Phase 4 note, "The first nine passes").

**Where the state of pass 4 lies** (`gpu_pass4_v1/extra_pass.md`; from stored states, no model; extrapolation).
The four-pass run kept the state of every pass at 1,879 positions of 180 prompts. A probe for the pass index,
fitted on passes 1 to 3 of 1,990 other prompts, is exact on passes 1 to 3 of these and puts the state of pass 4
at pass 1 for 72% of positions, at pass 2 for 9% and at pass 3 for 18%. Along the direction from the mean state
of pass 2 to that of pass 3, the state of pass 4 is 0.21 of the way. It is as near the state of pass 1 as that
of pass 2 (cosine 0.80 with each, median distance 0.63) and far from that of pass 3 (0.57 and 0.92).
`[measured]` So the fourth pass does not step back by one, as the toy's extra pass does: it puts the loop back
near its start. If later passes then repeat the trained sequence, the fifth would act as a second pass and the
sixth as a last pass. That is a guess with a cheap test, not a finding. `[inferred]` The test was run on
2026-12-03 and the guess held (Phase 4 note).

## Routing (step 5, prediction 2)

Over 344,862 positions. `[measured]`

| Passes | Share of experts in common | Same, other position of the prompt | Same, other prompt | First choice differs |
|---|---|---|---|---|
| 1 and 2 | 0.64 | 0.28 | 0.28 | 0.46 |
| 2 and 3 | 0.60 | 0.25 | 0.24 | 0.50 |
| 1 and 3 | 0.51 | 0.25 | 0.24 | 0.62 |

- **Expert selection differs by pass.** 36% to 49% of the experts change from one pass to another; two passes
  at the same token still share twice what two unrelated tokens share. The last core layer shares least (0.44
  between passes 1 and 2, 0.30 between 2 and 3). `[measured]`
- **The difference matters a little.** Forcing passes 2 and 3 to use pass 1's experts costs 0.063 nats (0.057
  to 0.069) and changes the top token at 12% of positions. Using a pass's own experts shifted by one position
  costs 0.128. `[measured]`
- **The message causes much of the change.** With every message replaced by its mean, a pass keeps 41% (pass 2)
  and 39% (pass 3) of the experts it chose unedited; with the message to the expert layers alone replaced, 75%
  and 72%. `[measured]`
- **The previous pass sets where the next one reads.** In the partial replay above, the counter direction alone
  moves the readers' weight on block 3 two thirds of the way to the other pass's. `[measured]` The 48 directions
  that set those weights carry prompt-specific content too, but replacing it by the mean costs only 0.002 nats
  in the pilot, and 0.0038 nats on the 42 held-out prompts, 1.3 times its median control of matched size
  ("As subspaces of every position", below). `[measured]`

## Jacobian of the pass maps (step 6)

Three prompts first (`arith-0197`, 7 tokens; `repeat-0007`, 11; `twohop-0215`, 14), then five more (below), at
the two operating points of the shipped run: the state read by pass 2 and the state read by pass 3. Routing is
held at the selection of the operating point. No operating point is a fixed point, so an eigenvalue above one
does not by itself mean growth under repetition. All Arnoldi runs converged (tolerance 1e-3). `[measured]`

| Prompt | Map | State read by pass 2: leading moduli | State read by pass 3: leading moduli |
|---|---|---|---|
| `arith-0197` | last position | 0.50, 0.48, 0.47 | 0.84, 0.84, 0.75 |
| `arith-0197` | whole sequence | 1.00, 0.79, 0.62 | 1.63, 1.07, 1.07 |
| `twohop-0215` | last position | 0.91, 0.91, 0.73 | 0.74, 0.55, 0.55 |
| `twohop-0215` | whole sequence | 1.38, 1.01, 0.91 | 1.64, 1.39, 1.38 |
| `repeat-0007` | last position | 0.40, 0.39, 0.38 | 0.68, 0.60, 0.60 |
| `repeat-0007` | whole sequence | 0.87, 0.71, 0.69 | 1.33, 1.17, 1.13 |

- **At the last position of these three prompts the map contracts.** The leading modulus is 0.40 to 0.91, and
  none of the six leading eigenvalues is within 0.05 of the unit circle. `[measured]` It is not a rule: on one of
  the five later prompts the leading eigenvalue, 2.44, is at the last position. `[measured]`
- **Over the whole sequence it does not.** At the state pass 3 reads, the leading modulus is above 1 on all
  three prompts (1.63, 1.64, 1.33), with four to six of the six leading eigenvalues above 1. At the state pass
  2 reads it is 1.00, 1.38 and 0.87. `[measured]`
- **A real eigenvalue near +1.** At the state pass 2 reads, the whole-sequence map has a real eigenvalue of
  1.001 on `arith-0197` and 1.012 on `twohop-0215`: to first order, a direction of the state that the pass
  hands on unchanged. `[measured]` That is what a latch would look like at one operating point. The direction
  has since been put through the subspace tests (below): what it holds is carried into the next two states,
  and it is not a scratch register. `[measured]`
- **Singular values are large.** The leading singular value of a single pass map is 7 to 21 at one position and
  14 to 25 over the whole sequence; of the product from the first state to the last, 7 to 22. `[measured]` With
  routing held, a small change in the worst direction grows 7 to 25 times in one pass even where every
  eigenvalue is below one: the map is far from normal. `[inferred]`
- **The pilot's unconverged values were right.** The leading moduli that the CPU pilot's 11 unconverged runs
  returned are the converged ones to three digits. They were left out of every claim then, and could not have
  been known to be right. `[measured]`
- **Mode-wise check: the linear description ends at the first routing flip.** Moving the state at one position
  along a leading direction by 0.1% of its length reproduces the Jacobian's prediction to 0.1 to 0.3% in 17 of
  18 directions. In the other one an expert choice flips even at 0.1%, and the response is 11 times the change
  instead of 2. At 1%, 9 of 18 directions have flipped an expert; at 3%, 14; at 10%, all 18. `[measured]`

**Where the eigenvalues near and above 1 sit.** For `arith-0197` ("72039 + 49665 =") the one-position spectrum
was taken at each of the 7 positions, at both operating points. All 14 Arnoldi runs converged. `[measured]`

| Position, token | State read by pass 2: leading modulus | State read by pass 3: leading modulus |
|---|---|---|
| 0, `720` | 0.23 | 0.66 |
| 1, `39` | 1.00 | 1.63 |
| 2, ` +` | 0.79 | 1.01 |
| 3, a space | 0.50 | 0.81 |
| 4, `496` | 0.45 | 0.81 |
| 5, `65` | 0.52 | 0.88 |
| 6, ` =` | 0.50 | 0.84 |

- **The whole is the positions together.** The model is causal, so the Jacobian of the whole-sequence map is
  block triangular and its eigenvalues should be those of the one-position maps. They are: each of the six
  leading whole-sequence eigenvalues, at both operating points, is found at one position to 0.01. `[measured]`
- **Both leads sit at the second token.** The real eigenvalue of 1.001 (state read by pass 2) and the eigenvalue
  of 1.634 (state read by pass 3) belong to position 1. Position 2 has a complex pair of modulus 1.006 and a
  real eigenvalue of 0.973 at the state pass 3 reads. The two directions at position 1 are related and not the
  same: their cosine is 0.61. `[measured]`
- **Along the 1.63 direction the pass enlarges a change of finite size.** A change of 0.1%, 1%, 3% and 10% of
  the state's length at position 1 comes back 1.635, 1.645, 1.664 and 1.714 times as large. No expert choice
  changes up to 3%, and one layer's does at 10%. Of the 18 directions followed in this run, 16 have flipped an
  expert by 3%. `[measured]` These four numbers are for one sign of the direction, which Arnoldi leaves
  arbitrary. The later run followed the same direction and found 1.63, 1.62, 1.67 and 1.61, with an expert
  flipped at 3%. `[measured]`
- **What the directions are made of.** Each is spread over many coordinates: the 10 largest hold 5% to 9% of
  its squared length. Coordinate 2027, the one Goodfire singled out, is the largest or among the three largest
  coordinates of all four leading directions at positions 1 and 2. `[measured]`
- The same complex pair, 0.533 ± 0.146i, is among the leading eigenvalues at positions 1 and 2 at the state
  pass 2 reads. It is not explained. `[measured]`

**On eight prompts.** One whole-sequence Arnoldi run per operating point, with eigenvectors
(`jacobian_whole_gpu_v1`). The eigenvector of an eigenvalue that belongs to position p is zero before p, and its
part at p is an eigenvector of the one-position map there. Of 96 eigenvalues, 91 were placed this way and
confirmed by one product with the one-position map; the other five hold too little of their eigenvector at
their position to pass the check and are left out below. The prompts: the three above, one more arithmetic and
one more two-hop prompt, and the first twelve tokens of a prose, a code and a pointer prompt (no prompt of those
categories is short enough whole). `[measured]`

| Prompt | Tokens | State read by pass 2: leading modulus, its position | State read by pass 3: leading modulus, its position | Eigenvalues above 1 among the six, pass 2 and pass 3 |
|---|---|---|---|---|
| `arith-0197`, "72039 + 49665 =" | 7 | 1.00 at 1 (`39`) | 1.63 at 1 (`39`) | 1, 6 |
| `arith-0068`, "49514 + 53766 =" | 7 | 0.69 at 2 (` +`) | 1.02 at 5 (`66`) | 0, 1 |
| `twohop-0215` | 14 | 1.38 at 6 (` where`) | 1.64 at 7 (` Bar`) | 2, 6 |
| `twohop-0032` | 11 | 1.01 at 8 (` is`) | 1.45 at 9 (` located`) | 2, 6 |
| `repeat-0007` | 11 | 0.87 at 1 | 1.33 at 1 | 0, 4 |
| prose, first 12 tokens | 12 | 1.09 at 7 (` there`) | 1.96 at 1 (`,`) | 2, 4 |
| code, first 12 tokens | 12 | 1.21 at 9 (`,`) | 1.62 at 2 (`signature`) | 1, 2 |
| pointer, first 12 tokens | 12 | 1.44 at 1 (`->`) | 2.44 at 11 (`,`, the last position) | 2, 5 |

- **Every prompt has an eigenvalue above 1 at the state pass 3 reads** (1.02 to 2.44). Six of eight have a
  leading modulus of 0.95 or more at the state pass 2 reads. `[measured]`
- **Their positions follow no rule I can see.** The 44 eigenvalues above 1 (42 of them confirmed at their
  position) sit at every position from 1 to 11, at number tokens, function words, punctuation and pieces of a
  name. None is at position 0. The two arithmetic prompts have the same form and different spectra.
  `[measured]` So the second token of `arith-0197`, where the first spectrum put both of its eigenvalues, was
  not a rule for where to look. `[inferred]`
- **A real eigenvalue within 0.05 of +1 at the state pass 2 reads** is on three of the eight prompts
  (`arith-0197`, `twohop-0215`, the prose prompt). `[measured]`
- **The linear region is small everywhere.** At a change of 0.1% of the state's length, 82 of 94 directions
  answer within 5% of the Jacobian's prediction; at 1%, 48; at 3%, 2. `[measured]`

The three earlier prompts came out again to 4e-6 in every modulus. `[measured]`

For Q1 this means two things. A spectrum with routing held describes Inkling's pass map only inside a region
whose size varies from under 0.1% to a few percent of the state. And inside that region the last pass, taken
over the whole sequence, enlarges some changes: the shipped loop is three passes of a map that is not
contracting at the states it visits. `[inferred]`

## Subspace tests (step 7, prediction 5)

The four conditions for a scratch subspace are: (1) little of the prelude output's variance lies in it; (2) the
states of the passes do vary in it; (3) replacing its content in what the next pass reads changes the output more
than any matched random subspace; (4) replacing it in what the output layers read changes the output less than
0.05 times as much (frozen) and less than any control. Replacement is by the mean of that pass. Every subspace
is set next to 20 random subspaces of the same dimension and variance (frozen). `[measured]`

Two things were tested on one H200.

- **Directions of the spectra, where they were found.** Each of the eigenvalues kept by the two spectra runs
  gives one direction at one position of one prompt, or two for a complex pair. It is carried into what the
  next pass reads (the state with each block sum normalised) and edited at that position only, with the output
  scored from that position on. 86 such sets on 8 prompts: 41 with an eigenvalue of modulus 0.95 or more
  ("near or above 1"), 45 below. Two more at position 0 were not tested.
- **Subspaces of every position, on 42 held-out prompts** of at most 128 tokens, six per category: the span of
  the directions near or above 1 (pooled over the prompts, per operating point; and for three single prompts),
  the eight leading gate directions, the 48 reader-weight directions, coordinate 2027, and two references.

### The controls were not matched in the size of the edit

The controls matched the candidate's variance pooled over the three passes. Mean ablation replaces content by
the mean of one pass, so what it removes is variance within a pass. For a random direction much of the pooled
variance is the difference between the passes' means, which mean ablation does not touch. Within a pass the
candidates hold 2 to 16 times the variance of their median control. On the held-out prompts their edits were
1.4 to 3.4 times as large as their controls' (reader weights 1.5, gates 2.2, pooled spans 2.0 and 2.4,
coordinate 2027 2.9). Where found, a direction's edit was larger than every control's for 53 of 86 sets, by a
median factor of 3.5: the direction is taken from the very state it is tested on. `[measured]`

An output effect grows with the size of an edit. So every comparison of an output effect with those controls
was distorted: condition 3 was easier to pass than it should be, and the second half of condition 4 harder.
The pilot's table had the same controls. I
ran both tests again with the same control subspaces and every control's edit rescaled to the size of its
candidate's, prompt by prompt. For the controls that is no longer mean ablation: it is the comparison per unit
of change. Output effects below are against those controls. Persistence and donor-likeness are ratios: a
candidate's own values are the same in both runs, and the comparison with its controls barely moves.
`[measured]`

### Where a direction was found

| | Near or above 1 (41 sets) | Below (45 sets) |
|---|---|---|
| Still missing in the next state, as a share of what was removed: median | 1.20 | 0.76 |
| The same for its controls: median | 0.013 | 0.008 |
| Sets that exceed all 20 controls (the same with controls of matched size) | 41 | 44 |
| Still missing two passes on (sets found at the state pass 2 reads): median, controls' median | 0.61, 0.005 (10 sets) | 0.28, 0.004 (32 sets) |
| Sets that exceed all 20 controls two passes on (with controls of matched size) | 9 of 10 (8 of 10) | 25 of 32 (30 of 32) |
| Another prompt's content put there: how far the next state goes towards the donor's, median; controls' | 0.51, 0.002 | 0.25, -0.001 |
| Output effect when the next pass reads the edit, over the median control of matched size: median | 2.8 | 2.1 |
| Sets that exceed all 20 such controls; that exceed the median one | 17; 40 | 12; 37 |
| Output effect when the output layers read the edit, over the median control of matched size: median | 3.8 | 1.9 |
| Sets that exceed all 20 such controls; that exceed the median one | 25; 38 | 21; 35 |
| Sets that meet the four conditions | 0 | 0 |

`[measured]`

- **What the loop holds along such a direction is carried, not rebuilt.** Removed at one position, more of it
  is still missing in the next state than along any of the 20 random directions, for 85 of 86 sets. Along a
  random direction about 1% of what was removed is still missing. The share that stays follows the
  eigenvalue: it is 0.97 times the modulus at the median (rank correlation 0.83). `[measured]` To
  first order that is what an eigenvalue means, so it confirms the spectra more than it adds to them. What it
  adds: it holds for an edit the size of mean ablation, which is outside the linear region for most sets
  (below), and it goes on for a second pass, which one map's eigenvalue does not say. `[inferred]`
- **Mean ablation of one direction is not a small edit.** Its median is 2.2% of the state's length. The pass
  answers it as the Jacobian says, within 20%, for 25 of 86 sets: 11 of the 18 edits under 1%, and 14 of the 68
  larger ones. `[measured]`
- **The directions are not hidden from the input or the output.** In every one of the 86, the prelude output
  varies at least a quarter as much as the states do (median 0.81 times; a scratch register would be near 0).
  And the output layers read them: with controls of matched size, 38 of the 41 near or above 1 change the
  output more than their median control when the edit is made in the last state, and 25 more than all 20
  (2 would be chance). `[measured]`
- **Per unit of change they matter more than random directions, by a factor of 2 to 4,** to the next pass and
  to the output layers alike. `[measured]`
- **What the same test returns on toys whose answer is known** (Phase 1 note, addition of 2026-12-03; 1,617
  direction sets on eight toys). The share still missing follows the eigenvalue (rank correlation 0.97) even
  for edits far outside the linear region, and stays low where the eigenvalue is small. Where the output layers
  cannot read a direction by construction, the test returns zero next to controls of up to 4.7 nats: the
  finding here that the output layers do read these directions is not the test always saying so. And in toys
  that must carry a count, the count lies along the leading directions (0.44 to 0.54 inside its subspace, where
  chance is under 0.07) although their eigenvalues are 0.46 and 0.66, not near 1. `[measured]` So the leading
  directions are the right place to look for what a loop carries, and an eigenvalue near +1 was the wrong
  thing to wait for: a value held against small errors is held by a contracting map. `[inferred]`
- **The lead of the earlier version** was the real eigenvalue of 1.001 at the state pass 2 reads, at the second
  token of `arith-0197`. Its content is held: 0.93 of what was removed is missing in the next state and 0.79
  in the state after (controls: under 0.02). But the output layers read it (0.0044 nats against 0.0015 to
  0.0033 for controls of matched size) and the prelude output varies along it. It is not a scratch register.
  `[measured]`

### As subspaces of every position, on held-out prompts

Effects are in nats, mean over the positions after the first and over the 42 prompts. Controls: range over the
20, with edits of matched size. Conditions 3 and 4 are against those controls.

| Candidate | Dimensions | Edit over its median control's before matching | Effect when the next pass reads it replaced | Controls | Times its median control: matched variance, then matched size | Effect when the output layers read it replaced | Controls | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Span of directions near or above 1, state read by pass 2, all prompts | 11 | 2.4 | 0.0038 | 0.0025 to 0.0030 | 2.9, 1.4 | 0.0033 | 0.0017 to 0.0035 | no | yes | yes | no |
| The same, state read by pass 3 | 35 | 2.0 | 0.0114 | 0.0031 to 0.0036 | 9.6, 3.4 | 0.0259 | 0.0077 to 0.0165 | no | yes | yes | no |
| Spans of single prompts (five) | 1 to 7 | 1.4 to 2.5 | 0.0011 to 0.0023 | | 1.7 to 3.7, 1.1 to 2.0 | 0.0007 to 0.0071 | | no | one of five | yes | no |
| Gate directions | 8 | 2.2 | 0.0090 | 0.0018 to 0.0022 | 7.5, 4.5 | 0.0045 | 0.0009 to 0.0011 | no | yes | yes | no |
| Reader-weight directions | 48 | 1.5 | 0.0038 | 0.0027 to 0.0032 | 1.8, 1.3 | 0.0024 | 0.0026 to 0.0034 | yes | yes | yes | no |
| Coordinate 2027 (both blocks) | 2 | 2.9 | 0.0006 | 0.0016 to 0.0019 | 0.8, 0.4 | 0.0002 | 0.0015 to 0.0022 | no | no | no | no |
| Reference: leading directions of the prelude output | 2 | 3.4 | 0.0034 | 0.0016 to 0.0020 | 4.0, 1.9 | 0.0018 | 0.0008 to 0.0010 | no | no | yes | no |

`[measured]` The second reference, the two leading principal directions of the states, has no comparison:
nothing else holds that much variance, so its controls are the directions themselves.

- **No candidate qualifies,** with either kind of control. `[measured]`
- **The spans of the directions near or above 1 matter on prompts they were not found on:** 1.4 and 3.4 times
  their median control of matched size when the next pass reads them replaced, and 1.7 and 2.9 times when the
  output layers do. They carry more of the prelude output's variance than any control. They are directions
  that matter to the model in general. `[measured]`
- **But the carrying does not travel.** On the held-out prompts, 0.16 and 0.32 of what is removed from the two
  pooled spans is still missing in the next state (controls of matched variance: 0.08 and 0.11; of matched
  size: 0.06 and 0.09), where the same directions hold
  1.2 at the state they were found at. Another prompt's content put there leaves the next state at most 7% of
  the way to the donor's. What a pass hands on unchanged is tied to the state it is at. `[measured]`
- **The gate directions are read by the next pass more than anything else of their size** (4.5 times their
  median control), and by the output layers as much (4.6 times). `[measured]`
- **The reader-weight directions pass conditions 1 to 3, as in the pilot, by a smaller margin** (1.3 times
  where controls of matched variance gave 1.8). With controls of matched size the output layers read them less
  than all 20 controls (0.0024 against 0.0026 to 0.0034), but 0.62 times as much as the next pass does, where
  condition 4 asks for under 0.05. Condition 1 holds for them by construction: the prelude output is laid out
  with the same block sum in both halves, and these directions are the difference of the halves. `[measured]`
- **Coordinate 2027 matters less than a random direction of the same size,** 0.4 times its median control for
  the next pass and 0.13 times for the output layers. Replacing it by the mean of its own pass leaves the
  pass's marker where it was. `[measured]`

### What the pilot had

The CPU pilot tested five candidates on three held-out prompts with controls matched in variance only. Two of
its statements are superseded above (the reader-weight directions; coordinate 2027). Its other three
candidates were the pass counter's subspaces, which were rerun on 35 held-out prompts on 2026-12-04 (next
section). The pilot's output-effect comparisons for them carry
the bias described above. What the pilot found for them in ratios stands as it was: what is removed from the
two counter directions in the state of pass 2 is still 83% missing in the state of pass 3 (controls 8% to 13%),
and with another prompt's content in the counter subspace the next state is 10% to 16% of the way to the
donor's. Mean ablation leaves a pass count where it was, so the partial replay is the test for those.
`[measured]`

### The pass counter against the four conditions (added 2026-12-04)

The counter's directions (the two in which the mean states of the three passes differ) had gone through the
test in the pilot only. Here they are on the 35 held-out prompts of the hold test, at the shipped three passes, with the
candidates and the 20 controls of that test (`counter_readout_v1`, D123, D124). Two replacements: the mean of the
same pass, as the frozen test says, which leaves the count where it was; and a swap, the content of another
pass's state of the same prompt, which changes it. Effects are KL from the unedited output in nats, over 1,293
positions. `[measured]`

| | Counter directions (2) | 20 controls, matched variance | 20 controls, edit of the same size |
|---|---|---|---|
| Swap: pass 3 reads the state of pass 2 with the content of pass 1's | 0.111 | 0.0002 to 0.0003 | 0.008 to 0.011 |
| Swap: the output layers read the state of pass 3 with the content of pass 2's | 0.085 | 0.0007 to 0.0010 | 0.197 to 0.334 |
| Swap: the same with the content of pass 1's | 0.098 | 0.0007 to 0.0011 | 0.223 to 0.379 |
| Mean of the same pass, read by pass 3 | 0.0011 | 0.0005 to 0.0007 | 0.0006 to 0.0007 |
| Mean of the same pass, read by the output layers | 0.0013 | 0.0013 to 0.0018 | 0.0032 to 0.0045 |

- **The counter's directions do not qualify,** with either replacement and either kind of control: conditions
  1, 2 and 4 fail and condition 3 holds. `[measured]`
- **Condition 1 fails: the input layers write these directions.** The prelude output's variance inside them is
  8.5, against 1.0 to 1.4 inside the controls. What is the loop's own is the difference between the passes
  along them, not the directions. Condition 2, as frozen, asks for more variance after pass 1 or 2 than in the
  prelude output: it is 2.9 and 3.9, and 28.7 after pass 3. `[measured]`
- **The next pass reads the count far more than anything else moved as far:** 0.111 nats, 12.7 times the
  median control with an edit of the same size. The swap moves the counter's directions 17.6 times as far as it
  moves a control's. `[measured]`
- **The output layers answer to the swap too, three quarters as much** (0.085 nats), where condition 4 asks for
  under 0.05 of the next pass's effect. They are less sensitive to these directions than to random ones moved
  as far (0.37 times the median control); the swap is large, so the effect is large all the same. Nearly all of
  it lies along the one direction from the mean state of pass 2 to that of pass 3 (0.084 nats). `[measured]`
- Coordinate 2027, swapped: 0.007 nats on the output layers, 0.08 times its median control of the same size,
  and nothing on the next pass (0.0003). `[measured]`

So the pass count is memory the loop makes and reads, held in directions that are not private to it.
`[inferred]`

Of five predictions for this run (D123), two held. The three misses: that the output layers would answer to
the swap less than 0.05 times as much as the next pass does (0.76 times); that the counter would then meet
all four conditions (it fails 1, 2 and 4); and that condition 1 would hold (the prelude output varies 8.5
inside these directions, against 1.0 to 1.4 inside the controls). Before the run I had told Brian I expected
the counter to pass three of the conditions; it passes one.

## Positions (step 8, prediction 4)

The messages at one class of positions are replaced by the mean message, and the output is scored at later
positions. Each class is set next to 20 random sets of as many other positions. 55 prompts, 5 per category; a
case is one prompt and one reading pass. `[measured]`

| Positions | Read by pass | Cases | KL at later positions | Random sets | Cases where it exceeds all 20 |
|---|---|---|---|---|---|
| First | 2 | 55 | 0.0139 | 0.0043 | 38 (69%) |
| First | 3 | 55 | 0.0238 | 0.0039 | 31 (56%) |
| Punctuation | 2 | 40 | 0.0188 | 0.0235 | 2 (5%) |
| Punctuation | 3 | 40 | 0.0252 | 0.0264 | 3 (8%) |
| Repeated token | 2 | 11 | 0.0013 | 0.0016 | 0 |
| Repeated token | 3 | 11 | 0.0006 | 0.0013 | 0 |

Punctuation and repeated tokens matter no more than random positions: by chance a class would exceed all 20
random sets in 4.8% of cases, and these do in 6% and in none. `[measured]`

The first position matters 3 to 6 times as much as a random one, and more than the median random position in
every case. `[measured]` Two things limit what that says. The tokenizer adds no start token, so the state at the
first position depends on the first token of the prompt and on nothing after it: whatever later tokens take
from it is not about the rest of the prompt. And the mean message that replaces it is a mean over the other
positions, so the replacement may simply be further from what the first position normally sends. `[inferred]`
The effect is small either way: 0.01 to 0.02 nats.

## Content (step 9, prediction 3)

The decoding and the first transplant below are from the pilot. The transplant was repeated on 228 pairs on
2026-12-04, with the whole answer as the measure; that section follows and replaces the pilot's verdict.

**Decoding.** Probes read the state at the last position of each prompt and are tested on held-out prompts
(held-out cities for two-hop questions). "Decodable" is the frozen criterion: accuracy at least 0.5 above the
shuffled-label control. `[measured]`

| Value | Classes | Prelude output | Pass 1 | Pass 2 | Pass 3 | Decodable |
|---|---|---|---|---|---|---|
| Two-hop: bridge country | 57 | 0.69 | 0.73 | 0.93 | 0.98 | yes, everywhere |
| Arithmetic: carry out of digit 5 | 2 | 0.79 | 0.83 | 0.89 | 0.91 | no (control 0.48 to 0.53) |
| Arithmetic: carry out of digit 1 | 2 | 0.74 | 0.76 | 0.71 | 0.80 | no |
| Pointer: node after one hop | 8 | 0.22 | 0.27 | 0.16 | 0.13 | no |
| Pointer: final node | 8 | 0.16 | 0.17 | 0.16 | 0.19 | no |

The bridge country becomes more decodable with every pass, as the prediction says it should. It is already 69%
decodable before the loop. Nothing about the intermediate nodes of the pointer task is decodable, and the model
does not solve that task: its top token is the right node on 1 of the 300 pointer prompts of the full capture.
`[measured]`

**Transplant.** At the last position of the state a pass reads, the probe's subspace is given another prompt's
content. Output is read at the last position; 6 receivers per value. `[measured]`

| Value | Edited state | Donor's answer: change in log-probability | Controls | Whole state at that position | Top token becomes the donor's |
|---|---|---|---|---|---|
| Bridge country (56 dimensions) | pass 1 | +0.03 | -0.03 to +0.06 | 0.00 | never |
| Bridge country | pass 2 | +0.13 | -0.07 to +0.11 | +0.28 | never |
| Carry out of digit 1 (1 dimension) | pass 1 | 0.00 | -0.01 to +0.01 | -0.01 | not informative |
| Carry out of digit 1 | pass 2 | -0.03 | 0.00 to 0.00 | -0.02 | not informative |

Giving pass 3 the donor's bridge country raises the donor's answer by 0.13 nats, just above the largest of 20
controls, and never changes the top token. Transplanting everything at that position does little more (+0.28).
So the state at the answer position, between passes, does not decide the answer. `[measured]` Where a pass gets
the answer from was not tested in the pilot: other positions and the depth-wise input are both candidates.
`[inferred]` The repeat below tests both.

**The answer measure is weaker than it looks.** The tests above score the first token of a prompt's answer.
Under Inkling's tokenizer that token is a single space for all 300 arithmetic prompts and for 126 of the 342
two-hop prompts, because a number or a rare name is split after its leading space. `[measured]` So the carry
rows could not have shown a transfer whatever the pairing, and the first-answer-token accuracies in the
generated tables are not task accuracies for those prompts. On the questions about a capital the full model's
top token is most often a colon (97 of 171 prompts); the readouts after one or two passes (extrapolation) more
often give a space or the answer. `[measured]` A fair version of these tests has to score the answer and not
its first token. It was written on 2026-12-04 (next section: the log-probability of the whole answer).

### The transplant repeated, with the whole answer as the measure and at more positions (added 2026-12-04)

228 pairs of two-hop prompts on held-out cities (114 receivers, two donors each): the same relation, another
country and another answer, the same number of tokens, so that the two prompts differ in the city's tokens
only. At the shipped three passes, on the GPU (`bridge_v1`, D123, D124). A pass of the receiver is handed the
donor's state at some positions, everything else its own. The measure is the log-probability of the donor's
whole answer minus that of the receiver's own, teacher forced: -8.15 nats unedited and +8.02 on the donor's own
prompt. "Share of the way" lies between those two, over all pairs. The right answer has the higher
log-probability on both prompts in 222 of the 228 pairs; on those alone every share below is within 0.004.
`[measured]`

| Handed from the donor | Pass 2 reads it: share of the way | Pass 3 reads it: share of the way | Donor's answer the likelier one (pass 3), % of pairs |
|---|---|---|---|
| The whole message, from the city on | 0.060 | 0.386 | 32.0 |
| The message at the city's tokens | 0.041 | 0.085 | 5.7 |
| The message between the city and the last position | 0.004 | 0.088 | 4.4 |
| The message at the last position | 0.001 | 0.020 | 2.6 |
| The bridge-country subspace at the last position (56 dimensions) | 0.0005 | 0.013 | 2.2 |
| Its 20 matched random subspaces | -0.0007 to 0.0007 | -0.0001 to 0.0015 | |
| Reference: the donor's prelude output instead, own message | 0.056 | 0.172 | 11.8 |

Unedited, the donor's answer is the likelier one in 2.2% of pairs.

- **What pass 2 hands pass 3 decides a good part of the answer.** With the donor's whole message, the
  preference moves 6.25 of the 16.2 nats between the two prompts, and the donor's answer becomes the likelier
  one in 32% of pairs. What pass 1 hands pass 2 does little (0.06). `[measured]`
- **More than the depth-wise input does.** Pass 3 started from the donor's prelude output, with its own
  message, moves 0.17 of the way. That reference swaps the block sum a pass starts from; the embeddings every
  layer also reads stay the receiver's, as does everything the output layers read. `[measured]`
- **It is spread over positions.** Handed over alone, the city's tokens, the positions after them and the last
  position move 0.085, 0.088 and 0.020: 0.19 together, against 0.39 for all at once. `[measured]`
- **The bridge country's subspace at the answer position is used, and is a small part:** 0.013 of the way,
  above every one of its 20 controls (at most 0.0015), and two thirds of the 0.020 that the whole message at
  that position moves (the row above it). At the state pass 2 reads it is inside its controls. `[measured]`
- **What this does not show:** that what is carried is the country. The donor's message also holds whatever
  else pass 2 made of the donor's city. Only the subspace row is specific to the bridge entity. `[inferred]`
- Of six predictions for this run (D123), five held. The miss: that the whole message would move the
  preference more than half of the way (0.386).

## The five predictions

| # | Prediction | Verdict | Basis |
|---|---|---|---|
| 1 | Pass-phase state | **Confirmed** (7 prompts here; 35 held-out prompts in Phase 4) | pass decodable at 100%; one direction swapped makes pass 3 read, route and write as pass 2; 20 controls do nothing (7 prompts); a fourth pass (extrapolation, 220 prompts) does not repeat the last pass. Added 2026-12-03 from the Phase 4 note: the replay holds on 35 held-out prompts (88.7% of positions, controls 0%), and pass 4 handed the counter content of the second state acts as a last pass (100%, controls 6 to 9%; extrapolation) |
| 2 | Routing state | **Confirmed, with a small effect on the output** | experts differ by pass (36% to 49% change, 344,862 positions); forcing pass 1's costs 0.063 nats (220 prompts); the previous pass's state sets where the next reads |
| 3 | Carried intermediate results | **Partly supported** (2026-12-04; the pilot had been inconclusive) | bridge country decodable, rising 0.69 to 0.98; pass 3 handed another prompt's whole message moves the answer preference 39% of the way to that prompt's (228 pairs; 17% for the depth-wise input); the bridge-country subspace at the answer position carries 1.3%, above all 20 controls; carries and pointer nodes not decodable |
| 4 | Storage at low-information positions | **Refuted for punctuation and repeated tokens; not supported for the first position** | punctuation and repeated tokens equal random positions (80 and 22 cases); the first position costs 3 to 6 times a random one, but its state depends on the first token alone |
| 5 | Latched scratch register | **Not supported** | none of 86 directions of the spectra (8 prompts, tested where found) and none of 12 candidate subspaces (42 held-out prompts) meets the four conditions, with controls matched in variance or in size; the directions of the leading eigenvalues carry content across passes, but the input layers write them and the output layers read them; the pass counter's directions fail conditions 1, 2 and 4, with a swap or a mean as the replacement (35 held-out prompts, added 2026-12-04) |

The verdicts are `[inferred]` from the `[measured]` results in the last column. The brief ranked these from
most to least likely. So far the order holds at the top: the first is confirmed.
The last is without support. Its one lead was followed and is not a register. What was found in its place is
weaker than the prediction and close to the third one: content that the loop carries from pass to pass, in
directions that are in plain view of the input and the output. What that content is has been asked once, in
the transplant of 2026-12-04: part of what pass 2 hands pass 3 decides a two-hop answer, and 1.3% of the way
is pinned to the bridge entity. `[inferred]`

## Limits

- **Size.** The capture is at full size. Necessity, routing and depth tests: 220 prompts. Position tests: 55
  prompts. Subspace tests: 42 held-out prompts of at most 128 tokens. The counter against the four conditions:
  35 held-out prompts. The transplant: 228 pairs of two-hop prompts, one kind of question. Pilot size in this
  note: the replay (7 prompts; 35 in the Phase 4 note) and the decoding of carries and pointer nodes. Spectra: 8
  prompts of at most 14 tokens, three of them cut from longer prompts, and every position of one.
- **The directions of the spectra are tested at the state they were found at,** on 8 prompts. Nothing says how
  the picture changes at later positions of a long prompt.
- **Controls.** Controls matched in variance pooled over the passes are smaller in edit than their candidates.
  The rerun rescales the controls' edits, which for them is not mean ablation, and for coordinate 2027 leaves
  the controls moving the view 16% further than the candidate. The scratch-subspace test on the toy models
  pooled the variance in the same way; re-run with controls of the right size, its table stands (Phase 1 note,
  addition of 2026-12-03). The frozen ratio of condition 4 was fitted on the candidates' own effects and has no
  control in it; an earlier version of this note said it rested on them.
- **What the test cannot see.** On toys where the count of passes must be carried, clearing its direction does
  not change the output measurably at the median operating point (it is above every control at 34 of 128): the
  value mostly survives the loss of one or two directions. A null in output
  effect from the "where found" test does not show that a direction carries nothing.
- **One checkpoint, at its shipped count.** This note is about Inkling 2 Mini with three passes, and one run at
  four on 220 prompts, which is extrapolation. The research model, and pass counts up to 33 on both, are in
  the Phase 4 note.
- **Not traced to a generated file in the audit of 2026-12-05:** the median 0.81 for how much the prelude
  output varies along the 86 directions, and the share of squared length in a direction's ten largest
  coordinates (5% to 9%). Both were computed from the stored arrays when the section was written and were not
  recomputed.
- **Spectra are of short prompts.** The whole-sequence map is affordable only there. Whether its leading
  eigenvalue stays above 1 on long prompts is not known. It did on all eight short ones.
- **The mean message.** It is taken over 110 prompts that include long ones. The pilot took it over 21 short
  prompts, which is one reason its numbers differ from these.
- **Probes read the last position only.** A value held at another position would be missed.
- **The answer measure** of the runs before 2026-12-04 scores a first token that is a space for many prompts
  (Content, above). The transplant of 2026-12-04 scores the whole answer.
- **Mean ablation.** The subspace conditions use it, and it cannot move a quantity that is constant within a
  pass, such as the count.
- **Float32 products.** The library has no float64 path; the Jacobian products are float32.
- **Predictions that mostly said "the pilot repeats".** The first 25 were of that kind; 24 held and one held
  in one half (the loss at four passes rose as predicted, the KL stayed under 0.3). That confirms
  the pilot and the port to the GPU; it is weaker evidence about the model than a prediction that could have
  gone either way. The 31 that followed were not of that kind.

## Open

1. What the content carried along the leading directions is, and whether it is what a multi-step prompt needs
   (prediction 3). The directions are in hand; the probes for them are not written. The transplant of
   2026-12-04 asks the question for whole messages, not for these directions.
2. Passes 5 and 6 on Inkling: run on 2026-12-03, and on to 33 passes (Phase 4 note,
   `results/phase4/SUMMARY.md`). Pass 6 clears the marker and sharpens the output again; the loop goes round
   its three passes for as long as it is run. Extrapolation.
3. The pass counter's replay at more than pilot size: done on 35 held-out prompts with 20 controls per
   candidate (Phase 4 note, "The hold test"): 88.7% of positions, where the pilot had 7 prompts. The transplant
   was at pilot size until 2026-12-04 (item 4).
4. An answer measure that scores the first token carrying content, then the transplant again, and at positions
   other than the last: done on 2026-12-04, with the whole answer as the measure ("The transplant repeated").
   Open after it: which part of what pass 2 hands on is the bridge entity, beyond the 1.3% found at the answer
   position.
5. Spectra on prompts longer than 14 tokens.
6. The research model, and more pass counts on both models (Phase 4): run on 2026-12-03, in the Phase 4 note.
