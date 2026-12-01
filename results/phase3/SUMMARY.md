# Phase 3: Inkling 2 Mini as shipped

What the runs on the real model show for each prediction of section 2 of the brief, and what they do not show.
Written 2026-12-01 after the pilots, and rewritten the same day after the runs on a GPU. Every claim is tagged
`[measured]`, `[replicated]` (reproduces a published result) or `[inferred]`.

**What is at full size and what is not.** The capture, the harness checks, the step sizes, message necessity,
routing and the position tests now rest on the full prompt set or a large part of it. The Jacobian spectra are
converged, on three prompts. The pass counter, the subspace tests, the content probes and the transplant are
still at pilot size, and their verdicts can change.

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
| `gpu_pass4_v1` | 4 | the capture at four passes: **extrapolation** | 220 prompts, 36,189 positions, capture only |
| `cpu_v1` | 1, 2, 3, 5, 8, 10 | the pilot of the capture | 42 prompts, 1,265 positions; necessity on 21 prompts, positions on 7 |
| `counter_cpu_v1` | 4 | pass-index probe and partial replay | probe: 29 prompts fitted, 13 held out; replay on 7 held-out prompts, 20 controls per candidate |
| `subspaces_cpu_v1` | 7 | four conditions, clear, latch, swap | 5 candidates, 3 held-out prompts, 20 controls per candidate |
| `content_cpu_v1` | 9 | capture for the content probes | 942 prompts, 17,211 positions |
| `content_probes_cpu_v1` | 9 | decoding of intermediate values | fitted on the workstation from the capture; no model |
| `transplant_cpu_v1` | 9 | transplant of a decoded value between prompts | 2 values, 6 receivers each, 20 controls |
| `jacobian_cpu_v1` | 6 | the pilot of the spectra | the same 3 prompts, about 100 products per Arnoldi run |

Positions are counted with the first position of every prompt left out. A mean over positions is given with a
95% interval from resampling whole prompts, because the positions of one prompt are not independent. The
checkpoint was trained at three passes: anything said about one or two passes is **extrapolation** and is marked.

The numbers of the full capture are in `gpu_v1/tables.md` and `gpu_v1/d66_scores.md`; the comparison of the two
devices in `gpu_smoke_v1/compare_cpu_v1.md`; the spectra in `jacobian_gpu_v1/tables.md`.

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
- **Prediction 1 holds at pilot scale: the state carries a pass count.** One or two directions of the state,
  taken from the pass before, make pass 3 behave largely as pass 2. Matched random subspaces do nothing.
  `[measured]`
- **A fourth pass does not repeat the last pass (extrapolation).** It writes the marker coordinate back, reads
  block 3 less and routes more like pass 1, and the loss rises by 0.23 nats. `[measured]`
- **Prediction 4 fails for punctuation and for repeated tokens.** Messages there matter no more than at random
  positions (80 and 22 cases). The first position matters 3 to 6 times as much as a random one; its state
  depends on the first token alone. `[measured]`
- **Prediction 5 is not supported so far, and has one new lead.** None of five candidate subspaces meets the
  conditions for a scratch register (pilot). The converged spectra have no eigenvalue near +1 at the last
  position, but the whole-sequence map at the state pass 2 reads has a real eigenvalue within 0.05 of +1 on two
  of three prompts. Its direction has not been tested as a candidate. `[measured]`
- **Prediction 3 is open.** The bridge entity of a two-hop question is decodable and more so after each pass,
  but transplanting it at the answer position does not carry the donor's answer (pilot). `[measured]`
- **At the state pass 3 reads, the whole-sequence map enlarges some small changes.** Its leading eigenvalue is
  1.33 to 1.64 on the three prompts, while the map at the last position alone has 0.68 to 0.84. Neither state
  is a fixed point, so this describes one pass at that state, not repetition. `[measured]`
- **On the one prompt examined position by position, that eigenvalue sits at the second token.** The
  whole-sequence spectrum is the one-position spectra taken together. Both the eigenvalue of 1.63 and the real
  eigenvalue of 1.00 at the state pass 2 reads belong to position 1. Position 2 is at 1.01 and the other five
  are below 0.9. Along the 1.63 direction the pass returns a change 1.63 to 1.71 times as large, for changes of
  0.1% to 10% of the state. `[measured]`
- **The pass map is only piecewise smooth.** Of 18 directions, a change of 0.1% of the state flips an expert
  choice in 1, a change of 1% in 9, of 3% in 14, of 10% in all 18. The Jacobian describes the map only up to
  the first flip. `[measured]`
- **Predictions written before the GPU runs:** 25 across five runs. 24 held and one held in one half and missed
  in the other (how far the four-pass output is from the three-pass one). `[measured]` Most of them said that
  the pilot's numbers would repeat at scale; the pilot's numbers did.

## Against the approved plan

| Step | Plan | Status |
|---|---|---|
| 1 | capture at 200k positions; hooks on and off give the same logits | done: 344,862 positions, logits identical on all 2,467 prompts; full states kept at a tenth of the positions |
| 2 | reproduce Goodfire's statistics | done on the full capture |
| 3 | message necessity per pass and per reader group | done on 220 prompts, 20 per category |
| 4 | pass counter: probe, partial replay, an extra pass | probe and replay on 7 prompts (pilot); one four-pass run on 220 prompts (extrapolation). **Not done:** the research model |
| 5 | routing | switch rates on the full capture; interventions on 220 prompts |
| 6 | Jacobian spectra, singular values, mode-wise check | 3 prompts, all 12 Arnoldi runs converged; every position of one prompt. **Not done:** more prompts |
| 7 | subspace tests | 5 candidates on 3 prompts (pilot). **Not tested:** Jacobian directions, gate directions |
| 8 | positions | first position, punctuation and repeated tokens on 55 prompts |
| 9 | content: decode and transplant | decode on 942 prompts; transplant on 6 receivers per value (pilot) |
| 10 | internal controls | depth-wise reference done on 220 prompts. **Not done:** the research model at one pass |

## Predictions for the GPU runs, scored

Each set was written and committed before its run (`NOTES/decisions.md`, D66, D68, D69, D72).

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
| J2 | every converged one-position leading modulus between 0.35 and 0.95; 0.912 at `twohop-0215`, state of pass 1 | 0.404 to 0.912; 0.912 | held |
| J3 | whole sequence at the state of pass 2: leading modulus above 1 on at least two of three prompts | 1.634, 1.642, 1.329 | held |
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
two passes to three is 0.75.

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

Output by pass count. **Pass counts 1 and 2: EXTRAPOLATION (the checkpoint was trained at 3).**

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

Pilot scale; not rerun on the GPU.

**Decoding.** A linear probe on the state names the pass on held-out prompts at 100% (403 positions; chance 33%,
shuffled-label control 34%). It does so from either block alone. Removing the two class-mean directions leaves a
probe at chance (33%); removing the probe's own directions, up to six, leaves it at 100%. `[measured]`

**Partial replay.** Pass 3 reads the state of pass 2 with only a candidate subspace taken from pass 1. Means over
7 held-out prompts; ranges are over 20 matched random subspaces. `[measured]`

| Measure | Class means (2 dimensions) | Pass 2 minus pass 1 (1 dimension) | Random controls | Whole state |
|---|---|---|---|---|
| State written is read by the probe as pass 2's | 88% | 85% | 0% | 100% |
| Coordinate 2027 written in block 3 (unedited: about -4) | +24.8 | +24.7 | -4.1 to -4.0 | +30.0 |
| Readers' weight on block 3: share of the way to pass 2's | 0.68 | 0.68 | -0.01 to 0.01 | 1.00 |
| Experts shared with pass 2 | 0.76 | 0.76 | 0.66 to 0.67 | 1.00 |
| Output: KL from the three-pass model | 0.141 | 0.141 | 0.0001 to 0.0004 | 0.382 |
| Output: KL from the two-pass model | 0.231 | 0.232 | 0.436 to 0.440 | 0 |

The plan's prediction for a subspace that carries the count was: the edited pass writes a state that reads as
pass 2, routes like pass 2, and writes coordinate 2027 with pass 2's sign, while the output stays closer to the
three-pass model than to the two-pass model, and random subspaces do none of this. Every part holds. `[measured]`
A single direction is enough.

## A fourth pass (step 4). EXTRAPOLATION: the checkpoint was trained at 3 passes

One run at four passes on 220 prompts (20 per category, 36,189 positions), capture only. Everything about pass
4 in this section is out of distribution for this checkpoint. The driver gives the library's own logits at four
passes on all 220 prompts (largest difference exactly 0). `[measured]`

The plan's question: does a fourth pass repeat the last pass's behaviour, or revert?

| | Pass 2 | Pass 3 | Pass 4 (extrapolation) |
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
  output is nearer than the three-pass one (KL 0.28 against 0.44); the top token agrees slightly more often
  with the three-pass output (0.78 against 0.76). On repeated text and arithmetic prompts the loss does not
  rise. `[measured]`
- **It routes more like pass 1 than pass 3 did.** Pass 4 shares 0.56 of its experts with pass 1 and 0.52 with
  pass 3; pass 3 shares 0.52 with pass 1. `[measured]`

Taken with the partial replay, which is still at pilot size: the behaviour of the last pass (clearing the
marker, sharpening the output) belongs to a pass that reads a state marked as the second pass's. A pass that
reads the cleared state behaves like an earlier pass. The model has no count beyond what the state says.
`[inferred]`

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
  (pilot). `[measured]`

## Jacobian of the pass maps (step 6)

Three prompts (`arith-0197`, 7 tokens; `repeat-0007`, 11; `twohop-0215`, 14), at the two operating points of
the shipped run: the state read by pass 2 and the state read by pass 3. Routing is held at the selection of the
operating point. No operating point is a fixed point, so an eigenvalue above one does not by itself mean growth
under repetition. All 12 Arnoldi runs converged (tolerance 1e-3). `[measured]`

| Prompt | Map | State read by pass 2: leading moduli | State read by pass 3: leading moduli |
|---|---|---|---|
| `arith-0197` | last position | 0.50, 0.48, 0.47 | 0.84, 0.84, 0.75 |
| `arith-0197` | whole sequence | 1.00, 0.79, 0.62 | 1.63, 1.07, 1.07 |
| `twohop-0215` | last position | 0.91, 0.91, 0.73 | 0.74, 0.55, 0.55 |
| `twohop-0215` | whole sequence | 1.38, 1.01, 0.91 | 1.64, 1.39, 1.38 |
| `repeat-0007` | last position | 0.40, 0.39, 0.38 | 0.68, 0.60, 0.60 |
| `repeat-0007` | whole sequence | 0.87, 0.71, 0.69 | 1.33, 1.17, 1.13 |

- **At the last position the map contracts.** The leading modulus is 0.40 to 0.91, and none of the six leading
  eigenvalues is within 0.05 of the unit circle. `[measured]`
- **Over the whole sequence it does not.** At the state pass 3 reads, the leading modulus is above 1 on all
  three prompts (1.63, 1.64, 1.33), with four to six of the six leading eigenvalues above 1. At the state pass
  2 reads it is 1.00, 1.38 and 0.87. `[measured]`
- **A real eigenvalue near +1.** At the state pass 2 reads, the whole-sequence map has a real eigenvalue of
  1.001 on `arith-0197` and 1.012 on `twohop-0215`: to first order, a direction of the state that the pass
  hands on unchanged. `[measured]` That is what a latch would look like at one operating point. It is not shown
  to be one: the next pass's map has not been examined along it, and the direction has not been put through the
  subspace tests. `[inferred]`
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
  expert by 3%. `[measured]`
- **What the directions are made of.** Each is spread over many coordinates: the 10 largest hold 5% to 9% of
  its squared length. Coordinate 2027, the one Goodfire singled out, is the largest or among the three largest
  coordinates of all four leading directions at positions 1 and 2. `[measured]`
- The same complex pair, 0.533 ± 0.146i, is among the leading eigenvalues at positions 1 and 2 at the state
  pass 2 reads. It is not explained. `[measured]`

This is one prompt. Whether an early position carries the leading eigenvalue on other prompts, and why the
second token here, has not been run. `[inferred]`

For Q1 this means two things. A spectrum with routing held describes Inkling's pass map only inside a region
whose size varies from under 0.1% to a few percent of the state. And inside that region the last pass, taken
over the whole sequence, enlarges some changes: the shipped loop is three passes of a map that is not
contracting at the states it visits. `[inferred]`

## Subspace tests (step 7, prediction 5)

Pilot scale; not rerun on the GPU.

The four conditions for a scratch subspace are: (1) little of the prelude output's variance lies in it; (2) the
states of the passes do vary in it; (3) replacing its content in what the next pass reads changes the output more
than any matched random subspace; (4) replacing it in what the output layers read changes the output less than
0.05 times as much (frozen) and less than any control. Three held-out prompts; replacement is by the mean.
`[measured]`

| Candidate | Dimensions | 1 | 2 | 3 | 4 | Qualifies |
|---|---|---|---|---|---|---|
| Counter, class means | 2 | yes | no | no | no | no |
| Counter, probe directions | 2 | yes | no | no | no | no |
| Pass 2 minus pass 1 | 1 | no | yes | yes | no | no |
| Coordinate 2027 (both blocks) | 2 | no | no | no | no | no |
| Reader-weight directions | 48 | yes | yes | yes | no | no |

- **No candidate qualifies.** The reader-weight directions come closest. They are absent from the prelude output
  and the next pass reads them more than any control (0.0024 nats against 0.0006 to 0.0012). But the output
  layers read them nearly as much (ratio 0.83, where the test asks for under 0.05).
- **The counter subspace fails condition 3 for a reason the test builds in.** Mean ablation replaces the content
  by the mean of the same pass, which leaves the pass count where it was. The partial replay above is the test
  that moves it.
- **Swap: little transfers.** With another prompt's content put into the counter subspace, the state of the
  next pass is 10% to 16% of the way to the donor's (controls: -2% to 3%). For no candidate does the output move
  towards the donor's by more than 0.2% of the way, which is the size of the controls' own range.
- **Clear: one case of content being held.** What is removed from the two counter directions in the state of
  pass 2 is still 83% missing in the state of pass 3 (controls 8% to 13%); from pass 1 to pass 2, 37%.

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

Pilot scale; not rerun on the GPU.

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
the answer from was not tested: other positions and the depth-wise input are both candidates. `[inferred]`

**The answer measure is weaker than it looks.** The tests above score the first token of a prompt's answer.
Under Inkling's tokenizer that token is a single space for all 300 arithmetic prompts and for 126 of the 342
two-hop prompts, because a number or a rare name is split after its leading space. `[measured]` So the carry
rows could not have shown a transfer whatever the pairing, and the first-answer-token accuracies in the
generated tables are not task accuracies for those prompts. On the questions about a capital the full model's
top token is most often a colon (97 of 171 prompts); the readouts after one or two passes (extrapolation) more
often give a space or the answer. `[measured]` A fair version of these tests has to score the first token that
carries content. It has not been written.

## The five predictions

| # | Prediction | Verdict | Basis |
|---|---|---|---|
| 1 | Pass-phase state | **Confirmed at pilot scale** | pass decodable at 100%; one direction swapped makes pass 3 read, route and write as pass 2; 20 controls do nothing (7 prompts); a fourth pass (extrapolation, 220 prompts) does not repeat the last pass |
| 2 | Routing state | **Confirmed, with a small effect on the output** | experts differ by pass (36% to 49% change, 344,862 positions); forcing pass 1's costs 0.063 nats (220 prompts); the previous pass's state sets where the next reads |
| 3 | Carried intermediate results | **Inconclusive** | bridge country decodable, rising 0.69 to 0.98; transplant at the answer position does not carry it (6 receivers); carries and pointer nodes not decodable; the answer measure needs repair |
| 4 | Storage at low-information positions | **Refuted for punctuation and repeated tokens; not supported for the first position** | punctuation and repeated tokens equal random positions (80 and 22 cases); the first position costs 3 to 6 times a random one, but its state depends on the first token alone |
| 5 | Latched scratch register | **Inconclusive** | none of 5 candidates meets the four conditions (3 prompts, pilot); no eigenvalue near +1 at the last position; a real eigenvalue within 0.05 of +1 in the whole-sequence map at the state pass 2 reads, on two of three prompts (at the second token, on the one prompt examined by position), not yet tested as a candidate |

The brief ranked these from most to least likely. So far the order holds at the top: the first is confirmed.
The last is still without support, with one lead to follow.

## Limits

- **Size.** The capture is at full size. Necessity, routing and depth tests: 220 prompts. Position tests: 55
  prompts. Still at pilot size: 7 prompts for the replay, 3 for the subspace tests, 6 receivers for the
  transplant. Spectra: 3 prompts of at most 14 tokens, and every position of one of them.
- **One checkpoint.** Nothing was run on the research model. The only run away from three passes is the one
  at four, on 220 prompts, and it is extrapolation for this checkpoint.
- **Spectra are of short prompts.** The whole-sequence map is affordable only there. Whether its leading
  eigenvalue stays above 1 on long prompts is not known.
- **The mean message.** It is taken over 110 prompts that include long ones. The pilot took it over 21 short
  prompts, which is one reason its numbers differ from these.
- **Probes read the last position only.** A value held at another position would be missed.
- **The answer measure** scores a first token that is a space for many prompts (Content, above).
- **Mean ablation.** The subspace conditions use it, and it cannot move a quantity that is constant within a
  pass, such as the count.
- **Float32 products.** The library has no float64 path; the Jacobian products are float32.
- **Predictions that mostly said "the pilot repeats".** All held. That confirms the pilot and the port to the
  GPU; it is weaker evidence about the model than a prediction that could have gone either way.

## Open

1. The directions of the eigenvalues near +1 and above 1 as candidates for the subspace tests (four conditions,
   clear, swap, latch), next to the gate directions. This is the test prediction 5 still lacks.
2. The pass counter, the subspace tests and the transplant at more than pilot size. Their runners still assume
   the CPU.
3. An answer measure that scores the first token carrying content, then the transplant again, and at positions
   other than the last.
4. Spectra on more prompts, and at every position of more than one prompt.
5. The research model, and more pass counts on both models (Phase 4). The predictions are already written down
   (plan revision, section 4a); the first of them is scored above.
