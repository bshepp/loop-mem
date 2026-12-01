# Phase 3: Inkling 2 Mini as shipped. Where the pilots stand

What the first runs on the real model show for each prediction of section 2 of the brief, and what they do not
show. Written 2026-12-01. Every claim is tagged `[measured]`, `[replicated]` (reproduces a published result) or
`[inferred]`.

**This is a pilot-stage note.** Every run below is small. The capture of 200k positions that the plan calls for
has not been run, so each verdict is "at pilot scale" and can change.

## What this note rests on

Seven runs on 2026-12-01. Six ran the model, each on a cloud CPU machine (Hugging Face Jobs, 32 vCPU, 256 GB);
the seventh fitted probes on the workstation from captured states. The model is the official checkpoint
`thinkingmachines/Inkling-2-Mini` at revision `c9d0283`, loaded with stock transformers, with weights and
arithmetic in float32. Nothing here was run in bf16 or from a re-quantised build.

| Run | Plan step | What | Size |
|---|---|---|---|
| `cpu_v1` | 1, 2, 3, 5, 8, 10 | capture, message necessity, routing, positions, depth-wise reference | 42 prompts, 1,265 positions; necessity on 21 prompts, positions on 7 |
| `counter_cpu_v1` | 4 | pass-index probe and partial replay | probe: 29 prompts fitted, 13 held out; replay on 7 held-out prompts, 20 controls per candidate |
| `subspaces_cpu_v1` | 7 | four conditions, clear, latch, swap | 5 candidates, 3 held-out prompts, 20 controls per candidate |
| `content_cpu_v1` | 9 | capture for the content probes | 942 prompts, 17,211 positions |
| `content_probes_cpu_v1` | 9 | decoding of intermediate values | fitted on the workstation from the capture; no model |
| `transplant_cpu_v1` | 9 | transplant of a decoded value between prompts | 2 values, 6 receivers each, 20 controls |
| `jacobian_cpu_v1` | 6 | spectra of the pass maps, mode-wise check | 3 prompts of 7, 11 and 14 tokens |

Positions are counted with the first position of every prompt left out. The checkpoint was trained at three
passes: anything said about one or two passes is **extrapolation** and is marked.

## In brief

- **The harness is exact and reproduces the published statistics.** The step-by-step driver gives the library's
  own logits on all 42 prompts (largest difference exactly 0). `[measured]` Cross-pass readers weight block 3 at
  0.71 to 0.90,
  and coordinate 2027 in block 3 is +33 and +30 after passes 1 and 2 and -4 after pass 3, as Goodfire reported.
  `[replicated]`
- **Three passes are not an approach to a fixed point.** The state moves by 46% of its length from pass 1 to 2
  and by 95% from pass 2 to 3. `[measured]`
- **The output depends on the cross-pass messages, most at pass 3.** Replacing them by their mean costs 0.14
  nats at pass 2 and 0.60 at pass 3, eight times what the same replacement costs in the depth-wise input at pass
  3. Another prompt's messages cost 2.47 at pass 3. `[measured]`
- **Prediction 1 holds at pilot scale: the state carries a pass count.** One or two directions of the state,
  taken from the pass before, make pass 3 behave largely as pass 2. Matched random subspaces do nothing.
  `[measured]`
- **Prediction 5 is not supported so far.** None of five candidate subspaces meets the conditions for a scratch
  register, and the one converged spectrum has no eigenvalue near +1. `[measured]`
- **Prediction 4 fails for punctuation.** Messages there matter no more than at random positions. `[measured]`
- **Prediction 3 is open.** The bridge entity of a two-hop question is decodable and more so after each pass,
  but transplanting it at the answer position does not carry the donor's answer. `[measured]`
- **The pass map is only piecewise smooth.** A change of 0.1% to 3% of a state's length can flip an expert
  choice, and a flip in one or two layers moves the next state by 1% to 4% of the state's length. The Jacobian
  describes the map only up to the first flip. `[measured]`

## Against the approved plan

| Step | Plan | Status |
|---|---|---|
| 1 | capture at 200k positions; hooks on and off give the same logits | logits identical on 42 prompts; 1,265 positions captured, plus 17,211 for the content probes. **The 200k capture is not run.** |
| 2 | reproduce Goodfire's statistics | done, pilot scale |
| 3 | message necessity per pass and per reader group | done on 21 prompts |
| 4 | pass counter: probe, partial replay | done on 7 prompts. **Not done:** a fourth pass, and the research model |
| 5 | routing | done on 21 to 42 prompts |
| 6 | Jacobian spectra, singular values, mode-wise check | 3 prompts; **11 of 12 Arnoldi runs did not converge** |
| 7 | subspace tests | 5 candidates on 3 prompts. **Not tested:** Jacobian directions, gate directions |
| 8 | positions | first position and punctuation on 7 and 5 prompts. **Not tested:** filler positions |
| 9 | content: decode and transplant | decode on 942 prompts; transplant on 6 receivers per value |
| 10 | internal controls | depth-wise reference done. **Not done:** the research model at one pass |

## Harness checks (steps 1 and 2)

The driver that runs the model one pass at a time gives the library's forward logits on every one of the 42
prompts; the largest difference is exactly 0. `[measured]`

Goodfire's two published statistics are reproduced on 1,265 positions. `[replicated]`

| Statistic | Published | Here |
|---|---|---|
| Later passes read block 3 over block 2 | "later loops tend to attend to Block 3 over Block 2" | mean weight on block 3: query 0.89 and 0.90, key 0.82 and 0.75, value 0.80 and 0.71, MoE 0.87 and 0.88 (read by pass 2 and by pass 3) |
| Coordinate 2027 in block 3 | positive after loops 1 and 2, negative after loop 3; +32.4 | +33.2 after pass 1, +30.2 after pass 2, -4.2 after pass 3 (positive at 100%, 100% and 16% of positions) |

## The loop over three passes

| Part of the state | Pass 1 to 2: relative step, median | Pass 2 to 3 |
|---|---|---|
| Both blocks | 0.46 | 0.95 |
| Block 2 | 0.54 | 0.49 |
| Block 3 | 0.37 | 1.21 |

The step does not shrink: block 3 changes more on the last pass than on the one before. `[measured]` Three passes
of this model are three different computations, not three iterations towards one state. `[inferred]`

Output by pass count. **Pass counts 1 and 2: EXTRAPOLATION (the checkpoint was trained at 3).**

| Pass count | Next-token loss (nats) | Top-1 same as at 3 passes |
|---|---|---|
| 1 (extrapolation) | 3.62 | 0.60 |
| 2 (extrapolation) | 3.42 | 0.68 |
| 3 | 3.06 | 1.00 |

## Message necessity (step 3) and the depth-wise reference (step 10)

A pass reads, in place of its own messages, the mean message of each reader, or the messages another prompt
produces at the same positions. KL is from the unedited output, mean over 627 positions. `[measured]`

| What replaces the message | Read by pass 2: KL | top-1 unchanged | Read by pass 3: KL | top-1 unchanged |
|---|---|---|---|---|
| Mean message, all four readers | 0.137 | 0.78 | 0.604 | 0.60 |
| Mean message, query only | 0.019 | 0.91 | 0.028 | 0.89 |
| Mean message, key only | 0.012 | 0.93 | 0.014 | 0.94 |
| Mean message, value only | 0.025 | 0.88 | 0.082 | 0.84 |
| Mean message, MoE only | 0.051 | 0.85 | 0.065 | 0.86 |
| Another prompt's messages | 0.368 | 0.67 | 2.467 | 0.29 |

No single reader group accounts for the effect: the four together cost seven times the largest single one at
pass 3. `[measured]`

The same mean replacement made to what a pass reads from the prelude (the depth-wise input) costs 0.132 at pass
1, 0.063 at pass 2 and 0.074 at pass 3. The message costs 2.2 times as much as the depth-wise input at pass 2
and 8.2 times as much at pass 3. `[measured]` The later passes depend more on what the previous pass sent than
on a fresh reading of the prompt. `[inferred]`

## Pass counter (step 4, prediction 1)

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

## Routing (step 5, prediction 2)

| Passes | Share of experts in common | Same, other position of the prompt | Same, other prompt | First choice differs |
|---|---|---|---|---|
| 1 and 2 | 0.67 | 0.34 | 0.37 | 0.42 |
| 2 and 3 | 0.63 | 0.31 | 0.34 | 0.45 |
| 1 and 3 | 0.56 | 0.31 | 0.32 | 0.56 |

- **Expert selection differs by pass.** A third to nearly half of the experts change from one pass to the next.
  `[measured]`
- **The difference matters a little.** Forcing passes 2 and 3 to use pass 1's experts costs 0.083 nats and
  changes the top token at 16% of positions. Using a pass's own experts shifted by one position costs 0.207.
  `[measured]`
- **The message causes part of the change.** With every message replaced by its mean, a pass keeps 55% (pass 2)
  and 51% (pass 3) of the experts it chose unedited. `[measured]`
- **The previous pass sets where the next one reads.** In the partial replay above, the counter direction alone
  moves the readers' weight on block 3 two thirds of the way to the other pass's. `[measured]` The 48 directions
  that set those weights carry prompt-specific content too, but replacing it by the mean costs only 0.002 nats.
  `[measured]`

## Jacobian of the pass maps (step 6)

Three prompts, at the two operating points of the shipped run (the state read by pass 2 and by pass 3). Routing
is held at the selection of the operating point. No operating point is a fixed point, so an eigenvalue above one
does not by itself mean growth under repetition.

- **Eigenvalues: one usable spectrum.** With at most 100 products per run, 11 of 12 Arnoldi runs did not
  converge, and their values are left out of every claim (the Phase 2 note shows why). The converged one (two-hop
  prompt, last position, state read by pass 2) has leading moduli 0.91, 0.91, 0.73, 0.73, 0.68 and 0.53: inside
  the unit circle, none real and near +1, none within 0.05 of the circle. `[measured]`
- **Singular values are large.** The leading singular value of a single pass map is 7 to 21 at one position and
  14 to 25 over the whole sequence; of the product from the first state to the last, 7 to 22. `[measured]` With
  routing held, a small change in the worst direction grows 7 to 25 times in one pass, although the converged
  eigenvalues are below one: the map is far from normal. `[inferred]`
- **Mode-wise check: the linear description ends at the first routing flip.** Moving the state at one position
  along an eigenvector by 0.1% of its length reproduces the Jacobian's prediction to 0.1 to 0.4% in 14 of 18
  directions. In the other four an expert choice flips even at 0.1%, and the response is 11 to 75 times the
  change instead of 0.4 to 0.6. At 1%, 11 of 18 directions have flipped; at 10%, all 18. Where the experts of
  one or two layers flip, the next state moves by 1% to 4% of the state's length whatever the size of the
  change. `[measured]`

For Q1 this means a spectrum with routing held describes Inkling's pass map only inside a region whose size
varies from under 0.1% to a few percent of the state. `[inferred]`

## Subspace tests (step 7, prediction 5)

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
positions. Each class is set next to 20 random sets of as many other positions. `[measured]`

| Positions | Read by pass | Prompts | KL at later positions | Random sets | Prompts where it exceeds all 20 |
|---|---|---|---|---|---|
| First | 2 | 7 | 0.0146 | 0.0051 | 2 of 7 |
| First | 3 | 7 | 0.0229 | 0.0058 | 3 of 7 |
| Punctuation | 2 | 5 | 0.0202 | 0.0174 | 0 of 5 |
| Punctuation | 3 | 5 | 0.0250 | 0.0269 | 0 of 5 |

Punctuation positions matter no more than random ones. The first position matters three to four times as much as
a random one, but the effect is small and exceeds every random set in under half the prompts. The state at the
first position does not depend on the prompt, so an effect there is reliance on a constant, not storage of
anything about the prompt.

## Content (step 9, prediction 3)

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
decodable before the loop. The model does not solve the pointer task (0 of 6 first answer tokens correct in the
pilot), and nothing about its intermediate nodes is decodable.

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
the answer from was not tested: other positions and the depth-wise input are both candidates. `[inferred]` The
carry rows are not informative: in all six pairs the donor's first answer token is the receiver's own, so this
pilot could not have shown a transfer for that value.

## The five predictions

| # | Prediction | Verdict at pilot scale | Basis |
|---|---|---|---|
| 1 | Pass-phase state | **Confirmed** | pass decodable at 100%; one direction swapped makes pass 3 read, route and write as pass 2; 20 controls do nothing (7 prompts) |
| 2 | Routing state | **Confirmed, with a small effect on the output** | experts differ by pass (33% to 44% change); forcing pass 1's costs 0.083 nats; the previous pass's state sets where the next reads |
| 3 | Carried intermediate results | **Inconclusive** | bridge country decodable, rising 0.69 to 0.98; transplant at the answer position does not carry it (6 receivers); carries and pointer nodes not decodable |
| 4 | Storage at low-information positions | **Refuted for punctuation; inconclusive for the first position** | punctuation equals random positions (0 of 5 prompts); first position 3 to 4 times random but small; filler not tested |
| 5 | Latched scratch register | **Inconclusive, nothing found** | none of 5 candidates meets the four conditions (3 prompts); the one converged spectrum has no eigenvalue near +1; Jacobian directions not yet tested as candidates |

The brief ranked these from most to least likely. So far the order holds at both ends: the first is confirmed
and the last has no support.

## Limits

- **Size.** 42 prompts for the capture, 7 for the replay, 3 for the subspace tests, 6 receivers for the
  transplant, 3 prompts for the Jacobian. Prompts are at most 64 tokens (16 for the Jacobian).
- **One checkpoint at one pass count.** Nothing was run at four passes or on the research model.
- **Eigenvalues.** One converged spectrum. Arnoldi was limited to 100 products per run by the cost of a product
  on a CPU.
- **Probes read the last position only.** A value held at another position would be missed.
- **Mean ablation.** The subspace conditions use it, and it cannot move a quantity that is constant within a
  pass, such as the count.
- **Float32 products.** The library has no float64 path; the Jacobian products are float32.

## Open

1. The capture at 200k positions and the necessity and position tests at that scale. The runners work on a CPU
   only; they have to be made to run on a GPU first, in float32 (the Huginn bf16 run shows what half precision
   does to small steps: `results/phase2/`).
2. Converged spectra: more Arnoldi restarts on more prompts, which also needs the GPU.
3. Jacobian directions and gate directions as candidates for the subspace tests.
4. Where the answer of a two-hop question is carried: transplant at other positions.
5. A fourth pass and the research model. The predictions for both are already written down (plan revision,
   section 4a).
