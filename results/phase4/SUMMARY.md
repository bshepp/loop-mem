# Phase 4: Inkling 2 Mini beyond the shipped loop count

What happens when the loop is run for more passes than the checkpoint was trained with, on Inkling 2 Mini and
on the variable-loop research model, and what decides it. Written 2026-12-03, the day of the runs; later
sections carry their dates. Every claim is tagged `[measured]`, `[replicated]` or `[inferred]`; the numbers
in every table are `[measured]`. Audited against the run outputs on 2026-12-05 (`NOTES/decisions.md`, D133):
the corrections are listed there.

**EXTRAPOLATION.** Inkling 2 Mini was trained at three passes. Everything here about any other pass count is
out of distribution for it. The research model saw one to five passes in training (sampled 1:2:6:2:1) and was
post-trained at three: for it, passes above five are out of distribution. Thinking Machines caution against
comparing the two checkpoints directly, because their later training differs; the pass counts seen in training
are the difference this note leans on, and not the only one.

## In brief

- **At three passes Inkling 2 Mini is at one phase of a cycle of period 3.** Run past its trained count it
  goes round its three passes again and again, to 33 passes at least: the loss is lowest at every multiple of
  3, and from about pass 20 each round repeats the one before in its averages. The sharp phase ends 0.11 nats
  worse than at 3 passes. `[measured]`, extrapolation.
- **The research model keeps its output.** Its loss moves by 0.02 nats between 3 and 33 passes. `[measured]`
  That it was trained with the pass count varied is the likely reason `[inferred]`: a toy of the same loop shape
  shows the same contrast between a fixed and a sampled count (Phase 1 note, addition of 2026-12-03).
- **Neither state reaches a fixed point.** Inkling's steps stay at 0.5 to 0.75 of the state, and its round is
  not exact (12% of the state differs from one round to the next). The research model's state keeps moving by
  5% a pass. By the thresholds frozen in Phase 1, at 32 passes 0% of Inkling's positions and 4% of the research
  model's are converged. `[measured]`
- **One or two directions of the state set which pass a pass acts as.** Handed those directions from the
  second state, pass 4 acts as a last pass at 100% of positions (random directions of the same variance: 6 to
  9%), and the run carries on one pass behind. `[measured]` This is the causal form of the brief's prediction 1.
- **Stopping the round does not give a plateau.** With those directions held at every pass from the fourth on,
  the state nearly settles (steps fall to 0.11) and the loss rises by 0.23 nats in nine passes: at 12 passes
  it is above every phase of the unedited round (3.058 against at most 3.019). Three random subspaces of
  matched size held the same way leave the run as it was. `[measured]`
- **Two runs from states 1e-4 apart either come together or end apart** (by 12% of the state on Inkling, 5%
  on the research model), prompt by prompt: together on 74 of Inkling's 140 prompts and on 101 of the
  research model's. The frozen rule calls
  39.5% of Inkling's positions and 15.5% of the research model's chaotic at 32 passes; the separation is a jump
  to a bounded distance, not steady growth. Some of it happens inside the three trained passes. The outputs
  stay close (0.007 and 0.0003 nats at 33 passes). `[measured]`
- Of 52 predictions written before the runs of 2026-12-03, 42 held and 10 missed; with the later additions,
  62 of 75. Every miss is named in the table near the end of this note.
- **Added 2026-12-04, night: the counter decides most of whether the model answers at once.** In its chat
  format the shipped model gives a direct right answer far more often with three passes than with any other
  count (Phase 5 note: 53.9% of 358 questions with 3 passes, 0% to 16.5% with 1, 2, 4, 6 or 10). Two
  directions of the state, set at every position to what a second state holds, bring the direct right answer
  back with four passes (19% to 56% of 208 questions) and with six (14% to 37%); set to what a first state
  holds they take it away with three (80% to 28%). The same edits in matched random directions leave every
  share within 4 points. `[measured]`, extrapolation; 6 of 8 predictions held.
- **Added 2026-12-04: both irregularities are the routers.** What separates two nearby runs is a flipped
  choice of experts and nothing else: with the unperturbed run's choices forced, no position of any prompt
  ends more than 0.11% of the state away, on either checkpoint. And Inkling's round of three is exact once the
  choices repeat: with the
  experts of every pass taken from the pass three before, the state returns to within 0.03% and the frozen
  classifier calls 86% of positions cyclic (free run: 3.6%). `[measured]` All nine predictions for those three
  runs held (D114, D117).
- **Added 2026-12-04: the output layers read the marker coordinate, and it explains little.** Giving
  coordinate 2027 its pass-3 value in the state the output layers read closes 1.5% of the gap between the
  two-pass and the three-pass output, more than the same edit at any of 20 other coordinates. `[measured]`,
  extrapolation; 3 of 3 predictions held (section "The marker and the output layers").
- **Added 2026-12-04: bfloat16 and float32 choose other experts** in some core layer at 97% of positions
  within the shipped three passes, while the output barely moves. Statements about particular expert choices
  are about the float32 run. `[measured]`; 2 of 3 predictions held.

## What this note rests on

Official checkpoints, stock transformers, weights and arithmetic in float32, one H200 GPU per run through
Hugging Face Jobs: `thinkingmachines/Inkling-2-Mini` at revision `c9d0283` and
`thinkingmachines/TML-d24-varloop-research` at revision `91a57fe`. The research model loads with the same
library class; its pass count is the config's `loop_num_passes`. The step-by-step driver gives the library's own
logits at every pass count used here, on every prompt (largest difference exactly 0). `[measured]`

| Run | What | Size |
|---|---|---|
| `inkling_pass6_v1`, `inkling_pass9_v1` | capture at 6 and at 9 passes | 220 prompts of prompt set version 2 (20 per category), 36,189 positions |
| `research_pass6_v1`, `research_pass9_v1` | the same on the research model | the same prompts |
| `inkling_pass33_v1`, `research_pass33_v1` | the sweep: capture at 33 passes, which gives every count from 1 to 33 | the 140 of those prompts with at most 128 tokens, 5,025 positions |
| `reset_v1` | the hold test: a pass reads its state with the counter content of an earlier state | 35 held-out prompts (5 per category, 1,328 tokens), 4 edits, 3 candidates, 20 controls each |
| `inkling_twin33_v1`, `research_twin33_v1` | twin trajectories: every prompt run twice from states 1e-4 apart, the frozen classifier on every position | the 140 prompts, 5,025 positions |
| `hold_v1` | the counter content held at every pass from the fourth to the twelfth | the 35 prompts of the hold test, 2 candidates, 3 controls each |
| `inkling_twin_routing_v1`, `research_twin_routing_v1` | twin runs with the experts recorded, and a twin made to use the unperturbed run's experts (added 2026-12-04) | the 140 prompts, 12 passes |
| `inkling_periodic_routing_v1` | the run to 33 passes with the experts of every pass from the seventh on taken from the pass three before (added 2026-12-04) | the 140 prompts, 5,025 positions |
| `inkling_coda_marker_v1` | the marker coordinate given its pass-3 value in the state the output layers read, at 1 and 2 passes (added 2026-12-04) | the 140 prompts, 5,025 positions, 20 controls of each of two kinds |
| `inkling_precision_v1` | the same weights loaded in bfloat16 and in float32 (added 2026-12-04) | the 140 prompts, 6 passes |
| `inkling_chat_hold_v1`, `inkling_chat_hold_b_v1` | the hold test made while the model answers a question in its chat format (added 2026-12-04, night) | 208 questions, 5 tokens written, 3 controls per edit |

Positions are counted with the first position of every prompt left out. The task measure is the next-token loss
on the prompt itself with n passes, over every position: the answer measure of Phase 3 scores the first token of
the answer, which is often not the token that carries it (Phase 3 note, "Content"), so accuracy on the answer is
not reported. The probe is a linear read-out of the pass index, fitted on the three trained passes of the full
capture of Phase 3 on prompts that are then left alone. Predictions were written into `NOTES/decisions.md` and
committed before each run: D84 to D99 for the runs of 2026-12-03, and D113 to D119, D122, D123 and D129 to D132
for the additions.

## The first nine passes (220 prompts)

| After pass | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini: next-token loss with that many passes | 2.941 | 2.758 | 2.370 | 2.604 | 2.585 | 2.407 | 2.622 | 2.568 | 2.426 |
| coordinate 2027 of block 3 | +33.4 | +30.2 | -5.8 | +25.1 | +27.7 | -2.5 | +25.6 | +26.2 | -1.2 |
| pass the probe takes the state for | 1 | 2 | 3 | 1 (72%) | 2 (98%) | 3 (99.9%) | 1 (73%) | 2 (91%) | 3 (99.8%) |
| relative step from the pass before | | 0.48 | 1.00 | 0.88 | 0.59 | 0.85 | 0.83 | 0.55 | 0.81 |
| Research model: next-token loss | 2.410 | 2.391 | 2.368 | 2.367 | 2.368 | 2.369 | 2.371 | 2.372 | 2.374 |
| the same coordinate | +5.8 | +7.4 | +4.8 | +5.0 | +4.8 | +4.9 | +4.8 | +4.8 | +4.8 |
| pass the probe takes the state for | 1 | 2 | 3 | 3 (96%) | 3 (99%) | 3 (98%) | 3 (99%) | 3 (99%) | 3 (99%) |
| relative step from the pass before | | 0.42 | 0.44 | 0.22 | 0.16 | 0.12 | 0.10 | 0.09 | 0.08 |

- **Inkling goes round its three passes again.** Pass 4 puts the state back near the start of the loop; pass 5
  then behaves as a second pass and pass 6 as a last one: it clears the marker coordinate, reads the way pass 3
  reads (the readers' weights on block 3 return to pass 3's), picks 75% of pass 3's experts, and the loss
  comes back to within 0.04 nats of the three-pass loss. The third round repeats the second. `[measured]`
- **Each round is a slightly worse copy.** The loss at the sharp phase is 2.370, 2.407, 2.426, and the marker
  is cleared at 87%, 68% and 62% of positions. `[measured]`
- **The research model settles where Inkling cycles.** Its loss is flat to 0.006 nats from three passes to
  nine, from pass 3 on every step is smaller than the one before, the probe takes every later state for a third pass, and it
  has no marker of the pass: no coordinate of block 3 moves by more than 2.6 between passes. `[measured]`
- Both checkpoints reach the same loss at three passes (2.370 and 2.368) in opposite ways: the research model
  is within 0.05 nats of it after one pass, Inkling gets there in three distinct steps. `[measured]`

## To 33 passes (140 prompts of at most 128 tokens)

| Passes | 1 | 2 | 3 | 4 | 5 | 6 | 9 | 12 | 18 | 24 | 30 | 31 | 32 | 33 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini: loss | 3.459 | 3.259 | 2.892 | 3.125 | 3.081 | 2.944 | 2.970 | 2.980 | 2.999 | 2.999 | 3.005 | 3.184 | 3.104 | 3.004 |
| Research model: loss | 2.892 | 2.884 | 2.855 | 2.856 | 2.858 | 2.860 | 2.867 | 2.869 | 2.871 | 2.875 | 2.876 | 2.877 | 2.876 | 2.876 |
| Inkling 2 Mini: step into this pass | | 0.47 | 0.95 | 0.82 | 0.54 | 0.76 | 0.72 | 0.71 | 0.71 | 0.70 | 0.70 | 0.75 | 0.50 | 0.70 |
| Research model: step into this pass | | 0.41 | 0.43 | 0.20 | 0.14 | 0.10 | 0.066 | 0.058 | 0.056 | 0.053 | 0.053 | 0.053 | 0.053 | 0.053 |

These are the short prompts, so the losses are higher than on the 220. `[measured]` The figure is
`figures/passes.png` (numbers in `figures/passes.json`).

- **Inkling settles into a round of three, not into a state.** From about pass 20 every round repeats the one
  before in its averages. For the first, second and third pass of a round (means over the last four rounds;
  the steps are those into passes 31, 32, 33): loss 3.185, 3.104, 3.003; steps of 0.75, 0.50 and 0.70 of the
  state; marker coordinate +25.4, +24.2, +0.9; output entropy 3.13, 2.90, 2.75 nats; KL from the output with
  one pass fewer 0.25, 0.16, 0.21 nats. In all 11 rounds the loss is lowest at the multiple of 3. The sharp
  phase ends 0.11 nats above the three-pass loss, and 0.08 of that is lost in the first three rounds.
  `[measured]`
- **The probe still follows the round at the end:** it takes the state of pass 33 for a third pass at 96% of
  positions, that of pass 32 for a second at 76%, that of pass 31 for a first at 56% (the 467 positions of
  114 prompts whose states were stored). `[measured]`
- **The round is not exact.** After pass 33 the state is 12% away from the state after pass 30 (median over
  stored positions; a tenth of them under 5%, a tenth over 28%), and that distance has barely moved since pass
  20. `[measured]`
- **The research model does not reach a fixed point either.** Its step stops shrinking at 5.3% of the state
  (level from pass 20) and consecutive updates point against each other (cosine -0.8). Its output does settle:
  the KL between the outputs of consecutive pass counts is 0.0012 nats from pass 20 on, and the loss is
  0.020 nats higher with 33 passes than with 3. `[measured]`

## The hold test: the counter content steers the round

Pass k+1 reads the state of pass k with only a candidate subspace of it, in the reader's view, taken from the
state of an earlier pass. Candidates: the two class-mean directions that separate the three passes; the single
direction from the mean state of pass 2 to that of pass 3; coordinate 2027 in both block sums. Controls: 20
random subspaces per candidate, matched in dimension and in variance within the edited pass. On these 35 prompts
the loss with 1 to 5 passes is 3.239, 3.072, 2.832, 2.991, 2.942.

| Edit (class-mean directions) | The written state is read as | Controls | Loss | KL from the reference output |
|---|---|---|---|---|
| pass 3 reads state 2 with the counter content of state 1 | a second pass at 88.7% of positions (unedited 0%) | 0.0% | 2.923 (unedited 2.832; two passes 3.072) | 0.215 (unedited 0.479) from the two-pass output |
| **the hold:** pass 4 reads state 3 with the counter content of state 2 | a third pass at 100.0% (unedited 6.6%) | 5.6 to 8.6% | 2.912 (unedited 2.991; three passes 2.832) | 0.063 (unedited 0.235) from the three-pass output |
| pass 4 reads state 3 with the counter content of state 1 | a second pass at 99.6% (unedited 29.8%) | 25.1 to 31.3% | 3.057 (two passes 3.072) | 0.163 (unedited 0.204) from the two-pass output |
| the hold, then one unedited pass | | | 2.991 (unedited four passes 2.991; five passes 2.942) | 0.066 from the four-pass output, 0.111 from the five-pass one |

- **One or two directions of the state set which pass a pass acts as.** Handed the counter content of the
  second state, pass 4 acts as a last pass: it clears the marker (+3.0 after the pass; unedited about +26),
  picks 75% of pass 3's experts (unedited 62%), and its output moves three quarters of the way back to the
  three-pass output in KL. The single direction does the same (99.9%, loss 2.908). No random subspace of the
  same variance does anything: the written state moves 0.2% to 0.7% of the way, against 73%. `[measured]`
- **The edit moves the phase of the round and nothing else.** One unedited pass later the run gives the
  four-pass output: it is one pass behind. `[measured]`
- **Half the loss comes back.** 49.96% of the gap between the four-pass and the three-pass loss (bootstrap
  interval over prompts 17% to 70%, D94): the held pass is a last pass applied to a state a last pass has
  already written. `[measured]`
- **The outlier coordinate is a small part of the counter.** Coordinate 2027 alone moves the written state 8%
  of the way (its 20 controls: 0.1% to 0.7%) and the loss by 0.017 nats (2.974; controls 2.986 to 3.002;
  unedited 2.991). `[measured]`
- The pilot's replay of Phase 3 (7 prompts) holds at five times its size. `[measured]`

## Holding the counter at every pass beyond three

The edit of the hold test, made at every pass from the fourth to the twelfth: each pass reads the state before
it with the candidate's content taken from the unedited second state. Same 35 prompts and fit; two candidates,
three controls each.

| After pass | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| Held: next-token loss | 2.832 | 2.912 | 2.948 | 2.972 | 2.996 | 3.013 | 3.031 | 3.039 | 3.055 | 3.058 |
| Unedited: next-token loss | 2.832 | 2.991 | 2.942 | 2.903 | 3.014 | 2.940 | 2.923 | 3.019 | 2.945 | 2.926 |
| 3 random subspaces held instead: next-token loss, lowest to highest | | 2.991 to 2.996 | 2.939 to 2.943 | 2.902 to 2.906 | 3.013 to 3.017 | 2.938 to 2.942 | 2.921 to 2.923 | 3.024 to 3.029 | 2.936 to 2.939 | 2.925 to 2.929 |
| Held: median step into the pass | 0.93 | 0.42 | 0.29 | 0.21 | 0.16 | 0.14 | 0.13 | 0.12 | 0.11 | 0.11 |
| Unedited: median step into the pass | 0.93 | 0.81 | 0.50 | 0.66 | 0.72 | 0.49 | 0.60 | 0.67 | 0.48 | 0.59 |
| 3 random subspaces held instead: median step, lowest to highest | | 0.81 to 0.81 | 0.50 to 0.50 | 0.65 to 0.66 | 0.72 to 0.72 | 0.49 to 0.49 | 0.60 to 0.60 | 0.66 to 0.67 | 0.47 to 0.48 | 0.58 to 0.59 |
| Held: KL from the three-pass output | 0 | 0.063 | 0.101 | 0.136 | 0.163 | 0.189 | 0.212 | 0.231 | 0.247 | 0.261 |
| Held: share of positions read as a third pass | | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

- **Two directions are enough to stop the round.** Every held pass acts as a last pass, the marker stays
  cleared (about +0.5), and the steps shrink to 0.11 of the state where the unedited run keeps stepping by
  0.5 to 0.7. The single direction does the same (step 0.109, loss 3.037 at 12 passes). With random directions
  held, the run is the unedited one at every pass (the two control rows of the table; at 12 passes 2.922 to
  2.929 over both candidates' controls, against 2.926). Three controls per candidate here, not 20.
  `[measured]`
- **A last pass applied again is not harmless.** The output moves away from the three-pass output at every
  held pass, and the loss ends at 3.058: above the unedited run at 12 passes (2.926), above the average of
  its last round (2.963) and above its worst phase (3.019). Earlier it is not above every phase: at pass 7 the
  held run is at 2.996 and the unedited one at 3.014. `[measured]`
- So the round is not what stands between Inkling and a plateau like the research model's. `[inferred]`

## The counter decides whether the model answers at once (added 2026-12-04, night)

The hold tests above are on bare text and measure loss. In its chat format the shipped model, asked a question
that ends "answer with the number only", gives the right answer at once far more often with its three passes
than with any other count (53.9% of 358 questions against 0% to 16.5%): with two or four it mostly restates
the question or writes a first step (Phase 5 note, "Answers in the chat format"). Here
the edit of the hold test is made while the model answers. 208 questions of the kinds it answers at once with
three passes (100 sums, 50 pointer chains of one hop, 58 two-hop facts); 5 tokens written with the step-by-step
driver, the edit made anew at every token (`inkling_chat_hold_v1`, `inkling_chat_hold_b_v1`; D129, D130,
D132). The edit replaces, at every position, the content of the counter's two directions in the state a pass
reads. Controls: the same edit in 3 of the matched random subspaces of the hold test. Right at once: the five
tokens written contain the answer; a reply such as "79796? Let me" counts, so the share is not a share of
clean, answer-only replies. **Extrapolation at every count but 3, and an edited run is not the shipped model's
forward.** `[measured]`

| Condition | Right at once, % | Its 3 controls | Sums | Chains of one hop | Two-hop facts |
|---|---|---|---|---|---|
| 3 passes | 79.8 | | 85 | 90 | 62 |
| 3 passes, pass 3 handed the counter content of the prompt's own first state | 28.4 | 77.9 to 79.8 | 0 | 70 | 41 |
| 3 passes, pass 3 handed the mean counter content of a first state | 26.9 | 77.9 to 79.3 | 0 | 66 | 40 |
| 4 passes | 18.8 | | 4 | 28 | 36 |
| 4 passes, pass 4 handed the counter content of the prompt's own second state | 56.2 | 14.9 to 18.8 | 53 | 58 | 60 |
| 4 passes, pass 4 handed the mean counter content of a second state | 55.8 | 15.4 to 19.2 | 52 | 60 | 59 |
| 6 passes | 13.9 | | 7 | 30 | 12 |
| 6 passes, pass 6 handed the mean counter content of a second state | 36.5 | 13.5 to 13.9 | 48 | 34 | 19 |
| 2 passes | 0.0 | | 0 | 0 | 0 |
| 2 passes, pass 2 handed the mean counter content of a second state | 26.9 | 0.0 to 0.0 | 37 | 34 | 3 |

- **The counter decides most of whether the answer comes at once.** Set to what a second state holds, it takes
  four passes from 19% to 56% and six passes from 14% to 37%. Set to what a first state holds, it takes three
  passes from 80% to 28%. The same edits in matched random directions leave every share within 4 points of the
  unedited one. `[measured]`
- **The edit needs nothing of the prompt.** The mean content over other prompts does what the prompt's own
  does: 55.8 against 56.2, and 26.9 against 28.4. `[measured]`
- **It does not bring everything back.** Four passes with the edit stay 24 points under three passes, and six
  passes 43 points: a pass too many has changed more of the state than the counter. `[inferred]`
- **With two passes, and pass 2 handed the counter content a last pass reads, sums and one-hop chains are
  answered at once (37%, 34%) and almost no two-hop fact (3%).** Unedited, two passes answer nothing at once.
  Next to the transplant of Phase 3, where what pass 2
  hands pass 3 moves a two-hop answer 39% of the way to another prompt's: the hop is made before the last pass,
  and a run with one pass before the last has not made it. `[inferred]`
- Of 8 predictions for these two runs, 6 held (D130, D132). The two misses: the edit brings four passes less
  far back than predicted (23.6 points under three passes; within 15 was predicted), and takes three passes
  less far down (28.4%; under 20% was predicted).

## Twin trajectories and the frozen classes

Every prompt of the sweep run twice to 33 passes, the second time with the state of pass 1 moved at every
position by 1e-4 of its length in a random direction (the frozen `twin_rel_eps`). The frozen classifier on every
position, with the twin; a window of w passes is what it sees. Float32 rounding puts the floor of the distance
between two runs near 5e-7 of the state.

| Passes seen | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| Inkling 2 Mini: converged / cyclic / chaotic / unclassified, % | 0 / 0 / 30.0 / 70.0 | 0 / 0 / 34.3 / 65.7 | 0 / 0.7 / 38.7 / 60.6 | 0 / 3.5 / 39.5 / 57.0 |
| Research model: converged / cyclic / chaotic / unclassified, % | 0 / 0 / 19.9 / 80.1 | 0.8 / 0.1 / 21.2 / 77.9 | 3.7 / 5.6 / 20.2 / 70.5 | 4.3 / 12.6 / 15.5 / 67.6 |

| After pass | 1 | 3 | 6 | 12 | 21 | 33 |
|---|---|---|---|---|---|---|
| Inkling 2 Mini: median distance between the two runs | 1.0e-4 | 4.1e-5 | 2.0e-5 | 6.5e-6 | 1.9e-6 | 1.1e-6 |
| share of positions more than 1% of the state apart | 0% | 6.8% | 29.3% | 35.6% | 40.1% | 40.1% |
| Research model: median distance between the two runs | 1.0e-4 | 2.1e-5 | 5.4e-6 | 8.6e-7 | 5.0e-7 | 4.7e-7 |
| share of positions more than 1% of the state apart | 0% | 5.1% | 15.2% | 19.2% | 19.7% | 19.9% |

No position is drifting at any window. The class fractions against the pass count are the lower row of
`figures/passes.png`.

- **All or nothing, prompt by prompt.** On 74 of Inkling's 140 prompts the two runs come together at every
  position, down to rounding. On the other 66 one position ends more than 1% of the state from its twin, and
  every later position of the prompt ends more than 0.1% away (66 of 66; more than 1% away on 61 of the 66).
  Research model: 101 together, 39 apart (every later position more than 0.1% away on all 39, more than 1%
  on 28). `[measured]` Corrected on 2026-12-05: this bullet said "apart too (66 of 66)" without the
  threshold, and the count at the 1% used elsewhere in this note is 61.
- **A jump, early, to a bounded distance.** Three quarters of the separated positions cross 1% of the state
  by pass 7, growing 13-fold in the pass in which they cross it (median 12.7, Inkling; 7.2 on the research
  model). They stay
  apart: of Inkling's positions apart at pass 12, 0.9% are together again at pass 33. They end 12% of the
  state apart on Inkling (quartiles 8% to 17%) and 5% on the research model (3% to 8%): the size of the motion
  each model keeps (previous sections). `[measured]`
- The frozen rule for "chaotic" (growth of the log distance above 0.1 a pass until the runs are a tenth apart)
  is met by such a jump. The brief's definition asks for exponential separation, which this is not shown to
  be. `[measured]` A flipped choice of experts, the one hard choice in a pass, produces it: see the next
  bullet. `[measured]`
- **Added 2026-12-04: the separations are flipped expert choices.** A twin that is made to use the unperturbed
  run's experts in every core layer of every pass stays with it: after 12 passes the largest distance at any
  position of the 140 prompts is 0.105% of the state, where the free twin has 35.6% of positions more than 1%
  away on 64 prompts. Of the 1,812 positions of the free twin that separate, 99.9% do so in a pass in which a core
  layer chose different experts at that position or an earlier one of the prompt (73.6% at that very position);
  at positions that stay together, 0.009% of (pass, position) cells have a different choice. With the routing
  held, a pass is a contraction around the run for a perturbation of this size (`inkling_twin_routing_v1`,
  D113, D114). `[measured]` The research model gives the same: 19.2% of positions apart in the free twin on 38
  prompts, none with the experts forced (largest distance 0.0004 of the state), and all 1,042 separations in a
  pass with a different expert choice at that position or an earlier one (`research_twin_routing_v1`, D117).
  `[measured]`
- **It starts inside the trained passes.** After pass 3, 6.8% of Inkling's positions and 5.1% of the research
  model's are more than 1% of the state apart. The output barely moves: 5e-5 nats between the two runs' outputs
  at 3 passes on both checkpoints, the same top token at 99.9% of positions. `[measured]`
- **The outputs stay close at any count:** at 33 passes 0.0066 nats and the same top token at 98.2% of
  positions on Inkling, 0.0003 nats and 99.8% on the research model. `[measured]`

### The same weights at two numeric precisions (added 2026-12-04)

A perturbation of 1e-4 is small. Two ways of running the same checkpoint differ by more. The shipped checkpoint
was run as the library loads it in bfloat16 and in float32, on the 140 prompts of the sweep (5,025 positions;
`inkling_precision_v1`, D122, D123). Passes 4 to 6 are extrapolation. `[measured]`

| Pass | Positions where some core layer chose other experts, % | In this pass or an earlier one, % | Positions more than 1% apart after it, % | Median distance between the two states |
|---|---|---|---|---|
| 1 | 65.0 | 65.0 | 90.4 | 0.029 |
| 2 | 85.9 | 91.2 | 96.9 | 0.052 |
| 3 | 91.0 | 97.0 | 97.3 | 0.066 |
| 4 | 94.8 | 98.8 | 98.3 | 0.11 |
| 5 | 96.5 | 99.4 | 98.4 | 0.10 |
| 6 | 96.1 | 99.5 | 98.9 | 0.10 |

- **Inside the shipped three passes the two precisions choose other experts, in some core layer, at 97% of
  positions,** on all 140 prompts, and the states end 6.6% of their length apart (median). `[measured]`
- **The output is almost the same:** the same top token at 96.5% of positions, 0.0031 nats between the two
  outputs, next-token loss 2.8925 in float32 and 2.8918 in bfloat16. `[measured]` Of three predictions for
  this run (D122, D123), two held; the miss: the same top token at 97% of positions or more.
- **So which experts a position uses, as reported in this project, is a fact about the float32 run.** The
  measurements that rest on the output (the loss by pass count, the round of three) are not touched by this;
  statements about particular expert choices are tied to the arithmetic. `[inferred]`
- What is compared: in bfloat16 the library also rounds the de-quantised expert weights, which bfloat16 does
  not hold exactly, and keeps routers, normalisations and readers in float32
  (`NOTES/architecture_inkling.md`). The two runs differ in weights by that rounding and in the arithmetic of
  the activations. The rate per layer was not stored. Nothing here says how the lab's own kernels behave.

## The brief's question

*At n = 3, is the state near a fixed point, mid-trajectory, or at one phase of a cycle?*

For Inkling 2 Mini: at one phase of a cycle of period 3. The three passes are three different steps, a counter
in the state sets which step a pass carries out, and past the trained count the counter and the steps go round
again. The cycle is in the averages and in the output; position by position the state does not return exactly,
and under the frozen thresholds 3.5% of positions are cyclic at 32 passes. `[measured]` The frozen class does
not carry this answer: it calls more of the research model's positions cyclic (12.6%). The answer rests on the
loss being lowest at every multiple of 3, on the probe following the round, and on the periodic-routing test
below. `[inferred]`

For the research model: its output is at the start of a plateau. Its state keeps moving by 5% a pass with no
period in the loss, the probe or the step; by the frozen thresholds 4.3% of its positions are converged and
12.6% cyclic at 32 passes, and 67.6% are unclassified. `[measured]`

**Added 2026-12-04: why the classifier did not say "cyclic", and what it says once the reason is removed.**
In the free run 95% of positions have, at pass 33, at least one core layer whose experts differ from those
three passes earlier. With the routing made periodic (every core layer, from pass 7 on, uses the experts of the
pass three before; the mixing weights stay each pass's own):

| At pass 33 | free run | periodic routing |
|---|---|---|
| median distance to the state three passes before | 0.124 of the state | 0.0003 |
| positions that return within 1% | 2.4% | 85.3% |
| cyclic by the frozen thresholds | 3.6% | 86.0% |
| steps into passes 31, 32, 33 | 0.75, 0.50, 0.70 | 0.76, 0.51, 0.72 |
| loss with 31, 32, 33 passes | 3.184, 3.104, 3.004 | 3.167, 3.095, 2.978 |

The steps are as large as before and the state closes its round. So the answer for Inkling 2 Mini stands
without the reservation: at three passes the state is at one phase of a cycle of period 3, and what keeps the
free run from returning exactly is the hard choice of experts changing from round to round
(`inkling_periodic_routing_v1`, D116, D117). `[measured]`

## The marker and the output layers (run 2026-12-04; written into this note on 2026-12-05)

The plan revision of 2026-11-25 predicted that the output layers key on coordinate 2027 of block 3, which is
large and positive after passes 1 and 2 and cleared after pass 3. In the state the output layers read after one
pass or after two, the coordinate was given the value it has after pass 3 at the same position
(`inkling_coda_marker_v1`; D118, D119). Controls, 20 random coordinates of each kind: the same edit elsewhere
(a coordinate given its own pass-3 value), and an edit of the marker's size elsewhere. 140 prompts, 5,025
positions. One and two passes are **extrapolation**.

| Passes | KL from the three-pass output | Share of it removed by the marker edit | 20 other coordinates given their own pass-3 value | 20 other coordinates moved as far as the marker |
|---|---|---|---|---|
| 1 | 0.678 nats | 4.2% | -2.3% to +0.5% | -178% to -38% |
| 2 | 0.436 nats | 1.5% | -2.1% to +0.6% | -263% to -56% |

- **The prediction holds as written:** the edit moves the output towards the three-pass output by more than the
  same edit at any other coordinate, and an edit of that size at another coordinate moves the output away.
  `[measured]`
- **It explains little:** 1.5% of the gap with two passes. The output layers read the marker; it is not what
  makes a two-pass output differ from a three-pass one. `[measured]`
- All three predictions for this run held (D119).

## The predictions of 2026-11-25 (plan revision, section 4a)

| | Prediction | Outcome |
|---|---|---|
| 1 | Inkling's pass 4 reads differently: its readers put visibly less weight on block 3 | Held: 0.53 to 0.66 at pass 4 against 0.74 to 0.90 at passes 2 and 3 (scored in the Phase 3 note) |
| 2 | Setting coordinate 2027 to its pass-3 value in the state the output layers read moves the two-pass output towards the three-pass one more than a random coordinate does | Held (run 2026-12-04, section above): 1.5% of the gap closed, against -2.1% to +0.6% for 20 other coordinates |
| 3 | The research model clears the marker less, and not at the last pass of a four- or five-pass run | Held, in a stronger form: it has no marker at all (the coordinate stays between +4.8 and +7.4 at every pass) |
| 4 | Multi-hop answers arrive pass by pass | Partly supported since 2026-12-04, with the answer measure repaired: Phase 3 note, "The transplant repeated"; the two-pass edit of the chat hold test above |

## Predictions written before the runs of this phase

| Set (decision entry) | Run | Held | Missed |
|---|---|---|---|
| X (D84) | Inkling at 6 passes | 7 of 8 | the marker is cleared after pass 5 (it is cleared after pass 6) |
| R (D86) | research model at 6 passes | 6 of 7 | it has a marker coordinate of its own (it has none) |
| Y (D88) | Inkling at 9 passes | 6 of 6 | |
| Z (D89) | research model at 9 passes | 4 of 4 | |
| H (D90) | the hold test | 6 of 7 | more than half the loss comes back: 49.96% did |
| V (D93) | the sweep to 33 | 5 of 7 | the research model's step below 0.03; half its trajectories converged |
| T (D96) | twin runs | 4 of 7 | Inkling's runs do not come together at the median; under 5% of the research model chaotic; outputs at 3 passes within 1e-5 nats |
| P (D97) | the counter held | 4 of 6 | a held run beats the unedited round, and its sharp phase |
| X, R, Y (D113, D115, D116) | forced and periodic routing, added 2026-12-04 | 9 of 9 | |
| Z (D118) | the marker and the output layers, added 2026-12-04 | 3 of 3 | |
| P (D122) | bfloat16 against float32, added 2026-12-04 | 2 of 3 | the same top token at 97% of positions or more (96.5%) |
| H, N (D129, D130) | the hold test in the chat format, added 2026-12-04 | 6 of 8 | four passes with the edit within 15 points of three passes (23.6 under); three passes with the edit under 20% (28.4%) |

42 of 52 for the runs of 2026-12-03, and 62 of 75 with the additions. `[measured]` Every prediction, hit or
miss, is in its decision entry with the numbers (D87, D89, D91, D92, D94, D95, D98, D99; D114, D117, D119,
D123, D130, D132).

## Limits

- **Extrapolation.** Nothing here says what either checkpoint was built to do past its trained counts. For
  Inkling 2 Mini every pass count but 3 is out of distribution.
- **Prompts.** The sweep, the twins and the tests of the counter are on prompts of at most 128 tokens (140, 140
  and 35 prompts). The first nine passes are on 220 prompts that include the long ones, and show the same
  round. The hold test in the chat format is on 208 short questions of three kinds, one wording per kind.
- **Controls.** 20 matched random subspaces per candidate in the hold test; 3 in the run that holds the
  counter at every pass and in the chat hold test.
- **The task measure is next-token loss on the prompt,** not accuracy on an answer. A first, rough count of
  right answers by pass count is in the Phase 5 note (added 2026-12-04).
- **One perturbation size and one seed** for the twins (1e-4, the frozen value). How the share of separated
  prompts depends on the size was not measured.
- **The class "chaotic" is the frozen rule's,** met here by a jump. No Lyapunov exponent was estimated.
- **The hold tests use a fit from the three trained passes** (class-mean directions and a probe from the full
  capture of Phase 3). The probe was not refitted on later passes; "read as a third pass" means the state falls
  on pass 3's side of that read-out.
- **Two checkpoints differ in more than the training pass counts.** The contrast between them is consistent
  with that difference and does not isolate it.
- The angular form of the classifier's statistics was not run.

## Open

1. What makes a prompt's twins come apart: answered on 2026-12-04, flipped expert choices (the bullet added
   to "Twin trajectories").
2. Whether a smaller perturbation separates fewer prompts, and whether the separated share keeps growing with
   prompt length.
3. Phase 5 (inducing a state that survives more passes): run on 2026-12-03 and 04, in the Phase 5 note. The
   loop block of Inkling 2 Mini fine-tuned with a randomised pass count no longer goes round.
