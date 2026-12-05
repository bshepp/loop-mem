# Phase 5: what can be induced, on the toy models and on Inkling 2 Mini

The brief's Phase 5 asks whether a memory of its own, and a state that survives more passes, can be *induced*
in a looped model: by a protected register, by a randomised pass count, by an explicit carry. It asks for the
toy first. This note has both parts: the toy models, run on 2026-12-03 on the workstation at no cost, and then
the one mechanism the toys singled out, on Inkling 2 Mini, run from 2026-12-03 to 2026-12-05 (the last
sections, which carry their dates). Nothing was run on Huginn. Every claim is tagged `[measured]` or
`[inferred]`; the numbers in every table are `[measured]`. Audited against the run outputs on 2026-12-05
(`NOTES/decisions.md`, D133): the corrections are listed there.

**Induced results.** They show what the architecture can support, not what a shipped model does, and they are
kept apart from Phases 3 and 4 for that reason. Two sections on Inkling also give the shipped model and the
lab's research model at pass counts they were not trained with ("Right answers by number of passes" and
"Answers in the chat format"). Those rows are **extrapolation on unchanged checkpoints, not induced
results**; they are here because the fine-tuned arms are read against them.

## What the toy part rests on

The test bed is the Inkling-like toy (`msg`: every pass restarts from the prelude's output and reads the
previous pass's two block sums through a gate) on the pointer task: a table holding one cycle through 10 nodes,
then queries that ask for the node reached after 1 to 4 hops, with one lookup possible per pass. It is the one
toy of Phase 1 that behaves like Inkling 2 Mini: trained at a fixed count of 4 passes it is at 1.00 with 4
passes and at 0.27 to 0.52 with 3, 5 or 6. 64 residual dimensions, 2 core layers, about 160,000 parameters, 2 seeds per arm.

| Arm | What changes | How it is trained |
|---|---|---|
| `fixed`, `sampled` | nothing: the Phase 1 baselines | from scratch, 12,000 steps, at 4 passes / with 1 to 6 passes drawn at every step |
| `ftS-all`, `ftS-loop` | a randomised count, 1 to 6 | fine-tuning `fixed` for 6,000 steps at a third of the learning rate: the whole model / the loop block only |
| `ftS12-loop` | a randomised count, 1 to 12 | the same, loop block only |
| `reg4-fixed`, `reg8-fixed`, `reg16-fixed` | a protected register of 4, 8, 16 coordinates | from scratch at 4 passes |
| `reg8-sampled` | register of 8, randomised count | from scratch |
| `ftreg8-loop`, `ftreg8S-loop` | register of 8 added to `fixed` | fine-tuning, loop block only, at 4 passes / with 1 to 6 |
| `carry-fixed`, `carry-sampled` | an explicit gated carry between passes | from scratch, at 4 passes / with 1 to 6 |
| `ftcarryS-loop` | a carry added to `fixed`, randomised count | fine-tuning, loop block only |

The register is the last r residual coordinates, zeroed in the prelude's output and in what the coda reads, so
only the core layers write and read them. The carry is `S_k = g * S_(k-1) + (1 - g) * new` with a learned gate
per coordinate. "Loop block only" updates the core layers, the readers, the message gates and the carry gate,
and leaves the embeddings, the prelude, the coda and the unembedding as trained: the toy's version of the
brief's "LoRA on the loop block only". Code: `loopmem.toy.models`, `loopmem.runs.toy_phase5_train`,
`loopmem.runs.toy_phase5`; config `configs/phase5_toy_train.yaml`; tables `analysis/tables.md`; decisions D101
(design, predictions) and D102 (scores). Classification thresholds, the number of controls (20) and the "much
less" ratio are the frozen ones.

## In brief

- **A randomised pass count is what makes the state hold, and fine-tuning the loop block is enough to get
  it.** The fixed-count toy, fine-tuned with 1 to 6 passes, is right at every count from 4 to 6 (it was at
  0.27 to 0.50 at 5 and 6). Updating the whole model does no better than updating the loop block. `[measured]`
- **The horizon follows the range it was trained on.** Fine-tuned with 1 to 6 passes, accuracy falls after 6
  (0.53 to 0.66 at 64 passes). Fine-tuned with 1 to 12, it is perfect through 12 and 0.86 and 1.00 at 64.
  `[measured]`
- **At a fixed count, neither a register nor a carry does anything.** All six register toys and both carry
  toys trained at 4 passes are at 1.00 with 4 passes and with no other count, like the baseline (0.28 to 0.57
  from 3 to 32 passes). The loop writes into the
  register and does not depend on it; the carry gate stays where it started. `[measured]`
- **With a randomised count, both are taken up, from scratch.** The carry learns to hold: its gate keeps 63%
  to 71% of the state once the work is done, and accuracy is 0.99 or more through 16 passes (1.00 and 0.75 at 64;
  the baseline: 0.61). The register becomes a scratch subspace by the brief's four conditions, in both seeds:
  the only case in this project where that test is passed. `[measured]`
- **Added to a trained model by fine-tuning the loop, they are not taken up.** A register or a carry added to
  the fixed-count toy and fine-tuned with a randomised count gives what the randomised count alone gives.
  `[measured]`
- **No eigenvalue moves towards 1 inside a register; one does where a carry latches.** Inside the register the
  pass map's Jacobian has a leading modulus of 0.15 to 0.42, in every register arm. In the carry toy trained
  with a randomised count, the one arm that learns to hold, the same block of the Jacobian has a leading
  modulus of 1.00 and 0.99 (random blocks: 0.86 to 0.94). `[measured]` Corrected on 2026-12-05: this bullet
  said "no eigenvalue moves towards 1 ... in every arm", which is true of the register arms only.
- Of 12 predictions written before the toy runs, 9 held (D102). Over the whole note, 57 of 75 held; the 18
  that failed are listed in the next section.
- **On Inkling 2 Mini the same thing happens.** Its loop block fine-tuned for 250 steps with the pass count drawn
  from 1 to 6 no longer goes round its three passes: the loss is within 0.04 nats of its lowest from 2 to 6
  passes and 0.11 above it at 24. The same fine-tuning at 3 passes only keeps the round. The fine-tuned model
  then looks like the research model: a plateau in the output over a state that keeps moving by about 7% a
  pass. `[measured]` Of 16 predictions for those runs, 12 held (D107, D109).
- **In its chat format the shipped model gives the right answer at once far more often with three passes than
  with any other count; fine-tuned with a randomised count it does so from 2 to 10 passes** (added
  2026-12-05). Shipped: 53.9% of 358 questions with 3 passes, 0% to 16.5% with 1, 2, 4, 6 or 10; with another
  count it mostly writes its working, and the reply grows from 3 tokens to 27 and more. The fine-tune, 250
  steps on bare text: 41% to 51% from 2 to 10 passes and 59% with 3 (a second seed: 39% to 54%, and 55%).
  Given room it has the answer in 78% to 87% of replies from 1 to 6 passes, in 3 to 7 tokens (one seed).
  `[measured]`; extrapolation for the shipped model at every count but 3.
- **Three times as many steps on the same prompts make the control memorise them and leave the arm with a
  randomised count where it was** (added 2026-12-05): loss with 3 passes 2.39 then 2.75, against 2.49 then
  2.50. `[measured]` So what a randomised count costs after longer training is not measured: after 250 steps
  it was 0.09 nats with 3 passes against the control (0.08 on prompts of kinds never trained on).
- **On Inkling, as in the toys, a register or a carry added by fine-tuning is not taken up** (added
  2026-12-04). With a protected register of 16, 32 or 64 coordinates the loop writes it like any other
  coordinates and depends on it no more than on a matched random subspace; with an explicit carry the gate
  stays where it started. Either part of the fine-tune alone (the attention adapters, or the message readers
  and gates) removes the round. `[measured]` Of 14 more predictions, 13 held (those on the fine-tuned arms in
  D111 and D112, scored in D114, D117 and D119; the same entries also score runs of the Phase 4 note).

## Predictions that failed

Written with a probability before each run and scored after it (`NOTES/decisions.md`). 57 of 75 held.
`[measured]`

| Runs | Held | What was predicted and did not happen |
|---|---|---|
| Toys (D101, D102) | 9 of 12 | the toy fine-tuned with 1 to 12 passes at 0.9 or more at 64 passes in both seeds (0.86, 1.00); the same for the carry with a randomised count (1.00, 0.75); the same for a carry added to the trained toy (0.50, 0.56) |
| Inkling fine-tunes (D106 to D119) | 25 of 30 | a loss that is not flat past the trained range, twice (it is flat: 0.028 over 7 to 12 passes, 0.023 over 13 to 24); the arm with 1 to 12 passes worse with 3 passes than the arm with 1 to 6 (2.468 against 2.485: better); a probe that puts 90% of the later states at pass 3 (79% to 84%); the attention adapters alone within 0.05 nats from 3 to 6 passes (0.060 at 6) |
| Right answers, bare text (D122, D123) | 1 of 5 | the shipped model right more often with 3 passes than with 4 and with 5 (17.1 against 13.3 and 17.7); the arm with 1 to 6 passes within 5 points of its 3-pass share with 4, 5 and 6 (4 passes is 6.3 higher); a randomised count costing more than 5 points with 3 passes (28.5 against 29.7); one pass more than 10 points under three on pointer chains (0 and 0: the task is at chance) |
| Answers in the chat format (D126 to D130) | 18 of 21 | the shipped model with 6 passes within 10 points of 3 passes (11.5 against 53.9); the research model better on chains of 2 or more hops with 6 passes than with 2 (0 and 0); the arm with readers and gates only above 30% with 2 and with 4 passes (14.2 and 58.1) |
| 750 steps (D125, D131, D132) | 4 of 7 | the arm with a randomised count better with 3 passes after 750 steps than after 250 (2.502 against 2.485); its loss with 4, 5 and 6 passes within 0.05 of 3 passes (0.056 at 6); no overfitting in the control (2.869 against 2.648 on the curve prompts) |

## Accuracy by number of passes

Two seeds each, seed 0 / seed 1. Counts past the trained ones are extrapolation for the toy concerned.

| Arm | 3 | 4 | 5 | 6 | 8 | 12 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| `fixed` (4) | 0.32 / 0.52 | 1.00 / 1.00 | 0.27 / 0.43 | 0.32 / 0.50 | 0.32 / 0.49 | 0.34 / 0.47 | 0.36 / 0.52 | 0.34 / 0.50 | 0.79 / 0.51 |
| `sampled` (1 to 6) | 0.96 / 0.87 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.93 / 0.98 | 0.82 / 0.74 | 0.73 / 0.64 | 0.64 / 0.61 | 0.61 / 0.61 |
| `ftS-all` | 0.81 / 0.84 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.71 / 0.62 | 0.57 / 0.53 | 0.55 / 0.53 | 0.57 / 0.53 | 0.57 / 0.53 |
| `ftS-loop` | 0.81 / 0.77 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.75 / 0.96 | 0.57 / 0.78 | 0.56 / 0.72 | 0.57 / 0.67 | 0.58 / 0.66 |
| `ftS12-loop` (1 to 12) | 0.80 / 0.77 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.99 / 1.00 | 0.92 / 1.00 | 0.86 / 1.00 |
| `reg4-fixed` | 0.29 / 0.35 | 1.00 / 1.00 | 0.28 / 0.48 | 0.50 / 0.50 | 0.53 / 0.48 | 0.56 / 0.46 | 0.57 / 0.48 | 0.56 / 0.49 | 0.73 / 0.49 |
| `reg8-fixed` | 0.46 / 0.37 | 1.00 / 1.00 | 0.42 / 0.28 | 0.49 / 0.51 | 0.52 / 0.53 | 0.53 / 0.53 | 0.54 / 0.55 | 0.53 / 0.55 | 0.55 / 0.57 |
| `reg16-fixed` | 0.35 / 0.41 | 1.00 / 1.00 | 0.37 / 0.34 | 0.53 / 0.51 | 0.55 / 0.51 | 0.55 / 0.57 | 0.55 / 0.53 | 0.54 / 0.55 | 0.55 / 0.54 |
| `reg8-sampled` | 0.90 / 0.92 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.95 / 1.00 | 0.65 / 0.99 | 0.57 / 0.98 | 0.54 / 0.97 | 0.54 / 0.96 |
| `ftreg8-loop` | 0.32 / 0.51 | 1.00 / 1.00 | 0.28 / 0.38 | 0.36 / 0.50 | 0.36 / 0.50 | 0.38 / 0.49 | 0.39 / 0.63 | 0.38 / 0.49 | 0.83 / 0.58 |
| `ftreg8S-loop` | 0.80 / 0.84 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.94 / 0.87 | 0.78 / 0.70 | 0.72 / 0.66 | 0.68 / 0.65 | 0.67 / 0.64 |
| `carry-fixed` | 0.43 / 0.33 | 1.00 / 1.00 | 0.45 / 0.41 | 0.51 / 0.50 | 0.49 / 0.50 | 0.49 / 0.47 | 0.50 / 0.49 | 0.50 / 0.49 | 0.52 / 0.50 |
| `carry-sampled` | 0.97 / 0.92 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.99 | 1.00 / 0.92 | 1.00 / 0.75 |
| `ftcarryS-loop` | 0.83 / 0.77 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.96 / 0.90 | 0.67 / 0.59 | 0.53 / 0.56 | 0.48 / 0.57 | 0.50 / 0.56 |

At 1 to 3 passes every arm is below 1 because queries of more hops than passes cannot be answered.

## A randomised pass count (item 2 of the brief)

- Fine-tuning the fixed-count toy with 1 to 6 passes makes it right at 4, 5 and 6 passes in both seeds, with
  the whole model updated (1.00, 1.00, 0.999 to 1.00) or the loop block only (0.999 to 1.00). `[measured]`
- Beyond the range it decays, as the toy trained that way from scratch does: 0.62 to 0.96 at 8 passes, 0.53 to
  0.66 at 64. `[measured]`
- With the range doubled the horizon moves with it: 1.00 through 12 passes in both seeds, then 0.86 and 1.00
  at 64. One seed holds its answer at 64 passes while half its trajectories are cyclic with a step of 0.44 of
  the state: the answer survives a state that does not settle. `[measured]`
- The fixed-count toy's cycle of period 2 past its count shows as a clock that tells odd passes from even ones
  (0.83 and 0.73, chance 0.5). After fine-tuning with a randomised count it is weaker and not gone (0.58 to
  0.75); in the toys trained that way from scratch it is at 0.55 to 0.59. `[measured]`
- At 64 passes the toys with a randomised count are mostly converged by the frozen thresholds (25% to 100% of
  trajectories, 59% or more in all but three of the 16 toys), where the toys trained at a fixed count are 10%
  to 26% converged. A converged state is
  not a right answer: `sampled` is 87% to 99% converged at 64 passes and 0.61 accurate. `[measured]`

## A protected register (item 1)

The brief's three questions, for a register of 8 coordinates (16 of the state's 128):

| | Does the loop use it? Share of the state's variance (equal share 0.125) | Effect of clearing it between passes, against 20 matched random subspaces | Qualifies as a scratch subspace (all four conditions) | Accuracy at 4 passes | Jacobian inside it: leading modulus (controls) |
|---|---|---|---|---|---|
| `reg8-fixed` | 0.17 / 0.17 | 0.015 / 0.059; controls up to 0.14 / 0.12: not above them | no / no | 1.00 / 1.00 | 0.17 / 0.20 (0.14 to 0.23) |
| `reg8-sampled` | 0.27 / 0.20 | 0.62 / 0.58; controls up to 0.58 / 0.36: above every one, also with controls of matched edit size | **yes / yes** | 1.00 / 1.00 | 0.41 / 0.35 (0.13 to 0.28) |
| `ftreg8-loop` | 0.14 / 0.12 | 1.5e-8 / 0.007; controls up to 0.24 / 1.48 | no / no | 1.00 / 1.00 | 0.28 / 0.15 (0.15 to 0.34) |
| `ftreg8S-loop` | 0.14 / 0.12 | 0.19 / 0.003; controls up to 0.69 / 0.46 | no / no | 1.00 / 1.00 | 0.42 / 0.27 (0.14 to 0.33) |

- **The loop always writes it and seldom needs it.** Variance appears in the register in every arm (it is
  empty in the input by construction). Clearing it between passes changes the output less than clearing a
  matched random subspace in every arm but one. `[measured]` Clearing, here and on Inkling below, is
  replacement by the mean of that pass, never by zero.
- **With a randomised count from scratch it becomes a register in the brief's sense.** In both seeds of
  `reg8-sampled` all four conditions hold with the frozen ratio and 20 controls: not written by the input and
  not read by the output (by construction), written by the loop, and read by the next pass more than any
  control (accuracy at 4 passes falls from 1.00 to 0.90 when it is cleared before the last pass). `[measured]`
- **Accuracy at the fixed count does not improve:** it is 1.00 without a register. Past the trained range one
  seed of `reg8-sampled` holds (0.96 at 64 passes) and the other does not (0.54); the baseline is at 0.61 in
  both. Two seeds do not settle that. `[measured]`
- **The eigenvalues do not move towards 1 in the register arms.** The register's block of the one-position
  Jacobian has a leading modulus of 0.15 to 0.42 at the state the last pass reads, in every register arm (the
  carry arms are in the next section); where the register is used it is
  above that of every control (0.41 and 0.35 against at most 0.28 and 0.18) and still far from 1. As in Phase 1, content the loop carries does not sit
  at an eigenvalue of 1. `[measured]`
- With 16 coordinates at a fixed count the register holds a third or more of the state's variance and clearing
  it costs accuracy (0.92 and 0.85), but not more than clearing a matched random subspace: it is used as
  ordinary room. `[measured]`

## An explicit carry (item 3)

| | Gate at pass 2 | at pass 4 | at pass 8 and after | Share of coordinates held above 0.9 | Accuracy at 16 / 64 passes | Converged at 64 passes |
|---|---|---|---|---|---|---|
| `carry-fixed` | 0.19 / 0.12 | 0.17 / 0.10 | 0.16 / 0.09 | 0% / 1% | 0.50 / 0.49; 0.52 / 0.50 | 13% / 26% |
| `carry-sampled` | 0.25 / 0.32 | 0.63 / 0.62 | 0.63 / 0.71 | 58% / 57% | 1.00 / 0.99; 1.00 / 0.75 | 100% / 87% |
| `ftcarryS-loop` | 0.31 / 0.17 | 0.28 / 0.22 | 0.39 / 0.29 | 1% / 1% | 0.53 / 0.56; 0.50 / 0.56 | 69% / 63% |

The gate value is the mean share of the previous state that is kept; it starts at 0.12.

- **Trained at a fixed count, the gate is not used** and the toy is the baseline. `[measured]`
- **Trained with a randomised count, it latches.** The gate opens as the work gets done and then holds 57% to
  58% of the coordinates above 0.9, from pass 4 on in one seed and from pass 5 on in the other (43% at pass
  4). Stability at high n: 1.00 and 0.99 at 16 passes
  where the baseline is at 0.73 and 0.64, and 1.00 and 0.75 at 64 where the baseline is at 0.61.
  This is the largest effect of the phase. `[measured]`
- **Added to the trained toy, it does not latch** in 6,000 steps of loop-only fine-tuning: the gate opens to
  0.3 to 0.4 without holding any coordinate, and accuracy at depth is that of the randomised count alone.
  `[measured]`
- **The latch shows in the Jacobian** (added 2026-12-05 from `analysis/tables.md`; it was in the tables and
  not in this note). The block of the one-position Jacobian on the last 8 coordinates, the block tested as a
  register elsewhere, has a leading modulus of 1.00 and 0.99 in `carry-sampled`, with random blocks of the
  same size at 0.86 to 0.94. In `carry-fixed` it is 0.56 and 0.52, in `ftcarryS-loop` 0.51 and 0.65, and in
  the toys without a carry 0.15 to 0.34. `[measured]` So an explicit hold does put a modulus at 1, across the
  state and not in one subspace; content that a loop carries through its ordinary layers (the register here,
  the count in Phase 1) does not. `[inferred]`

## Inkling 2 Mini: the loop block fine-tuned with a randomised pass count (items 2 and 4)

**Induced results.** The models of this section are Inkling 2 Mini plus an adapter; none of them is the shipped
model, and for the shipped model every pass count but 3 remains extrapolation. In every table below the row
"shipped" at a count other than 3 is extrapolation; so is the control at every count but 3, and each other
arm at every count outside the range drawn in its training.

*What was done.* Trained, all inside the 12 core layers: low-rank adapters (rank 16) on the query, key, value
and output projections of the attention, and, directly, the 48 message readers and the 48 message gates: 31.8
million parameters of 26.4 billion. Everything else as shipped. Next-token loss, 250 steps of about 2,048
tokens, learning rate 1e-4, float32, gradient checkpointing (the weights take 98 of the GPU's 140 GiB), on 1,681
prompts of prompt set version 2 that no sweep or hold test uses, the two control categories left out. Three
arms that differ only in the pass counts drawn during training, and a second seed of the main one. Evaluation
on the 140 prompts of the Phase 4 sweep (none trained on), through the step-by-step driver, which gives the
library's logits exactly with each adapter. Code: `loopmem.hooks.inkling_lora`, `loopmem.runs.inkling_finetune`;
configs `configs/phase5_inkling_ft*.yaml`; decisions D103 to D119, and D122 to D132 for the sections added from
2026-12-04 on. Cost of everything on Inkling in this note: about $67 on rented H200s (about $41 for the runs to
the morning of 2026-12-04, about $3 for the bare-text answers, about $24 for the chat-format runs and the
750-step arms; `NOTES/compute.md`).

| Next-token loss with n passes | 1 | 2 | 3 | 4 | 5 | 6 | 9 | 12 | 18 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 3.459 | 3.259 | 2.892 | 3.125 | 3.081 | 2.944 | 2.970 | 2.980 | 2.999 | 2.999 |
| `ft3`: fine-tuned at 3 passes only (the control) | 3.255 | 2.896 | 2.393 | 2.778 | 2.682 | 2.441 | 2.505 | 2.546 | 2.577 | 2.580 |
| `ft16`: fine-tuned with 1 to 6 passes | 2.592 | 2.496 | 2.485 | 2.497 | 2.506 | 2.521 | 2.548 | 2.562 | 2.588 | 2.592 |
| `ft16`, second seed | 2.577 | 2.476 | 2.462 | 2.477 | 2.489 | 2.498 | 2.521 | 2.542 | 2.566 | 2.566 |
| `ft112`: fine-tuned with 1 to 12 passes | 2.654 | 2.489 | 2.468 | 2.471 | 2.476 | 2.483 | 2.496 | 2.505 | 2.515 | 2.529 |

| At 33 passes | shipped | `ft3` | `ft16` | `ft112` | research model |
|---|---|---|---|---|---|
| median relative step into pass 33 | 0.70 (0.50 to 0.75 round the cycle) | 0.45 | 0.067 | 0.065 | 0.053 |
| experts shared with the pass before | 0.66 to 0.73 | 0.77 | 0.96 | 0.96 | 0.96 |
| converged / cyclic / unclassified at 32 passes, % of stored positions | 0 / 3.6 / 96.4 | 0 / 0 / 100 | 1.3 / 3.4 / 95.3 | 0 / 4.9 / 95.1 | 4.3 / 11.8 / 83.9 |
| a probe on its own passes 1 to 3: accuracy | 1.00 | 1.00 | 0.89 | 0.85 | 0.99 |
| marker coordinate after passes 2, 3, 4 | +30.3, -4.2, +26.0 | +29.6, -3.2, +23.5 | +10.1, +5.9, +8.1 | +11.9, +10.1, +11.1 | +7.3, +4.9, +5.1 |

(The classes are from the positions the capture stores, without a twin run, so "chaotic" is not assigned.)

- **The round of three is a product of the fixed pass count.** With the count drawn from 1 to 6 the sawtooth
  of the shipped model becomes a smooth curve: lowest at 3 passes, within 0.04 nats of that from 2 to 6, 0.11
  above it at 24. The control, fine-tuned on the same prompts for the same steps at 3 passes only, keeps the
  round: 0.39 nats above its 3-pass loss at 4 passes, sharp again at 6, 9 and 12, still stepping by 0.45 of
  the state at pass 33. Phase 4 could only set two checkpoints side by side that differ in more than this;
  here one checkpoint is changed in one respect. `[measured]`
- **Two seeds agree** within 0.03 nats at every count from 1 to 24. `[measured]`
- **It holds far past the range it was trained on,** unlike the toy: trained with at most 6 passes it shows no
  round at 24 or at 33 (loss 2.593). With the range 1 to 12 the curve is flatter still (0.06 nats from 3 to 24
  passes). `[measured]`
- **Fine-tuned, Inkling looks like the research model.** The output plateaus; the state keeps moving by about
  7% of its length a pass and does not reach a fixed point by the frozen threshold; consecutive passes use the
  same experts; the marker coordinate no longer swings; and the probe that tells the shipped model's first
  three passes apart perfectly confuses passes 2 and 3 at 15% of positions. `[measured]`
- **What it costs at the shipped count:** against the control, 0.09 nats at 3 passes (0.075 with the wider
  range). It gains 0.28 at 4 passes and 0.66 at 1: one pass of the fine-tuned model (2.592) is better than two
  of the control (2.896). `[measured]`
- **The levels are not the shipped model's.** Fine-tuning on prompts of the same kinds as the evaluation
  prompts lowers the loss by 0.50 nats at 3 passes in the control. Only the shapes of the curves, and the arms
  against each other, carry the result. `[measured]`
- **It happens within 25 steps.** On the 35 curve prompts the gap between 4 and 3 passes falls from 0.23 to
  0.06 nats in 25 steps of `ft16` and is still 0.28 in the control. `[measured]`
- **The effect is not a matter of having learned the prompts** (added 2026-12-04). The two control categories
  were left out of the fine-tuning data, and on them the control arm changes nothing (shuffled tokens, loss with
  3 passes: shipped 6.220, `ft3` 6.222). There the round disappears all the same, and its price shows without
  the confound: loss with 1 to 6 passes 6.925, 6.755, 6.220, 6.416, 6.552, 6.296 shipped, and 6.328, 6.266,
  6.297, 6.324, 6.355, 6.390 after `ft16`: 0.077 nats worse at 3 passes, 0.60 better at 1. `[measured]`

### Which part of the fine-tune does the work (added 2026-12-04)

| Loss with n passes | 1 | 2 | 3 | 4 | 5 | 6 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| both (`ft16`) | 2.592 | 2.496 | 2.485 | 2.497 | 2.506 | 2.521 | 2.562 | 2.592 |
| message readers and gates only (28.4 million parameters) | 3.459 | 2.659 | 2.573 | 2.572 | 2.593 | 2.603 | 2.654 | 2.686 |
| attention adapters only (3.3 million) | 2.617 | 2.515 | 2.495 | 2.529 | 2.537 | 2.555 | 2.605 | 2.631 |

- Either alone removes the round. The cross-pass path alone does it most cleanly: no step at all from 3 to 4
  passes. It cannot touch the first pass, which reads no message, so its loss with 1 pass is the shipped model's
  to the last digit. The adapters alone do most of the adapting and most of what one pass gains. `[measured]`

### Twin runs on the fine-tuned model (added 2026-12-04)

| At 32 passes, with a twin 1e-4 away | converged | cyclic | chaotic | unclassified | prompts whose two runs stay together |
|---|---|---|---|---|---|
| shipped | 0.0% | 3.5% | 39.5% | 57.0% | 74 of 140 |
| `ft16` | 1.2% | 3.5% | 20.7% | 74.6% | 92 of 140 |
| research model | 4.3% | 12.6% | 15.5% | 67.6% | 101 of 140 |

- The fine-tuned model's nearby runs stay together more often than the shipped model's, and its classes lie
  between the shipped model's and the research model's. `[measured]` (What separates two runs is a flipped
  choice of experts: Phase 4 note, addition of 2026-12-04.)

### A protected register on Inkling (items 1 and 4; added 2026-12-04)

The last r of the 2,304 hidden coordinates, set to zero in what the core layers read from the input layers (the
embedding and the prelude's block sum) and in what the output layers read of the last state. Run through the
step-by-step driver in training and in evaluation (`loopmem.hooks.inkling_induce`); trained that way, the plain
model gets the library's gradients. Otherwise as `ft16`. The brief's three questions, on 35 evaluation prompts
(1,180 positions) at 3 passes, 20 random subspaces matched in dimension and in variance within the pass:

| | r = 16 | r = 32 | r = 64 | r = 32, at 3 passes only |
|---|---|---|---|---|
| loss with 3 passes: shipped weights with the register closed to the input and the output, nothing trained (shipped: 2.892) | 2.890 | 2.895 | 2.900 | 2.895 |
| loss with 3 passes after fine-tuning (without a register: 2.485; at 3 passes only: 2.393) | 2.489 | 2.489 | 2.507 | 2.393 |
| loss with 4 passes minus loss with 3 | 0.015 | 0.013 | 0.015 | 0.391 |
| does the loop use it: its share of the state's variance (an equal share) | 0.0071 (0.0069) | 0.0137 (0.0139) | 0.026 (0.028) | 0.014 (0.014) |
| clearing it in the state the last pass reads: KL from the unedited output (its 20 controls) | 0.0017 (0.0014 to 0.0018) | 0.0025 (0.0021 to 0.0029) | 0.0037 (0.0032 to 0.0039) | 0.0033 (0.0036 to 0.0044) |
| clearing it after the last pass | 0 | 0 | 0 | 0 |
| leading eigenvalue of the pass map's Jacobian inside it, at two points (inside controls) | 0.04, 0.07 (0.04 to 0.05) | 0.07, 0.08 (0.05 to 0.07) | 0.08, 0.10 (0.06 to 0.09) | 0.08, 0.11 (0.07 to 0.11) |

- **The loop writes the register like any other coordinates and depends on it no more.** Its share of the
  variance is the equal share, and clearing it between passes moves the output as much as clearing a matched
  random subspace (above all 20 controls in one of eight comparisons, by a hair). `[measured]`
- **Accuracy at the fixed count does not improve** (2.393 with and without), the randomised-count arms end
  0.004 to 0.022 nats above the arm without a register, and the eigenvalues inside the register are small and
  like those inside its controls. `[measured]`
- **Closing the last 16 to 64 coordinates to the input and the output changes the shipped model's loss by
  -0.002 to +0.007 nats at 3 passes** (2.890, 2.895 and 2.900 against 2.892). `[measured]` Corrected on
  2026-12-05: this bullet said "costs 0.003 to 0.008". This is the construction of the register (those
  coordinates set to zero where the input layers write and where the output layers read), not an ablation
  result, and no other set of coordinates was closed for comparison: it says these coordinates are cheap to
  give up, not that none is special.
- As in the toys, then: a register is taken up when it is there from the start of training with a randomised
  count, and not when it is added to a trained model. For Inkling only the second was tested; the first would
  mean training from scratch. `[inferred]` for what training from scratch would do.

### An explicit carry on Inkling (item 3; added 2026-12-04)

A learned gate on the state `[b2; b3]` (rank 64, 0.9 million parameters, starting at 0.12), trained with the
adapters and the gates of `ft16`. After 250 steps it keeps 0.137 to 0.140 of the previous state at every pass
from 2 to 12 (later passes were not recorded) and holds no coordinate above 0.9; the loss with 1 to 24 passes is within 0.025 nats of `ft16`'s (2.476 with 3
passes, 2.610 with 24). Not taken up, as in the toy's fine-tuned arm. `[measured]`

### Right answers by number of passes (added 2026-12-04)

Everything above is next-token loss on the prompt. Here the models write: 158 prompts with a known answer that
no fine-tune saw (52 sums, 58 two-hop facts, 48 pointer chains), 8 tokens written greedily after the bare
prompt, right if the text starts with the answer (`answers_*_v1`, D122, D123). Share right, %. The three
fine-tuned models are induced; every count a model was not trained with is extrapolation. `[measured]`

| Passes | 1 | 2 | 3 | 4 | 5 | 6 | 9 | 12 |
|---|---|---|---|---|---|---|---|---|
| shipped | 14.6 | 24.1 | 17.1 | 13.3 | 17.7 | 8.9 | 12.7 | 12.0 |
| fine-tuned at 3 only (control) | 18.4 | 29.1 | 29.7 | 12.7 | 26.6 | 32.9 | 29.1 | 30.4 |
| fine-tuned with 1 to 6 | 20.9 | 19.6 | 28.5 | 34.8 | 32.9 | 28.5 | 33.5 | 31.0 |
| fine-tuned with 1 to 12 | 19.6 | 32.3 | 28.5 | 26.6 | 24.7 | 24.7 | 24.7 | 22.8 |
| research model | 17.7 | 18.4 | 22.2 | 23.4 | 25.9 | 23.4 | 23.4 | 24.7 |

- **At three passes a randomised count costs no answers that this test can see:** 28.5% and 28.5% against the
  control's 29.7%; 15 prompts are right in the control only, 13 in `ft16` only. `[measured]`
- **The round of three shows in the control's answers** (29.7% at 3 passes, 12.7% at 4, 32.9% at 6) **and not
  in the models with a randomised count** (`ft16`: 28.5% to 34.8% from 3 to 12 passes). `[measured]`
- **One pass gives fewer right answers than three in all three models that take any count:** 20.9 against 28.5,
  19.6 against 28.5, 17.7 against 22.2. Two passes are lower in two of them and higher in one. `[measured]`
- **The shipped model is not more often right with three passes than with two** (17.1 against 24.1). With three
  passes it tends to write a colon first; with leading punctuation skipped (a rule written after seeing the
  outputs) it is 24.1 against 25.9. No other cell of the table moves by more than 6 points under that rule, and the three
  statements above hold under it too. `[measured]`
- **Limits of this test.** Text continued after a bare prompt, without the chat format, so the models often
  write a quiz layout; 158 prompts, so a cell is good to about 3.5 points; the pointer task is at chance for
  every model (8 nodes), which leaves 110 prompts that say something. One prediction of five held (D123).

### Answers in the chat format (added 2026-12-05)

The test above continues bare text. Here each question is a user's message in the model's own chat format, asks
for the answer alone, and the reply is started for the model as plain text with the thinking effort at none
(`loopmem.runs.inkling_answers`, `format: chat`; D126 to D132). 358 questions that no fine-tune saw: 100 new
sums, 200 new pointer chains (50 each of 1 to 4 hops), 58 two-hop facts. The fine-tunes were made on bare text
and never saw a chat. Induced results for every fine-tuned model; extrapolation at every count a model was not
trained with. `[measured]`

**Right at once** (5 tokens written; the reply contains the answer), % of 358:

| Passes | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|
| shipped | 7.5 | 0.0 | 53.9 | 16.5 | 11.5 | 4.7 |
| control: fine-tuned at 3 only | 4.2 | 20.7 | 57.3 | 16.5 | 34.6 | 10.6 |
| fine-tuned with 1 to 6 | 10.6 | 47.5 | 59.2 | 50.8 | 45.3 | 41.3 |
| the same, second seed | 10.3 | 39.1 | 54.7 | 54.2 | 47.8 | 46.4 |
| fine-tuned with 1 to 12 | 10.1 | 51.4 | 65.9 | 52.8 | 53.1 | 47.2 |
| 1 to 6, message readers and gates only | 7.5 | 14.2 | 55.0 | 58.1 | 42.7 | 41.3 |
| 1 to 6, attention adapters only | 11.7 | 48.9 | 61.2 | 57.3 | 45.3 | 45.3 |
| research model | 4.7 | 9.5 | 15.4 | 14.5 | 15.9 | 16.5 |

With 3 passes, by kind (shipped, control, 1 to 6): sums 85, 83, 81; chains of one hop 90, 100, 96; chains of
two to four hops 18, 15, 24, where chance is 12 to 17 (the chains have 6 to 8 nodes); two-hop facts 62, 86, 81.
"Right at once" counts any reply whose five tokens contain the answer, so a reply such as "79796? Let me"
counts; the share of replies that are the answer and nothing else is lower. In both tables the rows "shipped"
and "research model" are unchanged checkpoints (extrapolation outside their trained counts), and the others
are induced.

**With room to write** (40 tokens, decoded with the library's cache; sums and two-hop facts, 158 questions):

| | Passes | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|---|
| shipped | the reply contains the answer, % | 28.5 | 31.0 | 91.1 | 35.4 | 76.6 | |
| | two-hop replies that name the bridge country, % | 91.4 | 89.7 | 8.6 | 69.0 | 56.9 | |
| | mean tokens in a reply (all 358, capped at 40) | 37.0 | 27.1 | 3.1 | 17.7 | 9.1 | |
| fine-tuned with 1 to 6 | the reply contains the answer, % | 80.4 | 77.8 | 86.7 | 82.9 | 79.7 | |
| | two-hop replies that name the bridge country, % | 55.2 | 43.1 | 12.1 | 10.3 | 20.7 | |
| | mean tokens in a reply | 6.7 | 4.1 | 4.6 | 4.1 | 2.7 | |
| research model | the reply contains the answer, % | 89.9 | 70.3 | 70.9 | 68.4 | 71.5 | 75.9 |
| | two-hop replies that name the bridge country, % | 44.8 | 32.8 | 19.0 | 34.5 | 32.8 | 24.1 |
| | mean tokens in a reply | 13.6 | 12.5 | 18.9 | 10.6 | 11.9 | 10.0 |

- **The shipped model gives the right answer at once far more often with three passes than with any other
  count** (53.9% against 0% to 16.5%). Elsewhere it mostly restates the question, writes a first step, or
  writes text of the kind a thinking message holds. The reply grows from 3
  tokens to 27 with two passes and 37 with one. Sums fail outright with 1, 2 and 4 passes and come back with 6
  (82%, the sum restated first). For this checkpoint the pass count is not a dial: fewer passes cost more
  tokens. `[measured]`
- **With three passes the reply to a two-hop question seldom names the middle step; with one or two it
  does.** "Euro" with three passes; "Munich is located in Germany, which uses the euro." with one. The
  bridge country is in 9% of replies with three passes and in 91% and 90% with one and two. The answer is in
  78% and 85% of the two-hop replies with one and two passes (in 74% and 87% of those that name the country).
  `[measured]` Corrected on 2026-12-05: the last figures were given as shares "of those" and are shares of all
  two-hop replies. That the step is then made between passes and not on the page is `[inferred]`, from this
  and from the transplant of the Phase 3 note. The Phase 4 note has the causal half: the pass counter sets
  most of whether the answer comes at once.
- **Fine-tuned with a randomised count, the model answers at once at other counts:** 41% to 51% from 2 to 10
  passes and 59% with 3; in the second seed 39% to 54%, and 55% with 3. Given room it has the answer in 78% to
  87% of replies from 1 to 6 passes, in 3 to 7 tokens (first seed; the second was not run with room). It was
  fine-tuned for 250 steps on bare text. With 3 passes it is right at once about as often as the control and
  the shipped model (59.2 and 54.7 in the two seeds, against 57.3 and 53.9). `[measured]` Corrected on
  2026-12-05: "41% to 51% ... in two seeds" gave the first seed's range for both.
- **Either part of the fine-tune alone gives the direct answer beyond three passes; with two passes the
  attention adapters do (48.9%) and the path between passes alone does not (14.2%).** `[measured]`
- **The research model does not answer at once in this set-up** at any count (it opens with "We need answer
  number only"); given room it has the answer in about 70% of replies from 2 to 10 passes. No model follows a
  pointer chain of two or more hops without writing. `[measured]`
- **Limits.** One wording per kind of question; 50 chains per number of hops; "the reply contains the answer"
  can credit a reply that also names a wrong answer; the reply is started for the model, which is not how the
  chat format is normally used. 18 of 21 predictions for these runs held (D127, D130).

### Three times as many steps (added 2026-12-05)

Brian asked for the fine-tune again with three times as many steps. Both arms, since what a randomised count
costs is a difference between them (`inkling_ft16_s750_v1`, `inkling_ft3_s750_v1`; D125, D131, D132). The
training prompts are the same 1,681, so 750 steps go over them about six times. Next-token loss on the 140
sweep prompts: `[measured]`

| Passes (induced; for the control every count but 3 is extrapolation, for the other arm 12 and 24) | 1 | 2 | 3 | 4 | 5 | 6 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| control, 250 steps | 3.255 | 2.896 | 2.393 | 2.778 | 2.682 | 2.441 | 2.546 | 2.580 |
| control, 750 steps | 3.260 | 2.878 | 2.752 | 3.123 | 2.822 | 2.708 | 2.822 | 2.836 |
| 1 to 6 passes, 250 steps | 2.592 | 2.496 | 2.485 | 2.497 | 2.506 | 2.521 | 2.562 | 2.592 |
| 1 to 6 passes, 750 steps | 2.564 | 2.501 | 2.502 | 2.520 | 2.546 | 2.558 | 2.584 | 2.587 |

Loss with 3 passes by kind of prompt (shipped model: 3.010 on prose, 1.596 on code, 6.220 on shuffled tokens):

| Kind | Control, 250 | Control, 750 | 1 to 6 passes, 250 | 1 to 6 passes, 750 |
|---|---|---|---|---|
| prose | 2.759 | 3.437 | 2.801 | 2.951 |
| code | 1.239 | 1.594 | 1.290 | 1.350 |
| shuffled tokens (never trained on) | 6.222 | 6.810 | 6.297 | 6.452 |
| sums, pointer chains, two-hop facts (position-weighted) | 0.825 | 0.743 | 1.053 | 0.750 |

- **The control memorises its prompts and gets worse on others.** Its training loss falls to 0.87 (mean of the
  last 100 steps), and its loss
  on the evaluation prompts rises from step 125 on: 2.39 after the 250-step run, 2.75 after this one. On prose
  and on shuffled tokens it ends worse than the shipped model. `[measured]`
- **The arm with a randomised count does not** (training loss 1.32; 2.485, then 2.502). From 250 to 750 steps
  it loses a quarter as much on running text as the control does (prose: 0.15 against 0.68 nats; shuffled
  tokens: 0.16 against 0.59), and on prose it stays better than the shipped model (2.951 against 3.010).
  `[measured]` So drawing the pass count at random protects this
  fine-tune against memorising, on one seed and one data set. `[inferred]`
- **This run does not say what a randomised count costs after longer training.** The difference with 3 passes
  changed sign (0.09, then -0.25) because the control broke. A clean answer needs more training text, not more
  steps on this text.
- In the chat format the 750-step arm with a randomised count is no better than the 250-step one (right at once
  with 2, 3, 4, 6 passes: 39.7, 52.8, 53.1, 42.2%), and its sums fell from 81% to 55% with 3 passes. The control
  with 750 steps writes replies of 18 tokens with 3 passes, where the shipped model writes 3. `[measured]`
- 4 of 7 predictions held; the three that failed are in the table near the top of this note. I had expected
  more steps to improve the arm with a randomised count and to leave the control sound; neither happened.

## Limits

- **On Inkling: 250 steps, two seeds of the main arm and one of the others.** The one longer fine-tune, 750
  steps on the same 1,681 prompts, made the control memorise them, so it does not say what a randomised count
  costs after longer training; that needs more text. What a lower rank or other text would do is not known.
  The training prompts are of the same kinds as most evaluation
  prompts; the two control categories, which were not trained on, show the same effect. "Not taken up" for the
  register and the carry is a statement about 250 steps of loop-only fine-tuning.
- **The toys: one task, one architecture, two seeds.** The parity and addition toys do not break at any count and the
  Huginn-like toy with a randomised count already holds at 64 passes, so there was nothing to induce there.
  Where two seeds disagree (`reg8-sampled`, `carry-sampled` and `ftS12-loop` at 64 passes) the note gives both
  and draws no conclusion from the mean.
- **The fine-tuned arms had half the steps of the from-scratch arms.** "Not taken up by fine-tuning" is a
  statement about 6,000 steps at a learning rate of 3e-4.
- **The register test's first and fourth conditions hold by construction** for any protected register. The
  conditions that carry information are the second and the third.
- **Accuracy is the task's own measure in the toy part,** unlike Phase 4 on the real models. On Inkling the
  two answer tests are small (158 and 358 questions), with one wording per kind of question, and in the chat
  format the reply is started for the model.
- The Jacobian is the one-position map at query positions of 8 prompts; its block inside the register is a
  compression, not a set of the Jacobian's own eigenvalues.
