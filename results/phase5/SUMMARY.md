# Phase 5: what can be induced, on the toy models and on Inkling 2 Mini

The brief's Phase 5 asks whether a memory of its own, and a state that survives more passes, can be *induced*
in a looped model: by a protected register, by a randomised pass count, by an explicit carry. It asks for the
toy first. This note has both parts, both run on 2026-12-03: the toy models, on the workstation at no cost, and
then the one mechanism the toys singled out, on Inkling 2 Mini (the last sections). Nothing was run on Huginn.
Every claim is tagged `[measured]` or `[inferred]`.

**Induced results.** They show what the architecture can support, not what a shipped model does, and they are
kept apart from Phases 3 and 4 for that reason.

## What the toy part rests on

The test bed is the Inkling-like toy (`msg`: every pass restarts from the prelude's output and reads the
previous pass's two block sums through a gate) on the pointer task: a table holding one cycle through 10 nodes,
then queries that ask for the node reached after 1 to 4 hops, with one lookup possible per pass. It is the one
toy of Phase 1 that behaves like Inkling 2 Mini: trained at a fixed count of 4 passes it is right at 4 and
nowhere else. 64 residual dimensions, 2 core layers, about 160,000 parameters, 2 seeds per arm.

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
  toys trained at 4 passes are right at 4 and nowhere else, like the baseline. The loop writes into the
  register and does not depend on it; the carry gate stays where it started. `[measured]`
- **With a randomised count, both are taken up, from scratch.** The carry learns to hold: its gate keeps 63%
  to 71% of the state once the work is done, and accuracy is 0.99 or more through 16 passes (1.00 and 0.75 at 64;
  the baseline: 0.61). The register becomes a scratch subspace by the brief's four conditions, in both seeds:
  the only case in this project where that test is passed. `[measured]`
- **Added to a trained model by fine-tuning the loop, they are not taken up.** A register or a carry added to
  the fixed-count toy and fine-tuned with a randomised count gives what the randomised count alone gives.
  `[measured]`
- **No eigenvalue moves towards 1.** Inside the register the pass map's Jacobian has a leading modulus of 0.15
  to 0.42, in every arm. `[measured]`
- Of 12 predictions written before the toy runs, 9 held (D102).
- **On Inkling 2 Mini the same thing happens.** Its loop block fine-tuned for 250 steps with the pass count drawn
  from 1 to 6 no longer goes round its three passes: the loss is within 0.04 nats of its lowest from 2 to 6
  passes and 0.11 above it at 24. The same fine-tuning at 3 passes only keeps the round. The fine-tuned model
  then looks like the research model: a plateau in the output over a state that keeps moving by about 7% a
  pass. `[measured]` Of 16 predictions for those runs, 12 held (D107, D109).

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
- At 64 passes the toys with a randomised count are mostly converged by the frozen thresholds (31% to 100% of
  trajectories, above 59% in all but two of the toys), where the toys trained at a fixed count are 10% to 26% converged. A converged state is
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
  matched random subspace in every arm but one. `[measured]`
- **With a randomised count from scratch it becomes a register in the brief's sense.** In both seeds of
  `reg8-sampled` all four conditions hold with the frozen ratio and 20 controls: not written by the input and
  not read by the output (by construction), written by the loop, and read by the next pass more than any
  control (accuracy at 4 passes falls from 1.00 to 0.90 when it is cleared before the last pass). `[measured]`
- **Accuracy at the fixed count does not improve:** it is 1.00 without a register. Past the trained range one
  seed of `reg8-sampled` holds (0.96 at 64 passes) and the other does not (0.54); the baseline is at 0.61 in
  both. Two seeds do not settle that. `[measured]`
- **The eigenvalues do not move towards 1.** The register's block of the one-position Jacobian has a leading
  modulus of 0.15 to 0.42 at the state the last pass reads, in every arm; where the register is used it is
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
- **Trained with a randomised count, it latches.** The gate opens as the work gets done and then holds more
  than half of the coordinates above 0.9 at every later pass. Stability at high n: 1.00 and 0.99 at 16 passes
  where the baseline is at 0.73 and 0.64, and 1.00 and 0.75 at 64 where the baseline is at 0.61.
  This is the largest effect of the phase. `[measured]`
- **Added to the trained toy, it does not latch** in 6,000 steps of loop-only fine-tuning: the gate opens to
  0.3 to 0.4 without holding any coordinate, and accuracy at depth is that of the randomised count alone.
  `[measured]`

## Inkling 2 Mini: the loop block fine-tuned with a randomised pass count (items 2 and 4)

**Induced results.** The models of this section are Inkling 2 Mini plus an adapter; none of them is the shipped
model, and for the shipped model every pass count but 3 remains extrapolation.

*What was done.* Trained, all inside the 12 core layers: low-rank adapters (rank 16) on the query, key, value
and output projections of the attention, and, directly, the 48 message readers and the 48 message gates: 31.8
million parameters of 26.4 billion. Everything else as shipped. Next-token loss, 250 steps of about 2,048
tokens, learning rate 1e-4, float32, gradient checkpointing (the weights take 98 of the GPU's 140 GiB), on 1,681
prompts of prompt set version 2 that no sweep or hold test uses, the two control categories left out. Three
arms that differ only in the pass counts drawn during training, and a second seed of the main one. Evaluation
on the 140 prompts of the Phase 4 sweep (none trained on), through the step-by-step driver, which gives the
library's logits exactly with each adapter. Code: `loopmem.hooks.inkling_lora`, `loopmem.runs.inkling_finetune`;
configs `configs/phase5_inkling_ft*.yaml`; decisions D103 to D109. Cost: about $15.64 on rented H200s.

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
- **It happens within 25 steps.** On the 35 curve prompts the gap between 4 and 3 passes falls from 0.24 to
  0.06 nats in 25 steps of `ft16` and is still 0.28 in the control. `[measured]`
- **Not run on Inkling:** the register hook of the brief's item 4 and an explicit carry. In the toy neither
  was taken up when added to a trained model by fine-tuning its loop. `[inferred]` for Inkling.

## Limits

- **On Inkling: 250 steps, two seeds of the main arm and one of the others,** and training prompts of the same
  kinds as the evaluation prompts. What a longer fine-tune, a lower rank or other text would do is not known.
  No twin run was made on the fine-tuned models.
- **The toys: one task, one architecture, two seeds.** The parity and addition toys do not break at any count and the
  Huginn-like toy with a randomised count already holds at 64 passes, so there was nothing to induce there.
  Where two seeds disagree (`reg8-sampled`, `carry-sampled` and `ftS12-loop` at 64 passes) the note gives both
  and draws no conclusion from the mean.
- **The fine-tuned arms had half the steps of the from-scratch arms.** "Not taken up by fine-tuning" is a
  statement about 6,000 steps at a learning rate of 3e-4.
- **The register test's first and fourth conditions hold by construction** for any protected register. The
  conditions that carry information are the second and the third.
- **Accuracy is the task's own measure here,** unlike Phase 4 on the real models.
- The Jacobian is the one-position map at query positions of 8 prompts; its block inside the register is a
  compression, not a set of the Jacobian's own eigenvalues.
