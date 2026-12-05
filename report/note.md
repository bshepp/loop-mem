# Inkling 2 Mini past its three passes: a round of three, a counter that steers it, and no private scratch space

Draft of 3 December 2026, brought up to date with the later runs on 5 December, for Brian Sheppard to edit and
send to Tim Li. Not sent. It is more than twice the two pages the brief asks for: what to cut is Brian's choice.
Code, configs, raw outputs and a log of every judgement call: `github.com/bshepp/loop-mem` (private at the time
of writing).

**The question.** Inkling 2 Mini runs its middle block three times with tied weights. Is the state after three
passes near a fixed point, and does the loop keep a memory of its own from pass to pass? Both were measured on
the official checkpoint in float32, and, out of distribution, at up to 33 passes, next to the variable-loop
research model. Numbers are measured unless marked [inferred] or [replicated]. Every pass count but three is
extrapolation for Inkling 2 Mini.

## 1. Stability

**In distribution, the three passes are three different steps.** The state moves by 48% of its length from pass
1 to 2 and by 100% from pass 2 to 3 (344,862 token positions). At the state the last pass reads, one pass as a
map of the whole sequence has a leading eigenvalue above 1 on all eight prompts examined (1.02 to 2.44; Figure
2). This is not an approach to a fixed point: the three passes are three different steps [inferred].

**Out of distribution, Inkling 2 Mini goes round the same three steps again** (Figure 1). On 220 prompts the
next-token loss with 3, 4, 5 and 6 passes is 2.370, 2.604, 2.585 and 2.407 nats. Run to 33 passes on 140 short
prompts, the loss is lowest at the multiple of three in all 11 rounds, and the sharp phase ends 0.11 nats worse
than at three passes. The state keeps stepping by 0.5 to 0.75 of its length, and 12% of it differs from one
round to the next.

**The research model keeps its output.** It saw one to five passes in training; its loss moves by 0.02 nats
between 3 and 33 passes. Its state does not reach a fixed point either: it keeps moving by 5% of its length a
pass. The two checkpoints differ in more than the pass counts they were trained with, so the comparison alone
does not say why; section 6 changes that one thing on one checkpoint.

**Trajectory classes** at 32 passes, by thresholds fixed on toy models before any run on Inkling (5,025
positions per checkpoint, each prompt run twice from states 1e-4 apart):

| | converged | cyclic | chaotic | drifting | unclassified |
|---|---|---|---|---|---|
| Inkling 2 Mini | 0.0% | 3.5% | 39.5% | 0.0% | 57.0% |
| Research model | 4.3% | 12.6% | 15.5% | 0.0% | 67.6% |

Two nearby runs either come together down to rounding or jump apart, to 12% of the state on Inkling 2 Mini and
5% on the research model, prompt by prompt. The fixed rule counts the jump as chaotic. The jump is a flipped choice of experts and nothing else:
a run made to use the other run's expert choices stays with it at every position of all 140 prompts, on both
checkpoints. The same hard choice is what keeps Inkling's round from closing: with every pass made to use the
experts of the pass three before, the state returns to within 0.03% and 86% of positions are cyclic. The two
runs' outputs stay close in any case: the same top token at 98.2% and 99.8% of positions at 33 passes. Which
experts a position uses is a fact about the float32 run: loaded in bfloat16, some core layer chooses other
experts at 97% of positions within the three shipped passes, and the top token is the same at 96.5%.

![Figure 1](figures/passes.png)

*Figure 1. Next-token loss, step size and trajectory classes against the number of passes. EXTRAPOLATION at
every count but 3 for Inkling 2 Mini and beyond 5 for the research model.*

## 2. What sets the phase: a causal result (extrapolation)

A linear read-out recovers the pass index from the state at 100% of held-out positions. On 35 held-out prompts,
pass 4 was made to read the third state with two directions of it (of 4,608) taken from the second state. It
then acted as a last pass at 100% of positions (20 random pairs of directions of the same variance: 6 to 9%),
the output moved three quarters of the way back to the three-pass output, and the run carried on exactly one
pass behind. One direction is enough; the outlier coordinate reported by Goodfire is a small part of it.

Holding those directions at every pass from the fourth to the twelfth stops the round: the steps fall to 0.11
of the state. The loss then rises by 0.23 nats and at 12 passes is above every phase of the unedited round;
three random pairs of directions held the same way leave the run as it was. So the round is not what keeps
this checkpoint from a plateau [inferred].

**The same directions set most of whether the model answers at once.** In the chat format with the thinking
effort at none, asked for the answer alone, the shipped model gives the right answer within five tokens on
53.9% of 358 questions with three passes and on 0% to 16.5% with 1, 2, 4, 6 or 10. Elsewhere it mostly writes
its working: a reply is 3 tokens long with three passes, 27 with two and 37 with one. Pass 4 handed the counter
content of a second state brings the direct right answer back (19% to 56% of 208 questions), and pass 3
handed that of a first state loses it (80% to 28%). The same edits in three matched random pairs of directions
leave both within 4 points.

## 3. Memory: the five predictions

| Prediction | What happened |
|---|---|
| 1. The state carries which pass it is | Confirmed, causally (section 2) |
| 2. Routing differs by pass | Confirmed: 36% to 49% of experts change between passes; forcing another pass's experts costs only 0.063 nats |
| 3. Intermediate results are carried on multi-step prompts | Partly supported: a two-hop question's bridge entity is decodable, more so each pass; pass 3 handed another question's message moves the answer 39% of the way to that question's (228 pairs; 17% for its depth-wise input); the bridge entity's subspace at the answer position carries 1.3%, above all 20 controls |
| 4. Storage at low-information positions | Refuted for punctuation and repeated tokens: they matter no more than random positions |
| 5. A latched scratch register | Not supported: none of 86 leading Jacobian directions and none of 12 candidate subspaces meets the four conditions against matched random controls; the pass counter's own directions fail three of the four |

The loop does carry content along its leading eigen-directions instead of rebuilding it: cleared at one
position, it is still missing after the next pass (1.2 times what was removed; matched random directions:
0.01). But the input layers write those directions and the output layers read them, so it is not a register the
loop keeps to itself [inferred]. Per unit of change these directions matter 2 to 3 times as much as random
ones; the first controls, matched in variance and not in the size of the edit, had put that at 23 to 35 times.

![Figure 2](figures/eigenvalues.png)

*Figure 2. Leading eigenvalues of one pass as a map of the whole sequence, at the two operating points inside
the shipped three passes (in distribution). Eight prompts of 7 to 14 tokens, six eigenvalues each.*

## 4. In distribution and extrapolation

In distribution: everything at three passes on Inkling 2 Mini (step sizes, eigenvalues, routing, positions, the
subspace tests, the pass read-out, the transplant, the two precisions), and one to five passes on the research
model. Extrapolation: every other pass count on Inkling 2 Mini, including Figure 1 away from three passes and
every test of section 2, and the research model past five passes. Induced, and not the shipped model at all:
section 6.

## 5. Methods

- **Models.** `thinkingmachines/Inkling-2-Mini` (revision `c9d0283`) and `thinkingmachines/TML-d24-varloop-research`
  (`91a57fe`): official weights, stock transformers, float32, one H200 GPU. A step-by-step driver of the loop
  reproduces the library's logits exactly on every prompt at every pass count used.
- **State.** The pair of block sums one pass hands the next (2 × 2,304 numbers per position), edited in the
  normalised form the next pass reads.
- **Prompts and measures.** A fixed, versioned set in seven categories; 2,467 prompts in distribution, 35 to
  220 elsewhere. The task measure is next-token loss on the prompt, which is what Figure 1 plots where the
  brief asks for accuracy. Right answers were counted in two small tests of the project's own: 358 questions
  in the chat format (sums, pointer chains, two-hop facts), with the reply started for the model, and 228
  pairs of two-hop prompts scored by the log-probability of the whole answer.
- **Controls.** Subspace edits are reported next to 20 random subspaces of the same dimension, matched in
  variance and, since a first run showed that this does not match the size of the edit, in size as well (3
  controls for the run that holds the counter and for the chat-format test). Ablations use a mean or another
  state, never zero.
- **Thresholds and predictions.** Thresholds were fitted on 38 toy models with known answers and frozen before
  any run on Inkling. Predictions were written down with a probability before each run: of 258 over the
  project, 196 held, 59 failed and 3 held in one half; of the 52 for the first runs past three passes, 42
  held. The phase notes in the repository name every failure.
- **Harness check.** The same code reproduces the published picture of Huginn-0125 on 1,827 prompts: a fixed
  point at 98.7% of positions and the published rate of tokens that do not settle (0.08% here, against 0.05 to
  0.14%) [replicated].

## 6. Induced: the loop block fine-tuned with a randomised pass count

Reported apart, because these models are not the shipped model. The 12 core layers of Inkling 2 Mini were
fine-tuned for 250 steps (rank-16 adapters on their attention projections, and their message gates and readers:
32 million parameters of 26 billion), on prompts no evaluation uses. Three arms differ only in the pass counts
drawn during training.

| Next-token loss with n passes (induced; outside an arm's trained counts, extrapolation) | 1 | 2 | 3 | 4 | 5 | 6 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| shipped | 3.46 | 3.26 | 2.89 | 3.13 | 3.08 | 2.94 | 2.98 | 3.00 |
| fine-tuned at 3 passes only (control) | 3.26 | 2.90 | 2.39 | 2.78 | 2.68 | 2.44 | 2.55 | 2.58 |
| fine-tuned with 1 to 6 passes | 2.59 | 2.50 | 2.49 | 2.50 | 2.51 | 2.52 | 2.56 | 2.59 |
| fine-tuned with 1 to 12 passes | 2.65 | 2.49 | 2.47 | 2.47 | 2.48 | 2.48 | 2.51 | 2.53 |

With the count randomised the round of three is gone, in two seeds, and stays gone far past the trained range;
the control keeps it. The fine-tuned model then resembles the research model: its state keeps moving by about
7% a pass under a flat output, and a probe no longer tells its second and third pass apart cleanly. In the
chat-format test of section 2 it gives the right answer at once with 2 to 10 passes (41% to 51%, and 59% with
three; second seed 39% to 54%), where the control and the shipped model do so with three only (57% and 54%).
Against the control the randomised count costs 0.09 nats at three passes after 250 steps. That is not a
settled price: with 750 steps on the same 1,681 prompts the control memorises them (loss with three passes
2.39, then 2.75) and the randomised arm does not (2.49, then 2.50), so the cost after longer training is not
measured. The levels are not comparable with the shipped model's (fine-tuning on prompts of these kinds
lowers the loss by itself); the shapes are. In toy models of
the same loop shape the same fine-tuning works, and a protected register or an explicit carry is taken up only
when trained from scratch with a randomised count. On Inkling too, a register of 16 to 64 coordinates and a
carry added by this fine-tuning were not taken up, either part of the fine-tune alone (the attention adapters,
or the message gates) removed the round, and the round also disappeared on a kind of prompt the fine-tune never
saw, at a cost of 0.08 nats at three passes.

**Limits.** Spectra on eight prompts of at most 14 tokens; the sweep and both tests of section 2 on prompts of
at most 128 tokens; one perturbation size for the twin runs; the two checkpoints differ in more than their
training pass counts; the fine-tune of section 6 is 250 steps on prompts of the same kinds as its evaluation;
the answer tests use one wording per kind of question; statements about expert choices are about the float32
run. Not in this note, and in the repository: the ten failed predictions of the runs at three passes, and the
first position, which matters 3 to 6 times as much as a random one for a reason that is not storage.
