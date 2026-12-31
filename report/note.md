# Inkling 2 Mini past its three passes: a round of three, a counter that steers it, and no private scratch space

Draft for Brian Sheppard to edit and send to Tim Li. Not sent. Code: `github.com/bshepp/loop-mem`.

**The question.** Inkling 2 Mini runs its middle block three times with tied weights. Is the state after three
passes near a fixed point, and does the loop keep a memory of its own from pass to pass? Both were measured on
the official checkpoint in float32, at up to 33 passes, next to the variable-loop research model. Numbers are
measured unless marked [inferred] or [replicated].

**In distribution and extrapolation.** In distribution: everything at three passes on Inkling 2 Mini, and one
to five passes on the research model. Extrapolation: every other pass count, which for Inkling 2 Mini includes
Figure 1 away from three passes and every test of section 2. Induced, and not the shipped model: section 4.

## 1. Stability

**The three shipped passes are three different steps.** The state moves by 48% of its length from pass 1 to 2
and by 100% from pass 2 to 3 (344,862 token positions). At the state the last pass reads, one pass as a map of
the whole sequence has a leading eigenvalue above 1 on all eight prompts examined (1.02 to 2.44; Figure 2).
This is not an approach to a fixed point [inferred].

**Past three passes, Inkling 2 Mini goes round the same three steps again** (Figure 1). Run to 33 passes on 140
short prompts, the loss is lowest at the multiple of three in all 11 rounds. The research model saw one to five
passes in training and keeps its output: its loss moves by 0.02 nats between 3 and 33 passes. Its state keeps
moving by 5% of its length a pass, so it does not reach a fixed point either. On some prompts two runs from
states 1e-4 apart jump apart, which the classifier counts as chaotic (Figure 1). The jump is a flipped choice of
experts and nothing else, and the outputs stay close.

![Figure 1](figures/passes.png)

*Figure 1. Extrapolation at every count but 3 (Inkling 2 Mini) and beyond 5 (research model).*

## 2. What sets the phase: a causal result (extrapolation)

A linear read-out recovers the pass index from the state at 100% of held-out positions. On 35 held-out prompts,
pass 4 was made to read the third state with two of its 4,608 directions taken from the second state. It then
acted as a last pass at 100% of positions (20 random pairs of directions of the same variance: 6 to 9%).

**The same directions set most of whether the model answers at once.** In the chat format with the thinking
effort at none, asked for the answer alone, the shipped model gives the right answer within five tokens on
53.9% of 358 questions with three passes and on 0% to 16.5% with 1, 2, 4, 6 or 10. Elsewhere it mostly writes
its working. Pass 4 handed the counter content of a second state brings the direct right answer back (19% to
56% of 208 questions; matched random directions: within 4 points).

## 3. Memory: the five predictions

| Prediction | What happened |
|---|---|
| 1. The state carries which pass it is | Confirmed, causally (section 2) |
| 2. Routing differs by pass | Confirmed: 36% to 49% of experts change between passes; forcing another pass's experts costs only 0.063 nats |
| 3. Intermediate results are carried | Partly supported on two-hop questions: pass 3 handed another question's message moves the answer 39% of the way to that question's (228 pairs) |
| 4. Storage at low-information positions | Refuted: punctuation and repeated tokens matter no more than random ones |
| 5. A latched scratch register | Not supported: none of 86 leading Jacobian directions and none of 12 candidate subspaces meets the four conditions |

The loop does carry content along its leading eigen-directions. The input layers write those directions and the
output layers read them, so it is not a register the loop keeps to itself [inferred].

![Figure 2](figures/eigenvalues.png)

*Figure 2. In distribution. Eight prompts of 7 to 14 tokens, six eigenvalues each.*

## 4. Induced: fine-tuning with a randomised pass count

Not the shipped model. The loop block was fine-tuned for 250 steps (32 million parameters of 26 billion) on
prompts no evaluation uses. With the pass count drawn from 1 to 6 the round of three is gone, in two seeds. In
the chat format the fine-tuned model gives the right answer at once with 2 to 10 passes (first seed: 41% to
51%, and 59% with three). A control fine-tuned at three passes only keeps the round. Against it the randomised
count costs 0.09 nats at three passes after 250 steps. The cost after longer training is not measured.

## 5. Methods and limits

- **Models.** `thinkingmachines/Inkling-2-Mini` (revision `c9d0283`) and
  `thinkingmachines/TML-d24-varloop-research` (`91a57fe`): official weights, stock transformers, float32, one
  H200 GPU. A step-by-step driver of the loop reproduces the library's logits exactly.
- **Measures and controls.** State: the pair of block sums one pass hands the next. Task measure: next-token
  loss on a fixed prompt set (2,467 prompts in distribution, 35 to 220 elsewhere), where the brief asks for
  accuracy. Subspace edits sit next to matched random ones; ablations use a mean or another state, never zero.
- **Thresholds and predictions.** Thresholds were frozen on 38 toy models with known answers before any run on
  Inkling. Of 258 predictions written down before their runs, 196 held, 59 failed and 3 held in one half.
- **Harness check.** The same code reproduces the published picture of Huginn-0125 on 1,827 prompts: a fixed
  point at 98.7% of positions, and 0.08% of tokens that do not settle (published: 0.05 to 0.14%) [replicated].

**Limits.** Spectra on eight prompts of at most 14 tokens; the sweep and the counter tests on prompts of at
most 128 tokens; the two checkpoints differ in more than their training pass counts; one wording per kind of
question in the answer tests. What is left out here, and every failed prediction, is in the repository's phase
notes.
