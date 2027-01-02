# Proposal: after the brief

Status: **approved by Brian on 2027-01-01, with a cap of $58 for tranche 1** (`decisions.md`, D139). Tranches 2
and 3 each need their own go. Written 2027-01-01, after Brian said he wants two things: to go on evaluating
Inkling 2 Mini, on more lines than stability and memory, and to go on with looped models that develop memory.
(The file keeps the word "proposal" in its name, as `plan_revision_proposal.md` does.) `LOOPMEM.md` stays as written. Its ground rules (section 4) govern
everything here, including the ASK before any cloud spend and before any fine-tuning run. Predictions are
written down with a probability before each run, as before.

## 1. Where the two meet

The chat-format test of Phase 5 was an evaluation of the model, and it gave the memory work its best measure:
how often the right answer comes at once, by pass count. It also showed where the two lines touch. With three
passes the shipped model takes the middle step of a two-hop question between passes and does not write it: the
bridge country is in 9% of replies, against 91% and 90% with one and two passes (Phase 5 note). What a loop
holds between passes is what does not reach the page.

Both lines are short of the same thing. The answer tests are small (158 and 358 questions, one wording per kind
of question), and no model follows a synthetic chain of two or more hops without writing, so there is no
measure yet of how many steps a pass is worth.

## 2. The plan

**Step 1. Bring the prior-art survey up to date.** `research_notes/inkling_post_release_survey.md` is dated
2026-11-24. What has been published on the two checkpoints since, which other looped models are open, and
whether the lab has said what its N-hop lookup test is. No cloud cost. If someone has already run a step below,
the plan changes and does not repeat it (brief, section 3).

**Step 2. A wider answer test, for both lines.** About 1,000 questions that no fine-tune saw: sums by number of
carries, chains of facts of one to four hops, several wordings of each. Four models answer at once and with
room to write, at 1, 2, 3, 4, 6 and 10 passes: shipped, research, the fine-tune with 1 to 6 passes, and its
control. Scored: right at once, how many steps are taken at once, and whether the middle steps are written.
This is the measure Phase 5 lacked, steps at once per pass, and the base line for everything after. About $25.

**Line A: the model on another line. What does the loop keep off the page?**

- A1. When the answer comes at once, can the middle step be read from what pass 2 hands pass 3? A linear probe
  on the chat-format questions, and the transplant of Phase 3 repeated there.
- A2. When the model writes its working, does the answer follow the page? Start the reply with the middle step
  changed and see whether the answer follows it. On the research model at one to five passes and on Inkling 2
  Mini at three passes with thinking on (both in distribution); on Inkling 2 Mini at one and two passes
  (extrapolation).
- A3. The same two tests on a fine-tune with a randomised count (induced), which answers at once from 2 to 10
  passes: does training for more passes move more of the work off the page?

A1 and A2 about $15. The survey of 2026-11-24 records the lab as saying it saw no meaningful reduction in
monitorability at this scale, from behavioural tests on the research model (to be rechecked in Step 1). These
tests ask the same question with interventions.

**Line B: memory.**

- B1. The memory tests of Phase 3 on the research model, at one to five passes (in distribution). Phase 3 ran
  them on Inkling 2 Mini only; the research model was used for the sweeps, the twin runs and the answer tests.
  It is the checkpoint of this design that was trained with a varying count, which is what the toys say memory
  needs. Huginn, also trained with a sampled count, recomputes and does not store, so this can go either way.
  Capture, message necessity, spectra with eigenvectors, the four-condition test with clear, swap and latch,
  and the transplant. About $15.
- B2. Fine-tune the loop block of Inkling 2 Mini again, on fresh text large enough that no prompt repeats (some
  27,000 prompts for 2,000 steps at the batch size used before). (a) A randomised count against the control at
  3 passes, 2,000 steps each: what a randomised count costs after longer training, the item Phase 5 left open.
  (b) The randomised arm with the step tasks of Step 2 in its training mix, then with a register, then with a
  carry, 1,000 steps each: is either taken up when the task needs more steps than one pass gives? About $85
  with its evaluations.
- B3. A small looped language model from scratch (10 to 30 million parameters, the loop shape of the
  message-passing toy), fixed count against randomised, with and without a register and a carry, two seeds.
  Does the toy result hold on language? About $15 to $30 on a rented A10G, or nothing on a local GPU that can
  hold it.

## 3. Order and cost

| Tranche | What | Cloud cost | Needs from Brian |
|---|---|---|---|
| 1 | Steps 1 and 2, B1, A1 and A2 | about $55 | a budget |
| 2 | B2, then A3 on its fine-tunes | about $90 | a budget and a go for fine-tuning |
| 3 | B3 | $0 to $30 | a go for training; can run at any time |

Tranche 1 uses runners that exist, with small additions, and no fine-tuning. Its results set the design of B2:
which step task to train on, and whether the research model already holds state. Each tranche ends with a note
in the form of the phase notes, and a stop. The estimates come from the job log in `compute.md`: an answer run
of 358 questions at six pass counts cost $0.72, a full capture $4.85, and 250 fine-tuning steps $2.50.

## 4. Not in this plan

- The lab's agentic and vision benchmarks by pass count. It has published them for the research model
  (`research_notes/varloop_benchmarks_by_pass.md`). Repeating them would cost far more than everything above
  and uses nothing this harness adds.
- Quantised builds. They are what most people run, and whether the round of three survives in them is a fair
  question, but it needs the brief's precision rule set aside. Listed under the decisions below.
- Moving torch and transformers off their pins (D137). Better after these runs than between them, so that one
  environment stands under every result.
- Statements about experience. The brief's rule stands.

## 5. Decisions for Brian

Resolved 2027-01-01 (`decisions.md`, D139): 1, Line A is the second line ("Yes that sounds right"); 2, the cap
for tranche 1 is $58 ("make the budget $58"); 3, the file is committed. The three as they were put:

1. Is Line A the right second line? I chose it because it is where the two wants meet and because the harness
   adds something there that behavioural tests cannot. Others I considered: what else the pass counter switches
   (the form of a reply, refusals, tool calls); what the experts do, given that bfloat16 and float32 choose
   different ones; the quantised builds.
2. A budget for tranche 1: $60 on Hugging Face Jobs. About $25 of the $100 of 2026-12-03 is unspent; this
   would be a new cap that replaces it.
3. Whether this file is committed. The repository is public, so committing publishes the plan.
