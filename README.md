# loop-mem

Memory and stability in looped (weight-tied, recurrent-depth) language models. Target: Thinking Machines' Inkling 2 Mini
and its variable-loop research sibling. Validation model: Huginn-0125.

The project brief is [`LOOPMEM.md`](LOOPMEM.md). Read it first; it defines the questions, the ground rules and the
phases. One statement was taken out of it on 2026-12-01 (`NOTES/decisions.md`, D74; "Commit hashes" below);
nothing else in it has been changed since it was written.

## Where things stand (2026-12-05)

All six phases of the brief (0 to 5) have been run. Phases 1 to 5 each have a note with the numbers, their
limits and the predictions that failed; the list below is the short form, and every line of it is tagged and
sourced in the note named.
The documentation was audited against the run outputs on 2026-12-05 (`NOTES/decisions.md`, D133).

**Inkling 2 Mini at its shipped three passes** ([Phase 3 note](results/phase3/SUMMARY.md))

- The three passes are three different steps, not an approach to a fixed point: the state moves by 48% of its
  length from pass 1 to 2 and by 100% from pass 2 to 3 (344,862 positions).
- Of the brief's five predictions: the state carries which pass it is (confirmed, causally); routing differs by
  pass (confirmed, with a small effect on the output); intermediate results are carried on two-hop prompts
  (partly supported: another prompt's message handed to pass 3 moves the answer 39% of the way to that
  prompt's, 228 pairs); storage at punctuation and repeated tokens (refuted); a latched scratch register (not
  supported: none of 86 directions of the spectra and none of 12 candidate subspaces meets the four conditions,
  and neither do the pass counter's own directions).

**Away from three passes: extrapolation, the model was not trained for it** ([Phase 4 note](results/phase4/SUMMARY.md))

- Run past three passes, Inkling 2 Mini goes round its three steps again: its loss is lowest at every multiple
  of 3, to 33 passes. The research model, trained with one to five passes, keeps its output while its state
  goes on moving by 5% a pass. Neither reaches a fixed point.
- One or two directions of the state set which pass a pass acts as. Pass 4 handed their content from the second
  state acts as a last pass at 100% of positions on 35 held-out prompts (20 random controls: 6% to 9%).
- In its chat format the shipped model gives the right answer at once far more often with three passes than
  with any other count: 53.9% of 358 questions, against 0% to 16.5% with 1, 2, 4, 6 or 10
  ([Phase 5 note](results/phase5/SUMMARY.md)). Elsewhere it mostly writes its working. The same two directions
  set most of that: 19% to 56% right at once with four passes, 80% to 28% with three (208 questions; random
  directions: within 4 points).
- What separates two nearby runs is a flipped choice of experts and nothing else, on both checkpoints. The same
  weights in bfloat16 and in float32 choose other experts in some core layer at 97% of positions within three
  passes, with nearly the same output: statements about particular expert choices are about the float32 run.

**Induced by training: what the architecture can support, not what the shipped model does** ([Phase 5 note](results/phase5/SUMMARY.md))

- Toy models: a randomised pass count is what makes a state hold past the trained count. A protected register
  and an explicit carry are taken up only when trained from scratch with a randomised count; where the carry
  latches, the pass map's Jacobian has a modulus at 1.
- Inkling 2 Mini with its loop block fine-tuned for 250 steps (0.1% of the weights) and the pass count drawn
  from 1 to 6: the round of three is gone, in two seeds, and the model gives the right answer at once from 2 to
  10 passes (41% to 51%; 59% with 3). A control fine-tuned at 3 passes keeps the round. After 250 steps the
  randomised count costs 0.09 nats at three passes; what it costs after longer training is not measured (with
  750 steps on the same prompts the control memorises them).
- A register or a carry added to Inkling by the same fine-tuning is not taken up.

**The harness** ([Phase 1 note](results/phase1/SUMMARY.md), [Phase 2 note](results/phase2/SUMMARY.md)): every probe was
first run on 38 toy models with known answers, the classification thresholds were frozen there, and the
published picture of Huginn-0125 was reproduced on 1,827 prompts.

**Predictions.** 258 were written down with a probability before the run that tests them: 196 held, 59 failed
and 3 held in one half (Phase 2: 16 of 22; Phase 3: 45 of 56, then 7 of 11; toy checks: 9 of 19; Phase 4: 62
of 75; Phase 5: 57 of 75). Each note names its failures.

**Not sent, and Brian's to decide.** [`report/note.md`](report/note.md) is the draft of the brief's two-page
note, cut to two pages on 2026-12-30 (`NOTES/decisions.md`, D138). Drafts of possible correspondence with the
lab are kept outside this repository (D134). Nothing has been sent.

**Spent:** about $128 on Hugging Face Jobs in three approved budgets (`NOTES/compute.md`). Nothing is running.

**Next (approved 2027-01-01).** The brief is done. What follows it is in
[`NOTES/plan_after_brief_proposal.md`](NOTES/plan_after_brief_proposal.md): a wider answer test, then two lines
of work from it, what the loop keeps off the page and memory in models trained with a varying pass count. Its
first tranche has a cap of $58 (`NOTES/decisions.md`, D139). Nothing of it has been started: the next session
begins with its Step 1, the prior-art refresh. D139 ends with the list of what is open.

## How it got there, phase by phase

Phase 0 is complete: machine inventory; the brief's facts verified against primary sources; both models' code read in
full; prior-art review; compute estimate; tested analysis code; a low-memory loader that runs Inkling 2 Mini on the
local workstation; first-light runs on both real models
(`results/first_light/first_light_inkling_v1/SUMMARY.md`, `results/first_light/first_light_huginn_v1/SUMMARY.md`).

The plan revision for Inkling's actual architecture was approved on 2026-11-29, together with the reading of the
precision rule, a $50 cloud budget on Hugging Face Jobs, and the brief's run order (`NOTES/decisions.md`, D20–D24).

Phase 1 is complete: 38 toy models with known answers, every probe run against them, and the classification
thresholds frozen in `thresholds.yaml`. The result, including ten cases where a probe failed or misleads, is in
[`results/phase1/SUMMARY.md`](results/phase1/SUMMARY.md); the tables behind it are in `results/phase1/tables.md`.

Phase 2 (Huginn replication) has been run on the full prompt set:
[`results/phase2/SUMMARY.md`](results/phase2/SUMMARY.md). It rests on all 1,827 prompts on a cloud GPU in float32
(68,821 token positions, 512 recurrences each), the same run in bf16 on 210 of them, and a run from several
initial states on 351; before those, a pilot on the workstation's CPU, a run that tested ten predictions about
eigenvalues, and swap tests. What it finds:

- The published picture is reproduced: a fixed point at 98.7% of positions, orbits at a few, recomputation
  rather than storage.
- The published rate of tokens that do not reach a fixed point (0.05 to 0.14%) is reproduced with the published
  detector (0.08%). That detector does not see small cycles: our classifier leaves 1.3% of positions unsettled,
  and 6.2% still move above rounding noise at recurrence 512.
- The published step size at recurrence 32 (0.019) is what bf16 arithmetic gives (0.015 here). In float32 the
  step keeps shrinking to rounding noise.
- The end state is not always the only one. In 4 of 351 prompts, different initial states settle to one of two
  stable end states, and in three of the four the predicted next token differs.
- 22 predictions were written down before the runs that test them: 16 held, 4 missed, and 2 held in one part
  and missed in the other.

Not done from the plan for this phase: Jacobian spectra at every position for a sample of prompts. The GPU runs
were made on Hugging Face Jobs (`NOTES/decisions.md`, D58–D59 and D63–D65; `NOTES/compute.md`). The workstation
pilot was planned for 42 prompts and ended at 19 when the workstation ran short of memory (D43–D54); those 19 are
in the full run and give the same classes, steps and decoded tokens there.

Phase 3 (Inkling as shipped) was run first at pilot size and then at size (the runs are listed after this
paragraph). Its runners: the capture and message-necessity runner,
the pass-counter probe and partial replay, routing interventions, the positions test, Jacobian spectra of the pass maps,
the subspace tests (four conditions, clear, swap and latch, next to matched random subspaces), content probes and
the transplant of a decoded value between prompts, and the tables, all tested on a small random model of Inkling's
architecture, with configs for local pilots
(`configs/phase3_*.yaml`). Prompt set version 2 (`data/prompts_v2.jsonl`, about 347k token positions under
Inkling's tokenizer) is built for the full capture. The first pilot was started on the workstation on 2026-11-30
and stopped after 14 minutes, before any result, when the machine ran short of memory; it was not restarted there
(`NOTES/decisions.md`, D24, D38–D52, D56).

The runs: on 2026-12-01 six pilot runs on a cloud CPU machine that holds the model in float32 covered every
step of the plan at small size (`NOTES/decisions.md`, D60, D62). Five runs on one H200 GPU, also in float32,
followed the same day (D66–D73): a check that the GPU repeats the CPU pilot exactly, the full capture (2,467
prompts, 344,862 token positions, with the message-necessity, routing and depth tests on 220 prompts and the
position tests on 55), Jacobian spectra with enough Arnoldi budget to converge, and one run at four passes,
which is extrapolation for this checkpoint. Three more followed on 2026-12-02 and 03 (D76–D80): whole-sequence
spectra with eigenvectors on eight prompts, which give the position and the direction of each leading
eigenvalue; the subspace tests on those directions and on 12 candidate subspaces (42 held-out prompts); and
the same tests again with controls of matched size, after the first run showed that controls matched in
variance were not matched in the size of the edit. What they show is in
[`results/phase3/SUMMARY.md`](results/phase3/SUMMARY.md):

- Three passes are not an approach to a fixed point: the state moves by 48% of its length from pass 1 to 2 and
  by 100% from pass 2 to 3.
- The output depends on what one pass sends the next, most at pass 3 (0.77 nats when the messages are replaced
  by their mean, 21 times the same replacement in the depth-wise input).
- Of the brief's five predictions: a pass count carried in one or two directions of the state is confirmed (7
  prompts here, 35 held-out prompts in Phase 4); routing differs by pass, with a small effect on the output;
  storage at punctuation and at repeated tokens is refuted; carried intermediate results are partly supported
  (2026-12-04; see below); a latched scratch register is not supported (none of 86 directions of the spectra
  and none of 12 candidate subspaces meets its conditions).
- At the state the last pass reads, the whole-sequence pass map has a leading eigenvalue above 1 on all eight
  prompts examined (1.02 to 2.44). Each such eigenvalue belongs to one position, and the positions follow no
  rule: on the first prompt examined they sat at the second token, and on the others they do not.
- Along the direction of a leading eigenvalue the loop carries what it holds instead of rebuilding it: cleared
  at its own position, the content is still missing in the next state (1.2 times what was removed, against
  0.01 for matched random directions). The input layers write those directions and the output layers read
  them, so they are not a register the loop keeps to itself.
- A fourth pass (extrapolation) does not repeat the last pass: it writes the marker coordinate back, reads
  differently, and the next-token loss rises by 0.23 nats.
- Of the 56 predictions written before the GPU runs, 45 held, 10 missed and one held in one half. The first 25
  mostly said that the pilot would repeat at scale; the last 31 could go either way, and all ten misses are
  among them.

Three checks on the trained toy models followed on 2026-12-03, at no cost (D81, D82; the addition at the end of
[`results/phase1/SUMMARY.md`](results/phase1/SUMMARY.md)):

- The toys' scratch-subspace table stands when its controls are given the right size.
- A message-passing toy trained at a fixed pass count on a task of distinct steps is right at that count and
  at no other, and cycles with period 2 beyond it. The same toy trained with a sampled count holds its answer.
  Inkling's fourth pass also leaves the trained behaviour, differently: its stored state lies back among the
  states of passes 1 and 2 (extrapolation). What its later passes do is Phase 4, below.
- On toys with known answers, the test used on Inkling's Jacobian directions reads the eigenvalue faithfully,
  returns zero where the output cannot read a direction, and cannot see content that is held robustly.

Phase 4 (Inkling beyond the shipped loop count) was run on 2026-12-03 on both checkpoints, in float32 on one
H200 per run (D85 to D97): captures at 6, 9 and 33 passes, a test that hands a pass the counter content of an
earlier state, twin runs from states 1e-4 apart, and a run that holds the counter at every pass beyond the
third. Everything past three passes is extrapolation for Inkling 2 Mini, and past five for the research model.
What they show is in [`results/phase4/SUMMARY.md`](results/phase4/SUMMARY.md):

- Inkling 2 Mini does not settle and does not fall apart: it goes round its three passes again and again.
  Run to 33 passes, its loss is lowest at every multiple of 3 (11 rounds of 11), and from about pass 20 each
  round repeats the one before in its averages. The sharp phase ends 0.11 nats worse than at 3 passes.
- The round is not exact: after pass 33 the state is 12% away from where it was after pass 30.
- The research model, which saw one to five passes in training, keeps its output: the loss rises by 0.02 nats
  over 30 more passes. Its state does not reach a fixed point either; it keeps moving by 5% a pass.
- One or two directions of the state set which pass a pass acts as. Pass 4, handed those directions from
  the second state, acts as a last pass at 100% of positions on 35 held-out prompts (random directions of the
  same variance: 6 to 9%), and the run then carries on one pass behind.
- Holding those directions at every pass from the fourth on stops the round: the state nearly settles (steps
  fall to 0.11 of the state), and the loss rises by 0.23 nats in nine passes, above every phase of the
  unedited round. The round is not what stands between Inkling and a plateau.
- Two runs from states 1e-4 apart either come together down to rounding or end apart (by 12% of the state on
  Inkling, 5% on the research model), prompt by prompt (together on 74 of Inkling's 140 prompts and on 101 of
  the research model's). By
  the frozen thresholds, at 32 passes Inkling's positions are 0% converged, 3.5% cyclic, 39.5% chaotic and
  57% unclassified; the research model's 4.3%, 12.6%, 15.5% and 67.6%. The separation is a jump to a bounded
  distance, and some of it happens inside the three trained passes; the outputs stay close.
- The brief's Phase 4 question (at n = 3, is the state near a fixed point, mid-trajectory, or at one phase of
  a cycle?): for Inkling 2 Mini, one phase of a cycle of period 3.
- Of 52 predictions written before these runs, 42 held. The figure the brief asks for is
  `results/phase4/figures/passes.png`; the eigenvalue figure is
  `results/phase3/jacobian_whole_gpu_v1/figures/eigenvalues.png`.

The two-page note of section 9 of the brief is drafted in [`report/note.md`](report/note.md), with its two
figures in `report/figures/`; it is for Brian to edit and has not been sent (D100). It was brought up to date
with the later results on 2026-12-05 (D133) and cut from about 2,300 words to two pages on 2026-12-30 (D138);
the longer draft is the version of that file at commit `b575ec9`.

Phase 5 (inducing memory) was approved on 2026-12-03 and its toy part was run the same day on the workstation,
at no cost (D101, D102): 24 toy models with a protected register, an explicit carry or a randomised pass count,
from scratch or by fine-tuning the toy that, like Inkling 2 Mini, is right at its trained count only. These
are induced results: what the architecture can support, not what a shipped model does. They are in
[`results/phase5/SUMMARY.md`](results/phase5/SUMMARY.md):

- A randomised pass count is what makes the state hold, and fine-tuning the loop block alone is enough: the
  fixed-count toy becomes right at every count in the range it is fine-tuned on, and the horizon follows the
  range.
- At a fixed count neither a register nor a carry does anything. With a randomised count, from scratch, the
  carry latches (0.99 or more through 16 passes where the baseline is at 0.64 to 0.73) and the register meets
  all four conditions of the brief's scratch-subspace test, in both seeds. Added to a trained toy by
  fine-tuning, neither is taken up.
- No eigenvalue moves towards 1 inside a register. Where the carry latches, the same block of the Jacobian
  has a modulus of 1.00 and 0.99 (corrected 2026-12-05; this line said "No eigenvalue moves towards 1").
- 9 of 12 predictions held.

The one mechanism the toys singled out was then run on Inkling 2 Mini, with Brian's go and a budget of $100
(D103 to D119; about $44.37 of it spent, side quests included): its loop block fine-tuned for 250 steps (low-rank adapters on the core
layers' attention, and their message gates and readers), in float32, on prompts no evaluation uses. Also
induced results, in the same note:

- With the pass count drawn from 1 to 6 during fine-tuning, the round of three is gone, in two seeds: the loss
  is within 0.04 nats of its lowest from 2 to 6 passes and 0.11 above it at 24 (0.10 in the second seed). The
  same fine-tuning at 3 passes only keeps the round. The inference: the fixed count is what makes Inkling 2 Mini
  cycle, shown on one checkpoint. (Counts outside an arm's training range are extrapolation for that arm too.)
- The fine-tuned model looks like the research model: a plateau in the output over a state that keeps moving
  by about 7% a pass, the same experts from pass to pass, and a pass counter that has faded.
- Against the control it costs 0.09 nats at the shipped 3 passes. On prompt kinds the fine-tune never saw,
  the round disappears all the same, at a cost of 0.08 nats at 3 passes.
- A protected register (16, 32, 64 coordinates) and an explicit carry, added the same way, are not taken up,
  as the toys had said; either part of the fine-tune alone (attention adapters, or message readers and gates)
  removes the round (D110 to D119).
- 25 of 30 predictions for the runs on Inkling held.

Side quests run with it on 2026-12-04, on the shipped models (extrapolation; in the Phase 4 note):

- What makes two nearby runs jump apart is a flipped choice of experts and nothing else: with the unperturbed
  run's choices forced, no position of any of 140 prompts separates, on Inkling 2 Mini or on the research model.
- Inkling's round of three is an exact cycle once its expert choices repeat: the frozen classifier then calls
  86% of positions cyclic (free run: 3.6%).
- The output layers read the marker coordinate in the direction predicted on 2026-11-25, and it accounts for
  1.5% of the difference between a two-pass and a three-pass output.

Checks of 2026-12-04, evening, before a note with questions for the lab (D121 to D124; about $5.21):

- The same weights in bfloat16 and in float32 choose other experts, in some core layer, at 97% of positions
  within the shipped three passes; the outputs agree on the top token at 96.5% of positions and the loss is the
  same to 0.001 nats (Phase 4 note). Which experts a position uses is a fact about the float32 run.
- Right answers by pass count, a rough first test on 158 prompts (Phase 5 note): at three passes the models
  fine-tuned with a randomised count are right as often as the control (28.5% against 29.7%); one pass gives
  fewer right answers than three in every model that takes any count.
- The pass counter is not a scratch register by the brief's test: the input layers write its directions and
  the output layers answer to a swap of its content three quarters as much as the next pass does (Phase 3
  note).
- Prediction 3, with the answer measure repaired and 228 pairs: what pass 2 hands pass 3 moves a two-hop
  answer 39% of the way to another prompt's; the bridge-country subspace at the answer position carries 1.3%,
  above all 20 controls (Phase 3 note).
- The lab's announcement gives no reason for three passes and no source for its lookup test (D122).

Night of 2026-12-04 to 05, on Brian's go for a chat-format answer test and for the fine-tune with three times
as many steps, and to follow what turned up (D125 to D132; about $25.24):

- In its chat format the shipped model gives the right answer at once far more often with three passes than
  with any other count: 53.9% of 358 questions with 3 passes, 0% to 16.5% with 1, 2, 4, 6 or 10. Elsewhere it
  mostly writes
  its working, and the reply grows from 3 tokens to 27 and more. With three passes the reply to a two-hop
  question seldom names the middle step (the bridge country is in 9% of replies); with one or two it does
  (90%) (Phase 5 note).
- The pass counter sets most of it: two directions of the state, set to what a second state holds, bring the
  direct right answer back with four passes (19% to 56% of 208 questions) and six (14% to 37%); set to what a
  first state holds they take it away with three (80% to 28%). The same edits in matched random directions
  leave every share within 4 points (Phase 4 note; extrapolation).
- Fine-tuned with a randomised count (250 steps on bare text, 0.1% of the weights), the model answers at once
  from 2 to 10 passes (41% to 51%, and 59% with 3; a second seed: 39% to 54%, and 55%) and, given room, has
  the answer in 78% to 87% of replies from 1 to 6 passes (one seed). Induced.
- Three times as many steps on the same prompts: the control memorises them (loss with 3 passes 2.39, then
  2.75) and the arm with a randomised count does not (2.49, then 2.50). The run does not say what a randomised
  count costs after longer training; that needs more text.
- 28 of 36 predictions held. Spent of the $100 so far: about $74.82.

Audit of 2026-12-05 (D133), on Brian's request, at no cloud cost: every note was checked against the run
outputs by seven independent readers and each reported error verified before any change. About 1,700 numbers
were checked and found right.
Corrected: some twenty numbers or statements that were wrong, out of order or overstated (among them "no eigenvalue moves towards
1", which the toy carry arm contradicts; a count of 66 of 66 that is 61 of 66 at the threshold the note uses;
and "answers at once with three passes and with no other count", which the tables show as 53.9% against 0%
to 16.5%); a run that was in the decision log and missing from its note (the marker and the output layers);
statements that later runs had overtaken; and the title of the passes figure, which now marks one and two
passes as extrapolation as well. Each phase note now names its failed predictions near the top.

Cloud spend, all of it on Hugging Face Jobs: about $42.62 to the night of 2026-12-02 against a cap of $50,
about $10.81 on 2026-12-03 against $32 of credit (D85), and about $74.82 since then against $100 (D105): about
$128.25 in all. The job log is in `NOTES/compute.md`.

Start here:

| File | What it is |
|---|---|
| [`NOTES/verification.md`](NOTES/verification.md) | Every fact in section 3 of the brief, checked; what was wrong |
| [`NOTES/architecture_inkling.md`](NOTES/architecture_inkling.md) | How Inkling's loop actually works, from the code |
| [`NOTES/architecture_huginn.md`](NOTES/architecture_huginn.md) | Huginn's loop, and the security review of its remote code |
| [`NOTES/prior_art.md`](NOTES/prior_art.md) | What has already been done, and on what |
| [`NOTES/plan_revision_proposal.md`](NOTES/plan_revision_proposal.md) | The approved revision of the experiment plan for Inkling's real architecture |
| [`NOTES/plan_after_brief_proposal.md`](NOTES/plan_after_brief_proposal.md) | The approved plan for what follows the brief (2027-01-01) |
| [`NOTES/compute.md`](NOTES/compute.md), [`NOTES/machine.md`](NOTES/machine.md) | Hardware, cloud options, cost estimate per phase |
| [`NOTES/decisions.md`](NOTES/decisions.md) | Dated log of every judgement call |
| [`results/phase1/SUMMARY.md`](results/phase1/SUMMARY.md) | Phase 1: each probe against known answers, the failure cases, the frozen thresholds |
| [`results/phase2/SUMMARY.md`](results/phase2/SUMMARY.md) | Phase 2: what matched the published Huginn results, what did not, and what that implies for trusting the harness |
| [`results/phase3/SUMMARY.md`](results/phase3/SUMMARY.md) | Phase 3: the five predictions against the runs on Inkling 2 Mini as shipped |
| [`results/phase4/SUMMARY.md`](results/phase4/SUMMARY.md) | Phase 4: Inkling 2 Mini and the research model beyond their trained pass counts (extrapolation) |
| [`results/phase5/SUMMARY.md`](results/phase5/SUMMARY.md) | Phase 5: what a register, a carry and a randomised pass count induce in the toys, and the loop block of Inkling 2 Mini fine-tuned with a randomised count |
| [`report/note.md`](report/note.md) | Draft of the two-page note for Tim Li, with `report/figures/` |
| `NOTES/research_notes/` | Full-text digests of the reading list, one file per group of papers |
| `NOTES/commit_map.tsv` | Old and new hash of every commit made before the history was rewritten on 2026-12-02 (D75) |

## Layout

```
LOOPMEM.md            project brief
NOTES/                verification, prior art, architecture notes, decisions
configs/              one yaml per run
thresholds.yaml       classification thresholds; frozen after Phase 1
src/loopmem/
  hooks/              per-model state capture and intervention
  metrics/            per-pass metrics, trajectory classifier
  jacobian/           JVP operator, Arnoldi, dense Jacobians for the toys
  probes/             linear probes, subspace finders
  interventions/      ablate, patch, clear, swap, latch
  toy/                toy models and tasks
  runs/               run scripts, one per run type, each driven by a yaml in configs/
  data/               prompt set builders
cloud/                run a commit on a Hugging Face Job and fetch its outputs
data/                 the built prompt sets and question sets, with their manifests
tests/
results/phaseN/       manifests, summaries, figures (large raw arrays are not committed)
report/               the write-up
```

## Ground rules that bind every result

From section 4 of the brief: read model code before running it and pin revisions; official native-precision weights
only; mean or resample ablation, never zero ablation as a headline; every subspace intervention next to a matched random
subspace; thresholds fixed on the toy model before the target run; fixed seeds and pinned versions; every claim tagged
`[measured]`, `[replicated]` or `[inferred]`; null results reported as prominently as positive ones; write-ups stay
mechanistic; anything at a pass count the model was not trained on is labelled extrapolation.

## Open security alerts on the pinned dependencies

The versions in `uv.lock` are the ones the results were produced on, and some of them carry published security
advisories: both pinned versions of transformers, torch 2.11.0 and Pillow 13.0.0. They were looked at on
2026-12-26 and left pinned. None is reachable from what this code does (it loads only the official checkpoints at
pinned revisions and never runs `transformers serve`, `Trainer`, `torch.jit.script` on outside input or
`ImageMath`), but anyone who reuses the environment to load other people's model repositories should upgrade
first. The list, the reasons and what clearing each would take are in `NOTES/decisions.md`, D137.

## Commit hashes

The history of this repository was rewritten once, on 2026-12-02, to take one statement out of every earlier
version of three text files: the brief and two notes (`NOTES/decisions.md`, D74 and D75). No code, config, prompt
set, threshold or result file was changed in any commit, and the order and dates of the commits are as they were.
Every commit hash changed. The run manifests, `thresholds.yaml` and the prompt-set manifests record hashes from
before the rewrite; [`NOTES/commit_map.tsv`](NOTES/commit_map.tsv) gives the hash each one has here.

On 2026-12-05 the two most recent commits, both of that day, were replaced by one, to take one file out of them
(D134). No earlier commit changed, no run was made at either, and no recorded hash is affected.

The history was put into a fresh GitHub repository under the same name after each of the two changes (D75,
D135), so GitHub shows every commit as pushed on 2026-12-05. The commit dates are the ones written when each
commit was made.

## Licence

Apache License 2.0 ([`LICENSE`](LICENSE)). [`NOTICE`](NOTICE) lists the third-party material in the prompt sets
(public-domain books and excerpts of the Python standard library) and the terms it stays under. No model weights or
model code are distributed here.
