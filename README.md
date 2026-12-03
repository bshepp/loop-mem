# loop-mem

Memory and stability in looped (weight-tied, recurrent-depth) language models. Target: Thinking Machines' Inkling 2 Mini
and its variable-loop research sibling. Validation model: Huginn-0125.

The project brief is [`LOOPMEM.md`](LOOPMEM.md). Read it first; it defines the questions, the ground rules and the
phases. It has not been edited since it was written.

## Status (2026-12-03)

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

Phase 3 (Inkling as shipped) has its capture at full size and its other steps at pilot size. Its runners are
written: the capture and message-necessity runner,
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
- Of the brief's five predictions: a pass count carried in one or two directions of the state is confirmed at
  pilot scale; routing differs by pass, with a small effect on the output; storage at punctuation and at
  repeated tokens is refuted; carried intermediate results are open; a latched scratch register is not
  supported (none of 86 directions of the spectra and none of 12 candidate subspaces meets its conditions).
- At the state the last pass reads, the whole-sequence pass map has a leading eigenvalue above 1 on all eight
  prompts examined (1.02 to 2.44). Each such eigenvalue belongs to one position, and the positions follow no
  rule: the second token of the first prompt examined was not a lead.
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
  states of passes 1 and 2 (extrapolation). Its fifth and sixth passes have not been run; the run is prepared
  (`configs/phase4_inkling_gpu_pass6.yaml`, D84).
- On toys with known answers, the test used on Inkling's Jacobian directions reads the eigenvalue faithfully,
  returns zero where the output cannot read a direction, and cannot see content that is held robustly.

Not done: the research model and other pass counts; the pass counter's replay and the transplant beyond pilot
size.

Cloud spend: about $42.62; nothing is running. Brian set a new cap of $30 on 2026-12-03, which I read as $30
from here until he says otherwise (D81). What costs nothing, and what the rest of the plan would cost, is at
the end of `NOTES/compute.md`.

Start here:

| File | What it is |
|---|---|
| [`NOTES/verification.md`](NOTES/verification.md) | Every fact in section 3 of the brief, checked; what was wrong |
| [`NOTES/architecture_inkling.md`](NOTES/architecture_inkling.md) | How Inkling's loop actually works, from the code |
| [`NOTES/architecture_huginn.md`](NOTES/architecture_huginn.md) | Huginn's loop, and the security review of its remote code |
| [`NOTES/prior_art.md`](NOTES/prior_art.md) | What has already been done, and on what |
| [`NOTES/plan_revision_proposal.md`](NOTES/plan_revision_proposal.md) | The approved revision of the experiment plan for Inkling's real architecture |
| [`NOTES/compute.md`](NOTES/compute.md), [`NOTES/machine.md`](NOTES/machine.md) | Hardware, cloud options, cost estimate per phase |
| [`NOTES/decisions.md`](NOTES/decisions.md) | Dated log of every judgement call |
| [`results/phase1/SUMMARY.md`](results/phase1/SUMMARY.md) | Phase 1: each probe against known answers, the failure cases, the frozen thresholds |
| [`results/phase2/SUMMARY.md`](results/phase2/SUMMARY.md) | Phase 2: what matched the published Huginn results, what did not, and what that implies for trusting the harness |
| [`results/phase3/SUMMARY.md`](results/phase3/SUMMARY.md) | Phase 3, pilot stage: the five predictions against the first runs on Inkling 2 Mini |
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
  jacobian/           JVP operator, Arnoldi, plotting
  probes/             linear probes, subspace finders
  interventions/      ablate, patch, clear, swap, latch
  toy/                toy models and tasks
  runs/               run scripts, one per run type, each driven by a yaml in configs/
  data/               prompt set builders
cloud/                run a commit on a Hugging Face Job and fetch its outputs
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

## Commit hashes

The history of this repository was rewritten once, on 2026-12-02, to take one statement out of every earlier
version of three text files: the brief and two notes (`NOTES/decisions.md`, D74 and D75). No code, config, prompt
set, threshold or result file was changed in any commit, and the order and dates of the commits are as they were.
Every commit hash changed. The run manifests, `thresholds.yaml` and the prompt-set manifests record hashes from
before the rewrite; [`NOTES/commit_map.tsv`](NOTES/commit_map.tsv) gives the hash each one has here.

## Licence

Apache License 2.0 ([`LICENSE`](LICENSE)). [`NOTICE`](NOTICE) lists the third-party material in the prompt sets
(public-domain books and excerpts of the Python standard library) and the terms it stays under. No model weights or
model code are distributed here.
