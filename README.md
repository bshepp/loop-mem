# loop-mem

Memory and stability in looped (weight-tied, recurrent-depth) language models. Target: Thinking Machines' Inkling 2 Mini
and its variable-loop research sibling. Validation model: Huginn-0125.

The project brief is [`LOOPMEM.md`](LOOPMEM.md). Read it first; it defines the questions, the ground rules and the
phases. It has not been edited since it was written.

## Status (2026-12-01)

Phase 0 is complete: machine inventory; the brief's facts verified against primary sources; both models' code read in
full; prior-art review; compute estimate; tested analysis code; a low-memory loader that runs Inkling 2 Mini on the
local workstation; first-light runs on both real models
(`results/first_light/first_light_inkling_v1/SUMMARY.md`, `results/first_light/first_light_huginn_v1/SUMMARY.md`).

The plan revision for Inkling's actual architecture was approved on 2026-11-29, together with the reading of the
precision rule, a $50 cloud budget on Hugging Face Jobs, and the brief's run order (`NOTES/decisions.md`, D20–D24).

Phase 1 is complete: 38 toy models with known answers, every probe run against them, and the classification
thresholds frozen in `thresholds.yaml`. The result, including ten cases where a probe failed or misleads, is in
[`results/phase1/SUMMARY.md`](results/phase1/SUMMARY.md); the tables behind it are in `results/phase1/tables.md`.

Phase 2 (Huginn replication) has its replication note:
[`results/phase2/SUMMARY.md`](results/phase2/SUMMARY.md). It rests on a pilot on the workstation's CPU (19 prompts
to 512 recurrences with the frozen thresholds), a run that tested ten predictions written down in advance (eight
held, two missed), and swap tests on 58 pairs of prompts. The published picture is reproduced: a fixed point at
most positions, an orbit at a few, recomputation rather than storage. Positions that never settle are more common
than published on this small sample; that cannot be settled until the full prompt set is run on a GPU. The pilot
was planned for 42 prompts and ended at 19 when the workstation ran short of memory (`NOTES/decisions.md`,
D43–D54).

The GPU run is under way on Hugging Face Jobs (`NOTES/decisions.md`, D58–D59; `NOTES/compute.md`). A short run of
the pilot's first 14 prompts on a cloud GPU gave the workstation's result: the same class at every window and
position, steps equal to 0.1%, leading eigenvalues equal to 1e-6
(`results/phase2/gpu_smoke_v1/compare_local_v1.md`). The full prompt set (1,827 prompts) and a bf16 comparison
were started on 2026-12-01 with predictions written down beforehand; the note is updated when they end.

Phase 3 (Inkling as shipped) is prepared and has not been run: the capture and message-necessity runner, the
pass-counter probe and partial replay, routing interventions, the positions test, Jacobian spectra of the pass maps,
the subspace tests (four conditions, clear, swap and latch, next to matched random subspaces), content probes and
the transplant of a decoded value between prompts, and the tables, all tested on a small random model of Inkling's
architecture, with configs for local pilots
(`configs/phase3_*.yaml`). Prompt set version 2 (`data/prompts_v2.jsonl`, about 347k token positions under
Inkling's tokenizer) is built for the full capture. The first pilot was started on the workstation on 2026-11-30
and stopped after 14 minutes, before any result, when the machine ran short of memory; it was not restarted there
(`NOTES/decisions.md`, D24, D38–D52, D56).

Phase 3 has its pilots: on 2026-12-01 six runs on a cloud CPU machine that holds the model in float32 covered
every step of the plan at small size (`NOTES/decisions.md`, D60, D62). What they show for each of the brief's five
predictions is in [`results/phase3/SUMMARY.md`](results/phase3/SUMMARY.md): a pass count carried in one or two
directions of the state is confirmed; a latched scratch register has no support so far; storage at punctuation
is refuted; carried intermediate results are open. All of it is at pilot scale. The capture at 200k positions
has not been run: the runners have to be made to run on a GPU first.

Cloud spend: about $15.13 of the $50 cap, plus the Huginn run still going, which its time limit holds to $9.00
(`NOTES/compute.md`).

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

## Licence

Apache License 2.0 ([`LICENSE`](LICENSE)). [`NOTICE`](NOTICE) lists the third-party material in the prompt sets
(public-domain books and excerpts of the Python standard library) and the terms it stays under. No model weights or
model code are distributed here.
