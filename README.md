# loop-mem

Memory and stability in looped (weight-tied, recurrent-depth) language models. Target: Thinking Machines' Inkling 2 Mini
and its variable-loop research sibling. Validation model: Huginn-0125.

The project brief is [`LOOPMEM.md`](LOOPMEM.md). Read it first; it defines the questions, the ground rules and the
phases. It has not been edited since it was written.

## Status (2026-11-25)

Phase 0. Done: machine inventory; verification of the brief's facts against primary sources; a full read of both
models' code; prior-art review; compute estimate; a proposed restatement of the plan for Inkling's actual
architecture (awaiting approval); tested analysis code; a low-memory loader that runs Inkling 2 Mini on the local
workstation; first-light runs on both real models. Inkling 2 Mini reproduces Goodfire's published statistics
(`results/first_light/first_light_inkling_v1/SUMMARY.md`); Huginn's step driver matches the model bit for bit and
its recurrence contracts to a seed-independent fixed point on the prompts tried
(`results/first_light/first_light_huginn_v1/SUMMARY.md`). Phase 0's exit criterion (both models load and generate;
hooks verified; architecture notes written) is met. Not done: nothing has been run on cloud hardware and nothing
has been spent; no phase result exists yet.

Code lives on the `first-light` branch until the plan revision is approved.

Start here:

| File | What it is |
|---|---|
| [`NOTES/verification.md`](NOTES/verification.md) | Every fact in section 3 of the brief, checked; what was wrong |
| [`NOTES/architecture_inkling.md`](NOTES/architecture_inkling.md) | How Inkling's loop actually works, from the code |
| [`NOTES/architecture_huginn.md`](NOTES/architecture_huginn.md) | Huginn's loop, and the security review of its remote code |
| [`NOTES/prior_art.md`](NOTES/prior_art.md) | What has already been done, and on what |
| [`NOTES/plan_revision_proposal.md`](NOTES/plan_revision_proposal.md) | Proposed changes to the experiment plan — awaiting approval |
| [`NOTES/compute.md`](NOTES/compute.md), [`NOTES/machine.md`](NOTES/machine.md) | Hardware, cloud options, cost estimate per phase |
| [`NOTES/decisions.md`](NOTES/decisions.md) | Dated log of every judgement call |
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
