# Decision log

Dated log of every judgement call, newest last. "Mine" = made by the agent without asking; these are the ones to
check. "Needs Brian" = recorded as a proposal, not acted on beyond what is stated.

## Index by date (added 2026-12-05, D133)

Dates are those of the commit that first carried each entry, in local time (UTC-8). Entries give their own
dates and times in their text; some of those dates are UTC (D81 to D84 say 2026-12-03 and were committed on the
evening of 2026-12-02), and the times of day are estimates that run up to half an hour off.

| Committed | Entries | What |
|---|---|---|
| 2026-11-25 | D1 to D19 | Phase 0: verification, architecture notes, the low-memory loader, first light |
| 2026-11-29 | D20 to D34 | Brian's answers on the plan, the precision rule and the budget; the design of Phase 1 |
| 2026-11-30 | D35 to D59 | Phase 1 and the frozen thresholds; the Huginn pilot on the workstation; the cloud route and the licence |
| 2026-12-01 | D60 to D74 | Phase 2 scored; the pilots and the GPU runs of Phase 3; one statement taken out of the brief |
| 2026-12-02 | D75 to D84 | the history rewritten; spectra and subspace tests; three checks on the toys; where a fourth pass lies |
| 2026-12-03 | D85 to D112 | Phase 4; the draft note; Phase 5 on the toys and the first fine-tunes of Inkling 2 Mini |
| 2026-12-04 | D113 to D131 | side quests; a register and a carry on Inkling; the checks before a note; answers in the chat format |
| 2026-12-05 | D132 to D136 | the scores of the night; the audit of the documentation; the correspondence drafts taken out; a fresh repository; the repository made public |
| 2026-12-26 | D137 | Dependabot alerts on the locked dependencies: what was fixed, what was dismissed and why, what is left |
| 2026-12-30 | D138 | the draft note cut to two pages: what it keeps, what was cut, how the two pages were checked |
| 2027-01-01 | D139 | the plan after the brief: two lines of work on one answer test; Brian's approval and the cap for tranche 1 |

## 2026-11-24 / 25 — first session

**D1. Names (mine, following Brian's correction).** Brian said mid-session that the project name is `loop-mem` and the
folder had been named wrong. The GitHub repository is `loop-mem`. The local folder is still `F:\ai-alignment\loop-me`
because renaming the live working directory would have broken the running session; it can be renamed at any time
without affecting git. The Python package is `loopmem` (a hyphen is not a legal module name).

**D2. Package layout (mine).** The brief's tree puts `hooks/`, `metrics/`, … directly under `src/`. They are created as
`src/loopmem/hooks/`, `src/loopmem/metrics/`, … so that imports are `loopmem.hooks` rather than a top-level module
called `hooks`. Same module names, standard src layout. A `tests/` directory was added.

**D3. Meaning of "full-precision weights only" (needs Brian).** No full-precision Inkling checkpoint exists; the
official weights are natively NVFP4/MXFP8 and were trained that way (`verification.md`, I6). Working interpretation
until told otherwise: use only the official checkpoints at pinned revisions; never GGUF, MLX or other
re-quantisations; de-quantise expert weights to float32 where the hardware allows and say which precision each result
used; treat the bf16 de-quantisation that stock transformers performs as acceptable but flagged, since it rounds each
weight to 8 significant bits.

*[Pointer added 2026-12-05: D21 closes D3.]*

**D4. Lazy packed-expert loader (deferred).** A loader that keeps experts packed and de-quantises on demand would let
Inkling run in about 20 GB with exact float32 experts, at the cost of engineering and a correctness check against the
stock path. Whether to build it depends on the budget answer (`compute.md`). Not started.

*[Pointer added 2026-12-05: D15 supersedes D4: the loader was built.]*

**D5. State definition for Inkling (needs Brian).** Section 5's `h_k` does not exist in Inkling (`architecture_inkling.md`
§8). Working definition: the cross-pass state is `S_k = (b2[k], b3[k])`, the two block sums of pass k. The brief has not
been edited; the proposed restatement is in `plan_revision_proposal.md`.

*[Pointer added 2026-12-05: D20 closes D5.]*

**D6. Spending and downloads (mine, conservative).** Brian said AWS GPU and Hugging Face compute are available. That
answers which machines exist, not what may be spent, and the brief requires an ASK before any cloud spend, so nothing
has been launched. Downloads: Huginn (14.6 GB) started, to the Hugging Face cache on C:. Each Inkling checkpoint is
about 20 GB, under the 30 GB threshold individually; the three artifacts together are about 55 GB, which is reported
rather than assumed to be fine.

**D7. Two Python environments (mine).** Huginn's remote code targets transformers 4.44–4.53; Inkling needs 5.24.1. They
get separate pinned environments rather than one that half-works for both.

**D8. Huginn remote code (mine, per the security rule).** Both files were read in full before anything was run; summary
and conclusion in `architecture_huginn.md` §1. `trust_remote_code=True` is acceptable only with the revision pinned to
`bb6621b6…` and loading from the local snapshot of that revision.

**D9. Reader agents for the paper list (mine).** Seven reader agents (smaller model) each read their papers in full and
wrote digests to `research_notes/`. The model code, model cards, Thinking Machines' announcement, the Hugging Face blog
and Goodfire's write-up were read by the main agent directly. Everything taken from a digest is tagged `[digest]` in
`verification.md` and `prior_art.md`, with a spot-check list. Readers could not view figures.

**D10. The brief is not edited (mine).** `LOOPMEM.md` is unchanged apart from being committed. Corrections are in
`verification.md`; proposed changes are in `plan_revision_proposal.md`, pending approval, because the brief requires an
ASK before changing its phase order and the proposal goes further than order.

**D11. Thresholds and early looks at Inkling (mine).** The brief freezes classification thresholds on the toy model
before the target run. To keep that meaningful, any Inkling work before the freeze is limited to load-and-generate,
hook verification, and reproducing statistics that are already published (Goodfire's). No trajectory classification on
Inkling data before `thresholds.yaml` is committed, and the thresholds will be chosen by a rule written down before
Phase 1 data exists. `thresholds.yaml` exists now only as an explicit "not set" stub so that the commit that sets it is
visible in history.

**D12. What goes in git (mine).** Notes, configs, code, manifests, summaries, figures and small tables are committed.
Model weights, environments and large raw arrays (`results/**/raw/`) are ignored; their manifests record hashes.

**D13. First-light scope while Brian is away (mine).** Brian approved continuing unattended, including side quests.
Scope chosen: local only. Build and test the metric and Jacobian code on synthetic systems with known answers; verify
the Huginn step driver and run a small trajectory sweep on CPU; nothing on cloud. Everything produced this way is
labelled first-light and is not a phase result.

**D14. Inkling 2 Mini downloaded to the workstation (mine).** 19.5 GB, official checkpoint at the pinned revision,
`mtp.safetensors` (the draft head) excluded. Under the 30 GB threshold; needed for the local loader below. The
variable-loop model has not been downloaded.

**D15. Low-memory Inkling loader built (mine; supersedes "deferred" in D4).** `loopmem.hooks.inkling` keeps the
experts packed in the original checkpoint file and decodes only the experts a forward routes to, in float32;
everything else is loaded by transformers itself from an expert-free copy of the checkpoint (3.2 GB, under
`models/`, not in git). Checked against stock transformers on a tiny synthetic checkpoint in the original packed
format; on the real weights it holds 1.6B elements in memory instead of 26.4B. Consequences: Inkling runs on this
workstation's CPU (slowly: tens of seconds per short prompt), and on a single 24-48 GB GPU later. The stock
bf16 path has not been run on the real weights, so the two have not been compared at full size; that comparison
belongs to the first cloud session.

**D16. A second package, `loopmem.runs` (mine).** Run scripts live in `src/loopmem/runs/`, one module per run type,
each driven by one yaml in `configs/`. Not in the brief's tree.

## 2026-11-25 - restart

Windows restarted itself at about 00:28, an hour into the unattended session, so no overnight run took place. Lost:
nothing committed or downloaded in full; the Huginn download (three of four shards done) and an in-progress loader
fix were interrupted and resumed at 06:57 when Brian returned. Since then every working state is committed and pushed
to the `first-light` branch before a long run starts.

**D17. Trajectory classifier: rules now, numbers later (mine).** `loopmem.metrics.classify` fixes the rules for the
brief's five classes and takes every number from a `Thresholds` object. The loader refuses a `thresholds.yaml` that
is not marked frozen. Tested on synthetic systems of known class. The rule for choosing the numbers on the toy
model is still to be written down, before Phase 1 data exists.

**D18. First light on Inkling stayed inside D11 (mine).** The run reproduced published statistics and checked the
hooks; it also recorded descriptive quantities that fall out of the same captured states (routing overlap, state
change between passes, output at one, two and three passes). No trajectory was classified, no intervention was run,
and nothing was run above three passes. Predictions for four passes and for the research model were written into
`plan_revision_proposal.md` section 4a before any such run.

**D19. Jacobian spectra on CPU are slow and did not converge at the first setting (observed, Huginn).** With 12
eigenvalues requested, a 40-vector Krylov space and 15 restarts, Arnoldi on the per-position map took 5-7 minutes per
operating point on this CPU and stopped unconverged in three of six runs, returning 7 or 10 of the 12. Options for the
real runs: a larger Krylov space with a looser tolerance, or, since the per-position state is only 5,280-dimensional
for Huginn and 4,608 for Inkling, building the full Jacobian with batched products on a GPU and taking a dense
eigendecomposition, which gives the whole spectrum exactly. The second is the better default once a GPU is available.

## 2026-11-29 — Brian's answers

Five questions had been open since 2026-11-25. Each was put to Brian with a recommendation; his answer was "go with
your recommendations on all 5". What that settles, in the terms the recommendations were made in:

**D20. Plan revision approved (Brian; closes D5).** `plan_revision_proposal.md` is now the plan for Phases 1, 3, 4
and 5 on Inkling: cross-pass state `S_k = (b2[k], b3[k])`, two toy architectures, the message-necessity test, the
restated subspace tests. The brief is still not edited and still governs wherever the revision is silent.

**D21. Precision rule (Brian; closes D3).** "Full-precision weights only" is read as: the official checkpoint at its
pinned revision, in its native format; never GGUF, MLX or any other re-quantisation; every result states the precision
it was computed in.

**D22. Cloud budget (Brian).** Cap of **$50**, on Hugging Face Jobs (A100 80 GB at $2.50/h as the reference flavor).
Intended for the full-size comparison of the low-memory loader against stock transformers and for the first Phase 3
capture. Spend is logged in `compute.md` as it happens. Anything that would take the total past $50, and any use of
AWS, is a new ASK.

**D23. Variable-loop research model downloaded (Brian).** `thinkingmachines/TML-d24-varloop-research` at revision
`91a57fe2…`, 19.5 GB, `mtp.safetensors` excluded, to the Hugging Face cache on C:. The weights file's SHA-256
(`79e60b65c4f2a2a5acdb8e3c7b6994bf00da5477f45d18027afbfad752a64595`) matches the Hub's record. Nothing is run on it
before the threshold freeze beyond what D11 allows.

**D24. Run order (Brian).** The brief's order stands: toy models, then Huginn, then Inkling. No early look at a fourth
pass on Inkling. D11 stays in force until `thresholds.yaml` is frozen.

**D25. `first-light` merged into `main` (mine).** The branch existed only because the plan was unapproved. With D20
it is merged and work continues on `main`.

**D26. Threshold-selection rule written before toy data (mine, as promised in D11 and D17).** The rule is in
`thresholds.yaml` under `selection_rule`. In short: reference labels for toy trajectories come from an independent
2048-pass float64 run plus a perturbed twin (converged, cyclic, chaotic) or from construction (drifting); the
classifier sees only the first w passes in float32; each number is the grid value maximising balanced accuracy on
fitting runs, with held-out agreement reported; ties go to the setting that labels least. Probe "decodable" (selectivity
at least 0.5) and "beats the control" (larger than all of 20 matched random subspaces) are fixed in advance, not
fitted.

**D27. Phase 1 design (mine, within the approved revision).** Two toy architectures, both with one prelude layer, a
two-layer tied core and one coda layer:

- *T-iter* (Huginn-like): random initial state; each pass maps the previous state, concatenated with the prelude
  output, through an adapter and the core, ending in a norm. State: the core output, as in Huginn.
- *T-msg* (Inkling-like): every pass restarts from the prelude output; from pass 2 on, each core layer's input is
  merged, through a learned low-rank gate, with a message read by a learned query from the previous pass's two
  normalised block sums. State: the pair of block sums. A standard residual stream inside a pass replaces Inkling's
  block attention residuals; the cross-pass mechanism is the same.
- An untied transformer of equal effective depth as the baseline.

Tasks, each with exact ground truth:

- *ptr*: an in-context key-value table holding one random cycle on the nodes, a start node and a hop count; answer the
  node reached. Intermediates: the node after each hop.
- *par*: running parity of a bit string, with attention in every layer limited to the current and previous position,
  so a prefix parity can only arrive by rippling one position per layer.
- *add*: digit-wise addition, least significant digit first, same local attention, with carry chains made common by
  sampling. Intermediates: the carry into each digit and the pass at which a ripple can first deliver it.
- *cnt*: the pass counter. Target is (start + number of passes) mod 5 in one variant (a cycle by construction if it
  generalises) and start + number of passes, uncapped inside the trained range, in the other (a drift by construction).

Variants: fixed pass count; pass count sampled per batch with the same target at every count (Huginn-style, so the
answer must be reached and then held); untied. The counter task exists only with sampled counts. Local attention in
*par* and *add* is a deliberate constraint: without it a transformer can shortcut both tasks in one pass and there is
no multi-pass computation to probe.

Why these give ground truth: a table lookup needs an attention step, so the pointer after pass k cannot be recomputed
by pass k+1 from the input alone and must be carried; swapping it between prompts has an exactly computable effect on
the answer. Input-derived quantities (start node, hop count) are available again at every pass and are the negative
control for "stored". The counter is necessary by construction in *cnt*. A protected register (only the loop can write
and read it) would be the cleanest positive control for the four-condition scratch test, but it is Phase 5's first
experiment and Phase 5 has its own ASK, so it is not built here.

*[Pointer added 2026-12-05: D33 corrects the argument of D27 about what is stored in the pointer task.]*

**D28. Changes to the Phase 1 design after calibration runs (mine).** Calibration runs are throwaway training runs
used only to choose task sizes and step counts; no probe was run on them and none is kept. What they changed in D27:

- *Only the loop moves information.* Prelude and coda layers have no attention. With attention there, one pass of the
  pointer task already resolved four hops and there was no multi-pass computation to study.
- *One lookup per pass in the pointer task.* Only the second core layer attends. The table has 10 nodes and queries
  ask for at most 4 hops, so walking forward is always the shorter way round the cycle. A larger version (22 nodes,
  10 hops) did not leave chance in the budget available.
- *Parity and addition* keep both attention layers, so information travels exactly two positions per pass. The
  calibration models reach exactly that bound: after n passes every position within 2n is right and the rest are at
  chance. That makes "can this value exist yet" an exact ground truth for the probes.
- *The unbounded counter* is trained to 16 passes, not 32: it did not learn 32 in a comparable budget. Drift examples
  at longer windows therefore come from synthetic drift maps only.
- *Width 64, CPU training.* The workstation GPU was shared with another job and was slower than CPU cores for
  models this small.
- *"One hop per pass" is not a hard limit.* A model can load the whole 10-row table into its state with one
  attention step and resolve a further hop in the MLP, lossily: a calibration model answered 2-hop queries after one
  pass 73% of the time. Predictions for swap tests are therefore stated for every possible number of hops remaining,
  not for an assumed schedule.

**D29. Toy checkpoints are committed (mine; exception to D12).** The 38 toy checkpoints are 0.7 MB each and are the
exact systems the thresholds are fitted to; CPU training is not guaranteed to be bit-reproducible across machines.
They go in git with their hashes in `results/phase1/train_manifest.json`.

**D30. First cloud job (mine, inside D22's cap).** The full-size check of the low-memory loader runs stock transformers
in float32 on a CPU machine with 256 GB of RAM (`cpu-performance`, $1.90/h, 45-minute cap) instead of the A100 named in
D22: float32 against float32 isolates the loader, where an A100 could only hold the model in bf16 and would mix in
half-precision arithmetic; it is also cheaper. A bf16 run on a GPU is still needed before Phase 3 to know how far the
usual way of running the model sits from float32.

**D31. A metric bug found by a test (mine).** PyTorch's cosine clamps each norm at 1e-8, which shrinks the cosine of
small vectors towards zero. `update_cosine`, `consecutive_cosine` and `recurrence` used it. Fixed with a floor that only
guards exact zeros. The first-light summaries quote update cosines only for positions whose updates were far above
that floor (Huginn: relative steps of 1e-3 on states of norm 76), so no reported number changes; the raw arrays were
not recomputed.

**D32. Phase 3 runs the forward pass in float32, not bf16 (mine).** The brief allows a bf16 forward with float32
capture. Measured on six prompts, bf16 moves the largest logits by up to 0.6 and the output distribution by a KL of
up to 6e-3 relative to exact float32, while two independent float32 implementations agree to 8e-6
(`verification.md`). Small directions and step-to-step KLs are what this project measures, so the forward pass itself
should not add noise of that size. Float32 fits on an H200 (141 GB, $5.00/h) or runs on a 256 GB CPU machine
($1.90/h, a few seconds per prompt); the A100's throughput in bf16 (about 4,000 tokens/s) says an hour of H200 time
covers the capture. Bf16 stays available for anything throughput-bound, with a float32 spot-check next to it.

**D33. What "stored" means in the toy pointer task had to be corrected (mine).** D27 argued that the pointer after
pass k must be carried because pass k+1 cannot recompute it from the input. A preview on the first trained model
showed the argument is incomplete for a loop trained to give the same answer at every pass count. Such a model keeps
the whole chain of intermediate nodes in its state and refreshes every link at every pass: the first link from the
input, each later link from the one before. Swapping the state between prompts is then undone within as many passes
as the walk has hops, and it changes the output only when fewer passes remain than that. The exact prediction for a
swap is therefore "the node reached from the donor's link h - m by m hops in the receiver's table", with m the passes
remaining, and that is what the swap section reports for every m. The same preview showed a linear probe reading the
final node at 39% where the model's own output layers read it at 100%: the coda is not linear. The battery gained
per-link swaps and a small non-linear probe for that reason.


**D34. Which toy subspaces count as "known by construction" for the scratch test's cut-off (mine; written before the
full battery had run).** `thresholds.yaml` says the "much less" cut-off is fitted on toy subspaces whose status is
known by construction. Declared in the battery code before any model was probed: the antisymmetric subspace of the
Inkling-like toy (the output layers take b2 + b3 and cannot read it: much less, exactly) and the subspace a linear
probe for the final answer reads (expected to be read by the output layers: not much less). The preview on two
models (both seed 0, the fitting split) showed the second expectation can fail, because the output layers are not
linear and need not read the answer along the directions a linear probe finds. I keep the declared set for choosing
the cut-off, and report next to it a set with one case added after the preview: the symmetric subspace b2 + b3,
which is everything the output layers read of the state. A limit known before the fit: the only subspaces that are
scratch by construction have a ratio of exactly zero, so every cut-off on the grid accepts them and the tie rule
(smallest cut-off) is likely to decide. If it does, the summary says the cut-off was set by the rule and not by data.
One toy model did not reach the 98% bar (`par-untied-untied-s1`, 96%); it is an untied baseline, used for content
probes only, and is reported as unsolved.

**D35. How the scratch test's four conditions become a verdict (mine; written after the toy battery, before the
freeze and before any real-model data).** The brief lists four conditions and says each effect must beat the matched
random control; it does not say how. The rule now in `thresholds.yaml` (`selection_rule.subspace_tests.verdict`) and
in code (`scratch_verdict`): condition 1, input variance below that of every one of the 20 controls; condition 2,
variance after pass 1 or 2 above the candidate's own input variance (the controls are matched to the candidate in
loop variance, so they cannot be the comparison); condition 3, effect between passes above that of every control;
condition 4, effect after the last pass below the cut-off times the effect between passes and below that of every
control. This was written with the toy results in view, so it is a description of a procedure fixed before Huginn or
Inkling, not a blind pre-registration. On the toy it accepts one subspace (the one that is scratch by construction,
in one of four models) and no other.

**D36. Two re-runs for provenance, no change of method (mine).** The first threshold fit and the re-run of two battery
sections were recorded against a working tree with uncommitted output files. I committed everything and ran both
again from a clean commit, so the frozen numbers point at code that is in the repository. The first-pass outputs were
kept aside and compared; differences, if any, are stated in the Phase 1 summary. The Jacobian section gained the
long-run class and the step size of its prompt at each operating point (without them a spectrum cannot be read
against what the trajectory does), and the scratch section now keeps every control's measurements (the verdict needs
them).

**D37. Thresholds frozen on 2026-11-30 (mine, under D24).** `thresholds.yaml` now carries the values chosen by the
selection rule: tail 3, converged step 0.01, drift cosine 0.95 and step ratio 0.9, chaos rate 0.1 per pass, scratch
cut-off 0.05; recurrence lag 8, twin distance 1e-4, probe selectivity 0.5 and 20 controls were fixed in advance. The
fit was run three times (the second and third only to give the report a clean commit and file hashes that match the
repository) and gave identical numbers each time. From here on a change to the file is a recorded decision, with
results reported under both versions (LOOPMEM.md section 4). What the frozen classifier cannot do is listed in
`results/phase1/SUMMARY.md` (failure cases F3 to F6); none of those limits was fixed by changing the rule after
seeing the fit, and one reporting addition (which rules each trajectory meets) was made instead.

**D38. Phase 2 local pilot is a subset; Jacobian steps trimmed (mine).** The pilot (`configs/phase2_huginn_local.yaml`)
runs 42 prompts (6 per category, at most 48 tokens) to 512 recurrences on the workstation CPU, with the frozen
thresholds. One Arnoldi run of 600 Jacobian products takes 4 to 12 minutes here, so the pilot computes spectra at
recurrences 16 and 64 only, on one prompt per category; the plan's 4, 8 and 32 and the full prompt set wait for a GPU
run. The pilot can show whether the harness reproduces the published convergence picture; it has too few positions
to estimate a rate of 0.05 to 0.14% of tokens, and the replication note will say so.

**D39. Prompt set version 2 for Phase 3 (mine).** Version 1 has about 69k token positions under Inkling's tokenizer,
short of the 200k the brief asks Phase 3 to capture. Version 2 (`data/prompts_v2.jsonl`) keeps every row of version 1
unchanged and in place (the manifest carries the hash of those rows, equal to version 1's file hash) and adds four
categories under their own names: 300 prose passages of 250 to 350 words from the same six books, 200 stretches of
40 to 60 lines of standard-library code, 40 long repeats of one word, and 100 passages with their words shuffled.
No added prompt contains the text of a version 1 prose or code prompt, so held-out splits by prompt stay clean.
Measured with Inkling's tokenizer: 347,329 positions in all (longest prompt 817 tokens). Huginn runs keep version 1,
which the pilot already uses; whether the long prompts are also run on Huginn is left to the GPU sweep.

**D40. Phase 3 preparation written while the Huginn pilot runs; nothing run on Inkling (mine, under D24).** Code and
tiny-model tests only: the pass-counter probe and partial replay (plan revision step 4), routing interventions
(step 5), Jacobian spectra of the pass maps (step 6), tables for a run. Two design points settled by tests rather
than by taste:

- *Counter subspace.* On data with a known code, removing the directions a probe reads leaves the code linearly
  readable for several more rounds, while removing the span of the class-mean differences leaves a linear probe at
  chance in one step (equal class means are exactly the condition for that). The candidate subspaces are therefore
  the class-mean differences first, the probe directions second, and iterated probe removal is kept as a diagnostic
  only.
- *Space of the edit.* Subspaces are defined in the reader's view of the state (each block sum RMS-normalised),
  because that is all the next pass reads. The edited view is put back at the scale of the state it came from, so an
  empty subspace is an exact no-op.

**D41. Facts about Jacobian products on Inkling, found on the tiny model (mine).** (a) The library runs in float32
only: its routers cast to float32 and its expert kernel refuses float64. Jacobian products on Inkling are therefore
float32, which the brief allows; ARPACK is driven in float64 on top of them, with tolerances no tighter than about
1e-6. (b) The library's default expert kernel has no forward-mode derivative. The stock model is switched to the
library's reference expert loop around every product (`inkling_loop.reference_experts`), which gives the same
values to rounding; the low-memory loader has its own loop and needs no switch. Both loaders give the same products
(tested). (c) ARPACK keeps conjugate pairs together, so when a pair straddles the cut its last returned eigenvalue
can come from further down the spectrum. The Inkling code asks for one more than wanted and drops it. The Huginn
pilot was started before this was noticed and asks for exactly 8: in its tables the eighth eigenvalue of a run is
not reliable; the leading ones and the counts above 0.9 and above 1 are unaffected unless the count reaches 8.

**D42. Cache of decoded experts in the low-memory loader (mine).** Decoding one expert of the official checkpoint
takes about 0.2 s and was repeated on every use; it dominates a local forward. The store can now keep decoded
matrices up to a byte budget, dropping the one used longest ago. Values are identical with and without it (tested
bit for bit); only memory and time change. The local Phase 3 configs set 20 GB, which with the 9 GB the loader
holds fits the workstation once the Huginn pilot has finished. (The 20 GB did not fit: see D45.)

**D43. A prediction from the pilot, recorded before it is tested (mine).** Two of the first eight pilot prompts
converge far more slowly than the rest: the step of `code-0036` shrinks by about 0.98 per recurrence and that of
`shuffle-0088` by about 0.97, against 0.83 to 0.89 elsewhere, and against leading eigenvalues of 0.825 and 0.768 for
the one-position map at their last position. Huginn is causal, so the Jacobian of the whole-sequence map is block
lower triangular and its eigenvalues are those of the one-position maps, position by position (checked densely on a
tiny model of the same code, `tests/test_huginn_positions.py`). The slow mode therefore has to sit at one earlier
position, the first that is still moving late in the run. The pilot's per-position steps put it at position 36 of
`code-0036` and position 10 of `shuffle-0088`. Predicted leading eigenvalue modulus of the one-position map at
recurrence 256: 0.975 to 0.985 at position 36 and below 0.90 at position 35 of `code-0036`; 0.965 to 0.973 at
position 10 and below 0.955 at position 9 of `shuffle-0088` (the last is the least certain). The ranges are in
`configs/phase2_huginn_slow_modes.yaml`, committed with this entry before the run; the result is reported whichever
way it falls. If it holds, two things follow: the late decay of the step is a cheap estimate of a prompt's leading
eigenvalue, usable on every prompt of the full run; and Huginn has modes within 0.05 of the unit circle (the frozen
`jacobian_near_unit_circle`) that a Jacobian at the last position only does not see. The follow-up was started next to
the pilot and stopped before it had loaded the model: with the pilot holding 19 GB the workstation had about 5 GB of
commit left, too little for a second model process, which stalled without an error. It runs when the pilot has
finished. The predictions are unchanged; only `threads` and `low_priority` in the config were edited.

**D44. Subspace tests for Inkling written (Phase 3 step 7); nothing run on Inkling (mine, under D24).** Design
points, each settled by a test on a system with a known answer:

- *One implementation for both kinds of loop.* The clear, swap, latch and scratch-condition code that Phase 1
  validated on the toy models now takes the coordinates a subspace is defined in as an argument
  (`memory_tests.StateSpace`). The default is the raw state and gives the toy battery the same arithmetic as before.
  For Inkling it is the reader's view (D40): donors, projections and variances are all taken there. On a built loop
  whose passes read only the direction of the state, the tests in the reader's coordinates give the same numbers
  whatever the lengths of the states, and the raw-coordinate tests do not.
- *Mean ablation in the reader's view.* The donor is the mean reader's view of that pass over the fit prompts, not
  the view of a mean raw state. Edits and scores leave out the first position (its state does not depend on the
  prompt, and its view is far from the mean of the others).
- *Condition 4 on the last state.* The output layers read the last state at its own scale. The edit there replaces
  the subspace content of each normalised block sum and keeps the block's length, so the same subspace and the same
  donor serve conditions 3 and 4.
- *Conditions 1 and 2 are population statistics* and come from the stored states of the capture run (the prelude
  output laid out like a state for condition 1), not from the few prompts the model-based tests run on.
- *Matched controls at 4,608 dimensions.* The Phase 1 routine decomposes the covariance once per direction, hours
  for a 48-dimensional candidate. `matched_random_subspaces` decomposes it once and works in principal coordinates;
  it meets the same checks (dimension, orthonormality, variance matched direction by direction, forced choice
  visible in the overlap). The counter run keeps the Phase 1 routine.
- *Candidates read off the weights.* A cross-pass reader with query `q` weighs block 3 by a function of the view
  along `[-q; q]` only (checked against the library's own reader weights), so the 48 readers give a subspace of at
  most 48 dimensions. The gates read the message through rank-8 maps; their leading directions `w` are lifted to
  the state as `[w; w]`, because the message is a mixture of the two block views. Leading Jacobian directions enter
  as stored bases once the Jacobian run saves vectors; that is not written yet.
- *Swap donor.* Another held-out prompt, laid over the receiver's positions as in the message-necessity test. The
  output measure is how far the edited output moved from the receiver's own towards the donor's.

**D45. Workstation memory (mine).** With nothing of mine running, about 22 GB of the 48 GB is committed by the rest
of the machine. Two model processes do not fit next to each other (D43), and the low-memory Inkling loader (9 GB)
with a 20 GB expert cache would not fit either. The local Phase 3 configs now set the cache to 12 GB. Free memory is
checked before each local run and the cache set from it.

**D46. A second prediction, for the prompt that does not settle (mine).** `twohop-0155` ("The currency used in the
country where Pécs is located is the") is the ninth pilot prompt. Positions 10 to 14 never settle: the relative step
stays between 1% and 8% from recurrence 48 to 512, consecutive steps point against each other (cosine -0.45 to
-0.80 at position 10), the twin started 1e-4 away ends within 1e-5 of the trajectory, and the decoded top-1 token at
the last position does not change after recurrence 12. The classifier with the frozen thresholds labels four of the five positions cyclic and one
unclassified. Positions 1 to 9 settle like every other prompt. The picture is a small orbit around an unstable fixed
point of the one-position map at position 10, inherited by the later positions. If so, the Jacobian there has a
complex pair of eigenvalues at or just outside the unit circle whose angle is the angle by which the trajectory
turns per recurrence. Predicted at the mean state over recurrences 193 to 256: modulus 0.98 to 1.10, angle 1.9 to
2.6 radians; at position 9, modulus below 0.90. Added to `configs/phase2_huginn_slow_modes.yaml` and committed
before the follow-up has run on the model at all. The follow-up also measures the turning angle from every
recurrence of the last 32, which the pilot's records (18 reported recurrences) cannot give.

**D47. Causal half of the content experiment written (Phase 3 step 9); not run (mine, under D24).** For a value the
probes find decodable, the subspace transplanted is the one in which its class means differ at the last position
(the linear-erasure subspace, as for the pass counter in D40), not the probe's own directions. The edit is made at
the last position only, in the reader's view, with a held-out donor of another value; for two-hop questions the
donor asks the same relation, so the transplant has a definite answer to produce (the donor's). Reported next to
mean ablation of the same subspace, 20 matched random subspaces, and the transplant of the whole view at that
position as the ceiling. A prompt given its own content back is left exactly as it was (tested). Limits to state
with any result: the edit is at one position, so a value carried at another position is not tested; and the
subspace has as many dimensions as the value has classes less one, fitted on few prompts per class.

**D48. Step 10, the internal control, written; not run (mine; the replacement itself was approved with the plan
revision, D20).** The plan revision replaced the brief's dense-model baseline by internal controls: "the same
ablations applied to the depth-wise channel (`b1` as read by the core), and the research model at n = 1". The first
is now in the Phase 3 runner as `depth_reference`: each pass in turn starts from the mean prelude output (over the
same prompts and positions as the mean messages) at every position after the first, while the other passes and the
output layers read the real one. A pass reads the prompt through this channel alone, so the number is how much
output there is to lose at one pass; message necessity is then reported as a share of it, pass by pass. It is not a
like-for-like ablation of a subspace: the subspace version (the candidates of step 7 applied to `b1`) and the
research model at n = 1 are not written.

**D49. Mode-wise check and tables for the Jacobian run written (Phase 3 step 6); not run (mine, under D24).** The
spectra hold the routing at the selection of the operating point. To say up to what size of change that describes
the map, the run now also moves the state at one position along a leading eigenvector (real part, and imaginary
part for a complex pair) by 0.1% to 10% of its length, runs the pass again, and reports the response per unit of
change next to the Jacobian's prediction, with the share of experts at that position the pass no longer selects.
On the tiny model a change of 0.1% reproduces the prediction on unchanged experts (tested). The change is added
along the eigenvector; it is not a scaling of the state's own coordinate in the eigenbasis, which would need left
eigenvectors, and the state's coordinate along the direction is reported so the two can be related. The
directions are stored per prompt and position. Whether they are alike enough across positions and prompts to be
tested as one subspace in step 7 is a question for the real data.

**D50. The pilot starves its own swap test; a follow-up runs it on every pair of equal length (mine).** The pilot
pairs a prompt with an earlier one of the same token length that it still holds, and holds three. The three slots
filled with lengths 16, 40 and 15 within the first nine prompts, so later prompts of other lengths are neither
paired nor kept: one pair in the first fifteen prompts, where the six arithmetic prompts alone (13 tokens each)
could have given several. The pilot is left to finish as it is. `loopmem.runs.huginn_swaps` then runs the same
test (the same function) on ordered pairs within each group of equal length among the pilot's prompts: 58 pairs
among 34 prompts. Each prompt is run to recurrence 64 only, and its decoded top-1 there stands for its final
answer; the pilot's own pairs use recurrence 512. What is expected was written into the plan before any run
(section 4, Phase 2): the output follows the injected input and a swapped state is forgotten within about two
recurrences; a harness that finds stored memory in Huginn is suspect.

**D51. The pilot is stopped after its third round: 21 prompts, three per category (mine; changes D38).** The
workstation holds one model process at a time (D45), so every hour of the pilot is an hour in which the follow-ups
(D43, D46, D50), the replication note and the local Inkling pilots wait. The first two rounds carry everything
that is run once per category (perturbation tables, Jacobians); rounds 4 to 6 would add trajectories only, about
650 more positions in about four hours. That is too few either way to estimate a rate of 0.05 to 0.14% of tokens,
which needs the full prompt set on a GPU. The prompts are taken in rounds so that a run cut short is balanced. The
note is written on the 21 prompts and says so; the remaining 21 can be added later with the same config, which
resumes from the prompts on disk, and the tables regenerated.

*[Pointer added 2026-12-05: D52 amends D51: the pilot ended at 19 prompts.]*

**D52. The pilot ended at 19 prompts, not 21; two more predictions recorded (mine; amends D51).** Shortly after 08:01
on 2026-11-30 Claude Code stopped the pilot because the machine was critically short of memory. The pilot held
about 20 GB; test suites that I ran next to it took what was left. Its 19 records are complete and parse (three
prompts in five categories, two in the two control categories); the prompt it was on is lost. It is not restarted
without Brian asking: the note is written on the 19 prompts, and no test suite is run next to a model process
again. The prompts finished since D46 show the two other behaviours the Huginn paper describes, each at one
position and everything after it:

- `prose-0048` flips. From position 26 on the state alternates between two values from recurrence 32 to 512: the
  cosine between consecutive steps is -1.00 and the step stays at 10% of the state at position 26. The twin ends on
  the same cycle. The frozen classifier labels the four positions with a step above 1% cyclic and the fourteen
  with a smaller, equally persistent step converged, because its convergence rule is a step below 1%.
- `arith-0020` slides. From position 8 on consecutive steps point the same way (cosine about 0.9) and shrink by
  0.985 per recurrence; the step is still 4e-5 at recurrence 512.

Predicted for the one-position map, and added to `configs/phase2_huginn_slow_modes.yaml` before the follow-up has
run on the model: at position 26 of `prose-0048`, at the mean state over recurrences 193 to 256, a negative real
leading eigenvalue of modulus 1.0 to 1.5, and below 0.97 at position 25; at position 8 of `arith-0020`, at
recurrence 256, a positive real leading eigenvalue of 0.980 to 0.990, and below 0.90 at position 7. Together with
D43 and D46 that is five prompts and ten positions, each with a range stated in advance.

**D53. The ten predictions scored: eight held, two missed; one check added afterwards (mine).** The prediction run
(`results/phase2/slow_modes_v1`, D43, D46, D52) finished on 2026-11-30. Leading eigenvalue of the one-position map,
found against predicted:

| prompt | position | predicted | found | |
|---|---|---|---|---|
| `code-0036` | 36 | modulus 0.975 to 0.985 | 0.979 (a complex pair, angle 0.26) | held |
| `code-0036` | 35 | below 0.90 | 0.869 | held |
| `shuffle-0088` | 10 | 0.965 to 0.973 | 0.968 (real, positive) | held |
| `shuffle-0088` | 9 | below 0.955 | 0.762 | held |
| `twohop-0155` | 10, at the mean state | 0.98 to 1.10, angle 1.9 to 2.6 | 1.027, angle 2.34 | held |
| `twohop-0155` | 9 | below 0.90 | 0.801 | held |
| `prose-0048` | 26, at the mean state | negative real, 1.0 to 1.5 | negative real, 0.873; Arnoldi not converged | **missed** |
| `prose-0048` | 25 | below 0.97 | 0.809 | held |
| `arith-0020` | 8 | positive real, 0.980 to 0.990 | a complex pair, modulus 0.986, angle 0.37 | **missed** |
| `arith-0020` | 7 | below 0.90 | 0.804 | held |

The two misses differ in kind. On `arith-0020` the modulus is inside the range and the angle is not: the state
spirals in, it does not slide. That error was mine when predicting: a cosine of 0.9 between consecutive steps is
itself a turn of about 0.4 radians, and the late steps do turn by 0.38. On `prose-0048` the picture behind the
prediction is in question: a state that flips for ever between two values was taken to sit around a fixed point
that repels, and the eigenvalue found at the midpoint says it attracts. That estimate is the only one of the run
that did not converge.

An eigenvalue is a statement about what the map does near a point, which can be tried without a Jacobian.
`loopmem.runs.huginn_midpoint` starts the model at the mean state, and at points on the way from there to the
orbit, and follows it, on `prose-0048` and, as the case where the eigenvalue came out as predicted, on
`twohop-0155`. It was designed after the scores above were known, so it tests nothing in advance, and the note
says so. What each outcome would mean is written in `configs/phase2_huginn_midpoint.yaml` and committed with this
entry before the run: on `twohop-0155` the state should leave the mean, the step growing by about 1.03 per
recurrence, and rejoin the orbit; on `prose-0048`, settling to a fixed point with steps that flip and shrink by
about 0.87 would mean the eigenvalue was right and the cycle coexists with a fixed point that attracts, and a
return to the cycle would mean the eigenvalue found at the mean does not describe the map there.

**D54. The check of D53: started at the mean state, both prompts go back to their orbit; one more measurement
(mine).** `results/phase2/midpoint_v1`, run on 2026-11-30 with the config as committed in D53 (its manifest and log
are kept as `manifest_followed_runs.json` and `run_followed_runs.log`).

- `twohop-0155`, position 10. From the mean state the step grows by 1.037 per recurrence over recurrences 8 to 40,
  each step turned by 2.31 radians from the one before, and the state is on the orbit by recurrence 128. The
  eigenvalue found at the mean (modulus 1.027, angle 2.34) describes what the map does there.
- `prose-0048`, position 26. From the mean state the first step is 1.6% of the state; the steps flip (cosine -0.82,
  then -0.95, then -1.00 from the ninth on) and grow, and the state is within 1e-4 of the two-state cycle by
  recurrence 24. Starts a quarter and half of the way to the cycle end the same way. No start settled. The
  eigenvalue found at the mean (negative, modulus 0.873) does not describe what the map does there: the second
  reading of D53.

These runs cannot say why. Either the Arnoldi run, which had not converged, missed the leading eigenvalue, or the
Jacobian is right about displacements small enough and the map is not linear at the scale that matters: one
recurrence moves the mean state itself by 1.6% of its length, a third of the way to the cycle's states (5.2%), so
the mean is not near a fixed point in any linear sense. One Jacobian product separates the two.
`huginn_midpoint` now also moves the state at the mean along the unit direction to the orbit state (for the cycle,
the direction of the flip) by 0.1% to 10% of its length, applies the map at that position, and reports the response
per unit of displacement next to the Jacobian's product with the same direction. Readings, written before the run:
a product whose component along the direction is beyond -1 means the Arnoldi estimate missed the leading
eigenvalue; a component between -1 and 0, with a response beyond -1 at displacements of a few percent, means the
Jacobian is right and silent about the cycle. On `twohop-0155` the response at 0.1% should equal the product; that
is the mode-wise check of D49, made for Inkling, on a real model for the first time.

**D55. The measurement of D54, and the Phase 2 note (mine).** At the mean state of `prose-0048`, position 26, the
Jacobian's product with the flip direction has a component of -0.961 along it (length 0.963): the second reading
of D54, the Jacobian is inside the unit circle there and silent about the cycle. A displacement of 0.1% of the
state comes back as the product says (to 0.7%); at 1% the response differs by 6 to 7% and on one side reaches
-1.00; at 5%, the distance of the cycle's states, it is -0.82 on one side and -1.18 on the other. Something D54
did not foresee also shows: the product along the flip direction is larger in modulus than the leading eigenvalue
the unconverged Arnoldi run reported (0.873), and the direction is close to an eigenvector, so that estimate was
probably low as well. On `twohop-0155` the response at 0.1% equals the product to 0.4%: the comparison built for
Inkling (D49) works on a real model. Consequences, written into the note: an eigenvalue from an Arnoldi run that
did not converge is left out of any claim; and the size of displacement up to which a spectrum describes the map
is measured on Inkling, not assumed (on Huginn: good to 1% at 0.1% of the state, off by 3 to 7% at 1%).

The replication note is `results/phase2/SUMMARY.md`. It is written on the 19 prompts of the pilot and says what
the full run still has to settle: the rate of positions that do not settle, with the published detector next to
ours; whether a bf16 forward pass explains the published step size at recurrence 32; spectra at every position
for a sample of prompts. With the note written, the order of D24 allows the local Inkling pilots.

**D56. The first local Inkling pilot was stopped for low memory after 14 minutes and is not restarted; the loader
no longer maps the checkpoint (mine).** With the Phase 2 note written, the capture and message-necessity pilot
(`configs/phase3_inkling_local.yaml`) was started at 11:14 on 2026-11-30 with a 6 GB expert cache, sized from the
23.9 GB of commit then free. It computed the mean messages over 21 prompts (13 minutes; 38 s per three-pass
forward) and was stopped by Claude Code shortly after 11:28, because the machine was critically short of memory.
No prompt record had been written. `raw/message_means.npz` is on disk and is reused by a later run. The pilot is
not started again without Brian asking.

Probable cause, not measured because the process was gone: the loader memory-mapped the 19.5 GB checkpoint. A
mapped page, once read, stays in the process's working set, so over 63 passes on 21 prompts the working set grows
towards the size of the file, on top of 6.4 GB of dense weights and the cache. The 9 GB recorded on 2026-11-25 was
taken after one short forward. Sizing the run from free commit missed this, because mapped file pages are not
committed memory.

Changed, without running the model:

- The expert store reads an expert's bytes with an ordinary read. The pages then sit in the system's file cache,
  which the system gives up when memory is short. The values are the same as through the map (tested).
- The runner logs the memory of the process and of the machine after loading, after the means and after every
  prompt, and ends itself between prompts when less than a floor is left (5 GB in the local config), so that what
  is on disk is complete.

Whether the map was the whole cause is known only when the pilot is run again. At 38 s a forward the pilot as
configured needs 5 to 14 hours on this machine, about three quarters of it the position tests with their 20
control sets per class.

**D57. In the local pilot the positions test runs on one prompt per category (mine).** The test of
low-information positions costs 42 edited runs per class of positions and prompt, about three quarters of what a
prompt costs. The local config now gives it to the first prompt of each category instead of the first three
(`positions.prompts_per_category: 1`); each still gets the 20 control sets. Message necessity, the depth-wise
reference and the routing tests stay on three prompts per category. That roughly halves the pilot. The full
capture on a GPU keeps the test on every prompt that gets the necessity test.

## 2026-11-30 — Brian's answers on the cloud route and the licence

**D58. The rest of Phase 2 and Phase 3 run on Hugging Face Jobs; the repository is licensed Apache 2.0 (Brian).**
Asked whether the Hugging Face GPU route was the recommendation, and told yes, Brian answered: "ok go ahead with
the hf plan, i'll make the repo public but would and apache 2.0 license be appropriate? I wanted to move to those
from MIT". Acted on as follows.

- The private dataset repo `bshepp/loop-mem-runs` was created. It holds an archive of each commit a job runs
  (`code/<commit>.tar.gz`) and the outputs (`runs/<run_id>/`). A job carries the Hugging Face token as a job
  secret, to read and write that repo.
- The cap stays $50 on Hugging Face Jobs (D22). Anything past it, and any use of AWS, is a new ASK.
- The local Inkling pilot is not restarted and the remaining 23 Huginn pilot prompts are not run locally (D56).
- Licence: Apache 2.0 fits, and the repository had no licence file. Both models and transformers are Apache 2.0,
  and the expert decoder follows transformers' code. `LICENSE` and `NOTICE` were added. `NOTICE` names what the
  licence does not cover: the prompt sets contain public-domain book text and excerpts of the CPython standard
  library, which stay under the PSF licence (`data/LICENSE-CPython.txt`).
- Before the GitHub repository is made public, one sentence of `LOOPMEM.md` is Brian's to decide about (decided on
  2026-12-01: D74). The brief is not edited without asking. A scan of the tracked files and of the history found
  no tokens or keys.

**D59. The Huginn run on a GPU: what is run, and what I expect, written before any of it has run (mine).**

What is run, in this order, each from its own config:

1. `configs/phase2_huginn_gpu_smoke.yaml`: the first 14 prompts of the workstation pilot with the pilot's
   settings, on an A10G in float32. Tests the job pipeline and the device.
2. The full run: every prompt of `data/prompts_v1.jsonl` (1,827 prompts, 70,648 tokens under Huginn's tokenizer,
   at most 209 a prompt), 512 recurrences, float32, the frozen thresholds. The pilot's sections, with the
   perturbation table and the Jacobian eigenvalues on more prompts and at recurrences 4, 8, 16, 32 and 64.
3. A subset in bf16, trajectories only: the question is the size of the step at recurrence 32.

New in the runner: the model runs on a GPU and, for item 3, in bf16, with the statistics on a float32 copy of the
states and Jacobian products refused in half precision; the relative step and one minus the cosine to the states
after 128 and 512 recurrences are kept for every recurrence and position (`series/<prompt>.npz`). The published
detector (Blayney et al., arXiv 2604.11791; code at github.com/HughBlayney/looped-mechanistic-analysis, MIT,
read at commit 3429a8d) works on that cosine: over the last 32 of 128 recurrences, a token is a fixed point when
at least 90% of them have a cosine to the final state of 0.95 or more. It is applied afterwards to the kept
series, next to our classifier. Their runs load the model in bf16 and use GSM8k questions in the chat template;
ours are float32 on our own prompts, so three things still differ after this run: prompts, precision, and (for
their per-example figure) the length of an example.

Predictions, with what each outcome would mean:

- **G1, device.** On the 14 prompts the GPU gives the pilot's class at every window and position, and the same
  relative step to within 1% wherever the pilot's step is above 1e-3. If classes differ at more than 1% of
  positions, the result depends on the device and that is explained before the full run is read.
- **G2, how many positions do not settle, our classifier, window 512.** Between 0.5% and 4% of positions (pilot:
  9 of 575, 1.6%), in between 3% and 31% of prompts (the pilot's 95% interval). Below 0.2% of positions: the
  pilot's two prompts were unrepresentative, and the published rate holds under our classifier as well. Above 4%:
  the longer prompts of the full set settle less often; to be checked against length.
- **G3, the published detector on the same runs.** It calls at most 0.3% of positions something other than a
  fixed point (published on their prompts: 0.05 to 0.14%), and it calls a fixed point at least 80% of the
  positions our classifier leaves unsettled at 128. If instead it finds 1% or more, the gap to the published rate
  is not the detector, and what remains is the prompts and the precision.
- **G4, the step at recurrence 32.** The mean relative step over all positions is between 0.002 and 0.008
  (pilot: mean 0.0042, median 0.0024), still well under the published 0.019.
- **G5, bf16.** In bf16 the step stops shrinking at a floor that float32 does not have: at recurrence 128 and
  later the median step is above 1e-3 where float32 is below 1e-5. But the mean at 32 stays under 0.010, so bf16
  alone does not account for 0.019. If the bf16 mean at 32 is between 0.013 and 0.029, it does account for it.

Found after the predictions were committed, while reading the authors' notebook: it sets the closeness to 0.01,
where the paper states 0.05. G3 is scored at 0.05 as written; the tables give both.

The re-implemented detector is tested on series whose label can be worked out by hand. Running the authors' own
function on random series for comparison was attempted and blocked by the session's permission check (it executes
downloaded code), so that comparison has not been made.

**D60. The first Inkling pilot runs on a cloud CPU machine in float32, before any GPU port (mine, under D58).**
The Phase 3 runners were written and tested on the CPU; they are not yet device-independent (the Huginn runner
needed changes in a dozen places). The stock model in float32 needs about 106 GB, which one A100 does not hold;
a `cpu-performance` machine (32 vCPU, 256 GB, $1.90/h) does, and ran a three-pass forward on 5 to 28 tokens in 2
to 7 s on 2026-11-29. So the capture and message-necessity pilot (`configs/phase3_inkling_cloud_cpu.yaml`: the
workstation pilot's prompts and settings, stock loader) runs there unchanged: exact float32, no new code, first
numbers on the real model. Expected: one to two hours, $2 to $4. The full capture (thousands of forwards on
`data/prompts_v2.jsonl`) is not practical at that speed and waits for the runners to be made to run on a GPU.
The pilot runs while the Huginn GPU run does; the Phase 2 note exists, which is what D24 and D55 required.

**D61. The full Huginn run is restarted with the twin in the same batch (mine).** On the L40S the first job took
16 to 18 s for a prompt of 13 to 58 tokens once the Jacobian prompts were done, against 23 to 32 s on the A10G
of the short run: faster, but the whole set would have taken about 7 hours ($12.60), and the job's limit of 4
hours would have ended it near the halfway mark. Two thirds of a prompt's time is its two trajectories of 512
recurrences. They are now run as one batch of two (`trajectory.twin_in_batch`): the two rows do not see each
other, and on sequences this short a GPU does a batch of two in little more time than one. On the small model
on the CPU the batched pair equals the two separate runs to 1e-4 and gives the same classes (tested). On the real
model the check is the full run itself: the 19 prompts of the workstation pilot are in it, most of them after the
restart, and are compared with the pilot when it ends. Every record now carries `twin_in_batch` and the device.
The first job (`6b0e806754072e8b7174560f`) was cancelled at 09:01 UTC, just after an upload, with 59 prompts
in the repo; the restart (`6b0e8d046c5d61fff192f0ab`) keeps those records and has a limit of 5 hours.

**D62. The Phase 3 pilots ran in the cloud on 2026-12-01; what was decided along the way (mine, under D58 and
D60).** Six runs on `cpu-performance` machines, stock loader, float32: capture and necessity (42 prompts), pass
counter (7 replayed), subspace tests (3 prompts), capture for the content probes (942 prompts), transplant (6
receivers per value), Jacobian (3 prompts); the content probes were fitted on the workstation from the capture,
with no model. Each used the settings of the local pilot config written for it before any run; only the loader,
the thread count and the folders differ. Results and verdicts: `results/phase3/SUMMARY.md`.

- The order the plan gives (steps 1 to 4 first) was kept for what depends on what; the content capture and the
  Jacobian run, which depend on nothing, ran alongside.
- The runner's stock-loader path had never been run and failed on the first try (it asked `AutoModelForCausalLM`
  for a config that class does not map). It now loads the model class by name, with a test.
- The Jacobian run kept the pilot's limit of 100 products per Arnoldi run, because a product takes seconds on a
  CPU. Eleven of twelve runs did not converge. After Phase 2 (D55) an unconverged eigenvalue is not a claim, so
  the note uses one spectrum, the singular values (which ARPACK returns only when converged) and the mode-wise
  check.
- The transplant of the arithmetic carry could not have shown a transfer: in all six pairs the donor's first
  answer token is the receiver's own. The pairing has to choose donors whose answer differs. Not rerun.
- Nothing was run above three passes or on the research model. The plan lists a fourth pass under step 4; it is
  extrapolation and its predictions are written (plan revision, section 4a). It waits for a GPU and for Brian's
  word on the budget.
- One finding of Phase 2 bears on how Phase 3 is run at scale: in bf16 Huginn's step stops shrinking near 0.013
  (`results/phase2/gpu_bf16_v1`). An A100 holds Inkling only in bf16. The full capture should run in float32,
  which needs a GPU with more memory than the model's 106 GB or the low-memory loader moved onto a GPU.

*[Pointer added 2026-12-05: D70 corrects one explanation of D62: the carry transplant could not have shown a transfer because the answer measure scores a space, not because of the pairing.]*

**D63. One prompt of the full Huginn run has two end states; a run from several initial states, with what I
expect, written before it (mine, under D58).**

What was seen. The full run ended at its time limit with 1,712 of 1,827 prompts (the last 115 are being run by a
resumed job, `6b0ed5166c5d61fff1933350`). 214 of the 1,712 were also started from a second initial state. In 208
the two runs end within 0.1% of each other at every position. In five, the positions that differ are ones still
moving at recurrence 512 (orbits). In one, `prose-0253` (47 tokens), both runs are settled (last step 1.8e-6 or
less in the first; distance between the two constant to four digits from recurrence 96 to 512) and from position
26 to the last they are settled at different states: 1.02 of the state's length apart at position 26, 0.13 at the
last, alike to 3e-6 before 26, with a different top-1 token. The two runs come within 0.13 of each other at
position 26 by recurrence 8 and then part. The published account (Geiping et al.) is that the end state does not
depend on the initial state, and the Phase 2 note says `[replicated]` on five prompts. This is one counterexample
in 214, found with two starts a prompt, which finds a prompt with two outcomes at most half the time.

Why it matters here. An end state that depends on the start is one bit the loop keeps for as long as it runs: the
kind of thing Q2 asks about, on the model where the swap tests said "recomputed". And it bears on Q1: the loop
has more than one attractor for the same input.

What is run: `configs/phase2_huginn_seeds.yaml` with a new runner, `loopmem.runs.huginn_seeds` (tested on a map
with two known end states). `prose-0253` from 32 initial states; then the first 350 prompts of the full run's
order from 4 each. Seeds 0 and 1 are the full run's two. For any prompt with two settled end states more than 1%
apart: the leading eigenvalues of the one-position map at the first position where they differ, at each end
state; starts on the line between the two; and starts mixed from the two initial states. The plan asked for
several initial states per prompt and the full run had two on every eighth, so this also fills that gap. Cost
limit: 1.5 h on an L40S, $2.70.

Predictions.

- **S1, the observation repeats.** Seeds 0 and 1 on `prose-0253` again end alike before position 26 and apart
  from it on, 0.9 to 1.1 of the state's length at 26. If they end alike, the outcome changed with the batch the
  run was in, which means with rounding: the start is then that close to the boundary between the two outcomes,
  and the 32 starts still say how the outcomes divide.
- **S2, two end states, both common.** Over 32 starts the settled end states at position 26 fall into exactly two
  groups, the smaller reached by at least 4. A third group, or a smaller group under 4, is a miss.
- **S3, both attract.** The leading eigenvalue of the one-position map at position 26 has modulus 0.85 to 0.91
  at the first run's end state (its step there shrank by 0.88 per recurrence between 48 and 64) and below 0.95 at
  the other.
- **S4, one boundary on the line.** Starts on the line from one end state to the other end at the first up to
  some share of the way and at the second beyond it, with no third outcome, and the change is between shares 0.3
  and 0.7.
- **S5, what decides (weak; I give it 60%).** The outcome at position 26 follows the initial state before
  position 26, not the one at it. The one-position map forgets its own start by about 0.65 per recurrence, while
  the two runs part between recurrences 8 and 16, when the earlier positions are still 4 to 25% apart. The two
  mixed starts that differ only after position 26 have to end alike, because Huginn is causal; if they do not,
  the procedure is wrong.
- **S6, how common.** Of the other prompts, between 1 and 10 show two settled end states. Basis: 1 of 214 with
  two starts; four starts find a half-and-half prompt 88% of the time against 50%. None: `prose-0253` is rarer
  than one in a few hundred. More than 10: the published path independence fails on a noticeable share of
  ordinary prompts.
- **S7, orbits do not depend on the start (weak; 70%).** Fewer than 3 prompts have a position where some starts
  settle while others keep moving by more than 0.1% a recurrence.

**D64. The full Huginn run is complete; the predictions of D59 scored, and what was decided along the way (mine,
under D58).** All 1,827 prompts, 68,821 positions, float32, on an L40S: 60 prompts by the first job, 1,652 by the
restart up to its 5-hour limit, and the last 115 by a resumed job (19 minutes, about $0.58). I resumed without
asking: it is the same run under the same approval, and it puts the rates on the whole prompt set instead of a
part of it that was short of two-hop prompts (59 of the 115 missing ones). Numbers:
`results/phase2/gpu_v1/d59_scores.md`; the note: `results/phase2/SUMMARY.md`.

| | Predicted | Found | |
|---|---|---|---|
| G1 | the GPU repeats the pilot on 14 prompts | same class at 436 positions and eight windows, steps within 0.1% | held |
| G2 | 0.5 to 4% of positions unsettled at 512, in 3 to 31% of prompts | 1.28% (0.94 to 1.67%), 7.1% of prompts | held |
| G3 | the published detector flags at most 0.3% and calls at least 80% of our unsettled positions fixed points | 0.08%; 97.5% | held |
| G4 | mean step at 32 between 0.002 and 0.008 | 0.0049 | held |
| G5 | bf16 has a floor above 1e-3 where float32 is below 1e-5 | 0.0129 against 1.3e-6 | held |
| G5 | the bf16 mean at 32 stays under 0.010 | 0.0153 | missed |

- The miss matters more than the hits: bf16 does account for most of the published 0.019 at recurrence 32. I
  had guessed that the rounding floor would be a few times 1e-3.
- The 19 pilot prompts in the full run, 15 of them with the twin in the batch, give the pilot's classes, steps
  and decoded tokens. That is the check on the real model promised in D61.
- The scoring tool's interval for a share of positions treated positions as independent. It now resamples
  whole prompts, which makes the interval for G2 four times wider (on the first 1,712 prompts, 0.95 to 1.68%
  instead of 1.21 to 1.38%). No verdict changes. The tool also counts the positions still moving at the last
  recurrence by step size, and where two starts of one prompt end apart.
- The published detector was also applied to the bf16 run: it flags the same three prompts as in float32 on
  the 210 prompts both runs have.
- A figure was added for the precision result (`results/phase2/gpu_bf16_v1/step_by_precision.png`,
  `loopmem.runs.plot_huginn_precision`).
- The run from several initial states (D63) was moved from an L40S to an A10G after 16 minutes in the queue.
  Its runner holds two states per run, so memory is not the constraint. Time limit 150 minutes, $2.50 at most.

**D65. The run from several initial states is complete; the predictions of D63 scored (mine, under D58).** 351
prompts on an A10G in float32, 256 recurrences: `prose-0253` from 32 starts and the first 350 prompts of the full
run's order from 4 each (job `6b0edabc54072e8b7174b576`, 76 minutes, about $1.27). Tables:
`results/phase2/seeds_v1/tables.md` and `d63_scores.md`; the note: `results/phase2/SUMMARY.md`.

| | Predicted | Found | |
|---|---|---|---|
| S1 | the two starts of `prose-0253` again end alike before position 26 and 0.9 to 1.1 apart at it | alike before; 1.016 apart | held |
| S2 | exactly two settled end states over 32 starts, the rarer reached by at least 4 | two; 23 and 9 starts | held |
| S3 | both attract: leading eigenvalue 0.85 to 0.91 at the first run's end state, below 0.95 at the other | 0.835 and 0.849 | both attract: held; the range: missed by 0.015 |
| S4 | one boundary on the line between them, between shares 0.3 and 0.7 | one, between 0.50 and 0.55 | held |
| S5 (60%) | the outcome follows the initial state before position 26 | it follows neither part alone | missed |
| S6 | 1 to 10 of the other prompts have two settled end states | 3 of 350 | held |
| S7 (70%) | fewer than 3 prompts where some starts settle and others keep moving | 3 | missed |

- The counts. 302 of 351 prompts end at one state from every start. 4 have two settled end states
  (`prose-0253`, `prose-0119`, `arith-0170`, `code-0073`). In 3, all shuffled text, one start settles and others
  still move at recurrence 256. In 30 no start settles at some position. 12 are slow.
- All eight leading eigenvalues at the pairs of end states are inside the unit circle (0.809 to 0.930), from
  converged Arnoldi runs: these are pairs of stable fixed points. In three of the four prompts the top-1 token
  differs between the two; in `arith-0170` it is the answer's first token, right from two starts and wrong from
  two.
- S5. What I predicted for `prose-0253` is what the three prompts found later do, and not what `prose-0253`
  does. It is scored on the prompt it was written for: missed.
- S7. The count at recurrence 256 is 3, so it missed. The full run followed the first start of each to 512: in
  `shuffle-0091` that start has settled by recurrence 384, and in `shuffle-0055` its step is still shrinking at
  512. So the three do not show an orbit that depends on the start; the count was the prediction, and a run of
  256 recurrences cannot tell the two apart.
- Not predicted, looked at afterwards: the differences between the two end states point in unrelated directions
  in the four prompts (cosines -0.02 to 0.03). The two end states are 0.713 of the state's length apart in two of
  the four prompts; not explained.
- A scoring tool was added, `loopmem.runs.huginn_seeds_scores`, so that every number in the note's section comes
  from a generated table (`d63_scores.md`). It reads the full run's records for the same prompts.
- The per-prompt records of the full run (1,827 JSON files, 170 MB, about 50 MB compressed) are committed, as
  those of the smaller runs were, so that the tables can be regenerated from the repository. The kept series
  (`series/*.npz`, 282 MB) stay in the runs repository on Hugging Face only.
- Phase 2 against the plan: done except Jacobian spectra at every position for a sample of prompts. Spend so
  far about $25.98 of the $50.

**D66. Phase 3 moves to a GPU in float32: a check run, then the full capture; what I expect, written before
either has run (mine, under D58).**

Authority and money. D58 covers Phase 3 on Hugging Face Jobs inside the $50 cap. $25.98 is spent. On 2026-12-01
Brian was told that this step would use a good part of what is left; no answer has come, the cap is unchanged,
and the step goes ahead inside it. Limits for this decision: the check run 30 minutes ($2.50 at most), the full
capture a time limit set from the check run's speed and no more than $10. Anything past the cap stays a new ASK.

Hardware. One H200 (141 GB, $5.00/h), the only single GPU on Hugging Face Jobs that holds the stock model in
float32 (about 106 GB). A cheaper GPU would mean bf16, which Phase 2 showed puts a floor of about 1% under a
step on Huginn, and which D21 rules out for analysis.

Code. `loopmem.runs.inkling_phase3` no longer assumes the CPU: the model, the states and the intermediate
tensors stay on the model's device, saved arrays are moved off it, means and donor states are moved onto it
where used. A test runs one prompt with every test switched on from the same small model on the CPU and on a
GPU and compares every array (it ran on the workstation's GPU). `loopmem.runs.inkling_compare` sets two runs
against each other array by array.

What is run.

1. Check run, `configs/phase3_inkling_gpu_smoke.yaml`: the 42 prompts and the settings of the CPU pilot
   (`cpu_v1`), compared with it.
2. Full capture, `configs/phase3_inkling_gpu.yaml`: all 2,467 prompts of prompt set version 2 (about 347k
   positions; the pilot had 1,265, none in a prompt longer than 48 tokens). Per position: the per-pass metrics,
   the decoded output at each pass count, the channel quantities, the routing. Full states at a seeded tenth of
   the positions. Necessity, routing and depth tests on the first 20 prompts of each of the 11 categories; the
   position tests on the first 5. The mean messages come from the first 110 prompts, which are among the tested
   ones, as in the pilot.

Predictions for the check run, against `cpu_v1`. If H2 to H5 fail broadly the full capture does not start.

- **H1.** On every prompt the driver's logits are within 1e-3 of the library's forward on the same device (on
  the CPU the difference was exactly 0).
- **H2.** The top-1 token at every pass count and position is the CPU's in at least 99.5% of the 3,921 entries.
- **H3.** The experts chosen at a pass, layer and position are the same set in at least 99.9% of the 47,052
  entries. I expect a few to differ, not none: the Jacobian pilot found choices that flip when the state changes
  by 0.1%, and two devices round differently.
- **H4.** The relative step agrees: median relative difference under 1e-4, and within 1% at 99% or more of the
  entries.
- **H5.** The necessity KL, per position: beyond 1% of the CPU's value at under 2% of the entries above 1e-3
  nats.

Predictions for the full capture. The pilot's numbers are from 42 short prompts; these say which of them I
expect to hold on 2,467 prompts that include long ones.

- **C1, the hooks do not interfere.** On every prompt the driver's logits are within 1e-3 of the library's
  forward.
- **C2, Goodfire's statistics.** The mean weight the cross-pass readers put on block 3 is between 0.65 and 0.95
  for each of the four reader groups and both reading passes (pilot: 0.71 to 0.90). Coordinate 2027 of block 3
  has a mean between +28 and +37 after pass 1 and after pass 2 (published +32.4) and a negative mean after pass
  3; it is positive at 99% or more of positions after passes 1 and 2 and at under 30% after pass 3 (pilot: 16%).
- **C3, no approach to a fixed point.** The median relative step from pass 2 to 3 is larger than from pass 1 to
  2, overall and in every category. Overall medians: 0.40 to 0.55, and 0.85 to 1.05 (pilot: 0.46 and 0.95).
- **C4, message necessity.** Mean message for all four readers: 0.08 to 0.25 nats read by pass 2 and 0.4 to 0.9
  read by pass 3 (pilot: 0.137 and 0.604). Another prompt's messages read by pass 3: 1.8 to 3.2 (pilot: 2.47).
  At pass 3 the mean message costs at least 4 times what the mean prelude output costs (pilot: 8.2 times). No
  single reader group reaches half of the four together at pass 3.
- **C5, routing.** Consecutive passes share 0.55 to 0.75 of their experts at a layer and position (pilot: 0.67
  and 0.63). Forcing pass 1's experts on the later passes costs 0.04 to 0.2 nats (pilot: 0.083), less than the
  mean message at pass 3.
- **C6, low-information positions (the brief's prediction 4).** At punctuation, the mean message costs more
  than all 20 of its random control sets in under 15% of the cases (a case is a prompt and a reading pass;
  chance is 4.8%). For repeated tokens I expect the same and give it 60%: the pilot had no such position. For
  the first position I make no prediction: the pilot was inconclusive.

No prediction is made for how any of these depends on prompt length, which the pilot could not see. The tables
give each by category, and the long categories are the new ones.

**D67. The GPU check run repeats the CPU pilot; the full capture is started (mine, under D58 and D66).** Job
`6b0ef21f6c5d61fff1936fcb`, one H200, float32: the 42 prompts of `cpu_v1` in 147 s (49 minutes on the CPU
machine); the job ran 6 minutes in all, about $0.48. Comparison: `results/phase3/gpu_smoke_v1/compare_cpu_v1.md`.

| | Predicted | Found | |
|---|---|---|---|
| H1 | driver within 1e-3 of the library's forward on every prompt | exactly 0 on all 42 | held |
| H2 | top-1 token the CPU's in at least 99.5% of 3,921 entries | all 3,921 | held |
| H3 | the same experts in at least 99.9% of 47,052 entries, a few different | all 47,052 the same | held; none differed in the unedited run |
| H4 | relative step: median relative difference under 1e-4, 99% within 1% | median 1e-7, largest 1.2e-6 | held |
| H5 | necessity KL beyond 1% at under 2% of entries above 1e-3 nats | none of 8,468; largest 3.5e-4 | held |

- One edited run does differ between the devices. In `code-0049`, with pass 1 reading the mean prelude output
  (the depth-wise reference), the KL from position 21 on differs by up to 18% (0.011 nats at most) at 10
  positions; the top-1 agreement is the same. That is the pattern of one expert choice decided differently by
  rounding and carried to the later positions. It is the flip H3 expected, in an edited run and not in the
  clean one: 1 of the 63 depth-wise runs, none of the 252 necessity runs. A number from one edited run at one
  position can move by this much between devices; means over prompts do not (the necessity means agree to
  3.5e-4).
- Speed on the H200: 0.7 s for a prompt of up to 48 tokens with the capture alone, 3 to 4 s with the necessity,
  routing and depth tests, 8 to 15 s with the position tests as well.
- Before the full capture the decode step was changed to work one pass count at a time: the same numbers to the
  bit (tested), and about 10 GB less memory at its peak for an 800-token prompt with a vocabulary of 201,024.
  The H200 has about 25 GB beyond the weights.
- Prompt set version 2 under Inkling's tokenizer: 347,329 tokens, 344,862 positions with the first of each
  prompt left out, longest prompt 817 tokens.
- The full capture (`configs/phase3_inkling_gpu.yaml`) is started with a limit of 100 minutes ($8.33 at most).
  My estimate is 70 to 75 minutes. If the limit cuts it, the same command continues from the uploaded records.

**D68. Jacobian spectra of Inkling's pass maps on the GPU, with a budget that lets Arnoldi converge; what I
expect, written before the run (mine, under D58 and D66).** In the CPU pilot 11 of 12 Arnoldi runs had not
converged after about 100 products, so the Phase 3 note rests on one spectrum. A product took 3 to 4 s on the
CPU. `configs/phase3_jacobian_gpu.yaml` runs the same three prompts (`arith-0197`, `twohop-0215`,
`repeat-0007`) on one H200 with 50 Arnoldi vectors and 12 restarts (up to about 570 products a run) at a
tolerance of 1e-3 (the pilot: 20 vectors, 5 restarts, 1e-4). `loopmem.runs.inkling_jacobian` was made to run on
the model's device, with a test that compares the CPU and a GPU on the small model. Limit 60 minutes, $5.00 at
most. It runs while the capture does: the two limits together stay under the cap ($26.46 spent, $8.33 and
$5.00 at most).

Predictions. An unconverged Arnoldi run is not a result (D55), so each prediction is about converged runs.

- **J1, convergence.** At least 8 of the 12 runs converge, and at least 5 of the 6 one-position runs.
- **J2, one position.** Every converged leading modulus of a one-position map is below 1, between 0.35 and
  0.95 (the pilot's unconverged estimates: 0.40 to 0.91). At `twohop-0215`, state of pass 1, the leading pair
  is 0.912 to within 0.01: the one spectrum that converged on the CPU.
- **J3, whole sequence.** At the state of pass 2 the leading modulus is above 1 on at least two of the three
  prompts (unconverged estimates: 1.63, 1.64, 1.33). At the state of pass 1 I make no prediction (estimates
  1.00, 1.38, 0.87). Neither state is a fixed point, so a modulus above 1 says what that map does to a small
  change at that state and nothing about repetition.
- **J4, singular values.** The leading singular value of each one-position map is within 5% of the pilot's
  (7.0, 10.6, 20.7, 13.2, 9.9, 16.0): those were converged on the CPU, so this is the device check.
- **J5, how far the linear description reaches.** A change of 0.1% of the state along a leading direction is
  answered as the Jacobian says (relative error under 0.1) in at least two thirds of the directions, and at 10%
  an expert choice has changed in every direction (pilot: 14 of 18, and 18 of 18). The directions differ from
  the pilot's where the pilot's run had not converged.

**D69. The Jacobian run on the GPU converged everywhere; the predictions of D68 scored; one more run to find
where the eigenvalue above 1 sits, with what I expect (mine, under D58 and D66).** Job
`6b0ef57e6c5d61fff193782c`, one H200, float32, 34 minutes, about $2.85. Tables:
`results/phase3/jacobian_gpu_v1/tables.md`.

| | Predicted | Found | |
|---|---|---|---|
| J1 | at least 8 of 12 Arnoldi runs converge, at least 5 of the 6 one-position runs | all 12 | held |
| J2 | every converged one-position leading modulus between 0.35 and 0.95; 0.912 at `twohop-0215`, state of pass 1 | 0.404 to 0.912; 0.912 | held |
| J3 | whole sequence at the state of pass 2: leading modulus above 1 on at least two of three prompts | 1.634, 1.642, 1.329 | held |
| J4 | leading singular values of the one-position maps within 5% of the CPU pilot's | the same to four digits | held |
| J5 | a change of 0.1% follows the Jacobian in at least two thirds of the directions; at 10% an expert has changed in every direction | 17 of 18; 18 of 18 | held |

- The leading eigenvalues the CPU pilot's unconverged runs returned are the converged ones, to three digits.
  That could not be known from the pilot.
- Whole sequence at the state of pass 1: 1.001 (`arith-0197`), 1.384 (`twohop-0215`), 0.871 (`repeat-0007`).
  No prediction was made.
- Expert choices that change, of 18 directions: 1 at a change of 0.1% of the state, 9 at 1%, 14 at 3%, 18 at
  10%.

What this leaves open. At the state pass 3 reads, the whole-sequence map has a leading eigenvalue above 1 on
all three prompts, and the map at the last position alone does not (0.84, 0.74, 0.68). The model is causal: the
state of a position after a pass depends on the earlier state at that position and before it. Then the Jacobian
of the whole-sequence map is block lower triangular and its eigenvalues are those of the one-position maps
taken together, as was checked for Huginn. So the eigenvalue above 1 should belong to one earlier position.

What is run: `configs/phase3_jacobian_positions_gpu.yaml`, the one-position spectrum at each of the 7 positions
of `arith-0197` ("72039 + 49665 =", tokens `720`, `39`, ` +`, a space, `496`, `65`, ` =`) at both operating
points, same Arnoldi budget, and the mode-wise check along the leading direction of each. Limit 40 minutes,
$3.33 at most. The other two prompts (14 and 11 positions) are not run: they would cost about $5 more.

Predictions.

- **K1, the whole is the positions together.** At each operating point, each of the six leading eigenvalues of
  the whole-sequence map appears among the six leading eigenvalues of some one-position map, to 0.01 in
  modulus (state of pass 1: 1.001, 0.789, 0.622, 0.554, 0.554, 0.552; state of pass 2: 1.634, 1.065, 1.065,
  1.042, 1.042, 1.005). If not, the map is not triangular in the way I think, or holding the other positions
  fixed does not give the diagonal block.
- **K2.** No one-position map has a leading modulus more than 0.01 above the whole-sequence one at the same
  operating point.
- **K3, where.** At the state of pass 2 the modulus 1.634 belongs to a position before the last. I do not
  predict which.
- **K4 (80%).** At that position, a change of 0.1% of the state along the leading direction is answered as the
  Jacobian says (relative error under 0.1): with routing held as it is, the pass does enlarge a small change
  there.

**D70. The full Inkling capture is done; the predictions of D66 scored; two things found on the way (mine,
under D58 and D66).** Job `6b0ef46b6c5d61fff193759c`, one H200, float32, 58 minutes, about $4.85: all 2,467
prompts of prompt set version 2, 344,862 positions with the first of each prompt left out; necessity, routing
and depth tests on 220 prompts, position tests on 55. Tables: `results/phase3/gpu_v1/tables.md` and
`d66_scores.md` (`loopmem.runs.inkling_gpu_scores`, written for this and tested on files made by hand); the
note: `results/phase3/SUMMARY.md`. The per-position arrays (2.9 GB) stay in the runs repository and on the
workstation; the per-prompt records (12 MB) are committed.

| | Predicted | Found | |
|---|---|---|---|
| C1 | driver within 1e-3 of the library's forward on every prompt | exactly 0 on all 2,467 | held |
| C2 | readers' weight on block 3 at 0.65 to 0.95; coordinate 2027 at +28 to +37 after passes 1 and 2, negative after pass 3; positive at 99% or more, then under 30% | 0.73 to 0.90; +33.0, +30.1, -5.8; 100%, 100%, 11.8% | held |
| C3 | step from pass 2 to 3 the larger one, overall and in every category; medians 0.40 to 0.55 and 0.85 to 1.05 | in all 11 categories; 0.480 and 0.998 | held |
| C4 | mean message 0.08 to 0.25 nats at pass 2 and 0.4 to 0.9 at pass 3; another prompt's 1.8 to 3.2 at pass 3; at least 4 times the depth-wise replacement; no reader group half of the four | 0.229 and 0.767; 3.05; 21 times; 0.14 | held |
| C5 | consecutive passes share 0.55 to 0.75 of their experts; forcing pass 1's costs 0.04 to 0.2 nats | 0.638 and 0.598; 0.063 | held |
| C6 | punctuation exceeds all 20 random sets in under 15% of cases; repeated tokens the same (60%) | 5 of 80; 0 of 22 | held |

- All six held, two of them near the edge of their range (the mean message at pass 2; another prompt's
  messages at pass 3). With the check run and the spectra that is 16 predictions for the GPU runs and no miss.
  Most of them said that the pilot would repeat at scale. That confirms the pilot and the port; it says less
  about the model than a prediction that could have gone either way would, and the note says so.
- What the pilot could not show and the capture does: the message matters more against the depth-wise input
  than the pilot said (21 times at pass 3, pilot 8.2), least on repeated text (0.08 to 0.12 nats at pass 3) and
  most on long prose (1.29). The first position costs 3 to 6 times a random position and exceeds all 20
  controls in 69 of 110 cases.
- Found on the way, 1. Inkling's tokenizer adds no start token (`arith-0197` is `720`, `39`, ` +`, a space,
  `496`, `65`, ` =`). The runner, the summary tool and the note said the state at the first position "does not
  depend on the prompt". It depends on the first token and on nothing after it. The wording is corrected in the
  code and the note. No number changes: the first position was and is left out of the pooled statistics.
- Found on the way, 2. The answer measure scores the first token of the answer. Under Inkling's tokenizer that
  token is a single space for all 300 arithmetic prompts and 126 of the 342 two-hop prompts. So the
  first-answer-token accuracies in the generated tables are not task accuracies there, and the carry transplant
  of the pilot could not have shown a transfer whatever the pairing: D62 blamed the pairing, and that was not
  the cause. On the capital questions the three-pass model's top token is a colon on 97 of 171 prompts. A
  measure that scores the first token carrying content has to be written before the transplant is repeated or
  section 4a's prediction about multi-hop answers is scored. Not done.
- The whole-sequence spectra of D69 change one sentence of the pilot note: "the one converged spectrum has no
  eigenvalue near +1". At the last position that still holds, on six converged spectra. Over the whole sequence,
  at the state pass 2 reads, there is a real eigenvalue of 1.001 and of 1.012 on two of the three prompts.
  Prediction 5 stays inconclusive; the direction is the next candidate for the subspace tests.

**D71. The spectra at every position of one prompt; the predictions of D69 scored (mine, under D58 and D66).**
Job `6b0f00926c5d61fff1938cf7`, one H200, float32, 27 minutes, about $2.22: the one-position spectrum at each of
the 7 positions of `arith-0197`, at both operating points; all 14 Arnoldi runs converged. Tables:
`results/phase3/jacobian_positions_gpu_v1/tables.md`.

| | Predicted | Found | |
|---|---|---|---|
| K1 | each of the six leading whole-sequence eigenvalues is among the six leading ones of some one-position map, to 0.01, at both operating points | all twelve, to 0.0012 | held |
| K2 | no one-position leading modulus more than 0.01 above the whole-sequence one | 1.001 and 1.634, the whole-sequence values | held |
| K3 | the modulus 1.634 belongs to a position before the last | position 1 (the token `39`) | held |
| K4 (80%) | there, a change of 0.1% along the leading direction follows the Jacobian | 1.635 against 1.634 | held |

- Both leads are at position 1: the real eigenvalue of 1.001 at the state pass 2 reads, and 1.634 at the state
  pass 3 reads. Position 2 has a pair of modulus 1.006 at the state pass 3 reads. The other positions are
  between 0.23 and 0.88.
- Along the 1.634 direction the response stays close to linear far further than elsewhere: 1.635, 1.645, 1.664
  and 1.714 times the change at 0.1%, 1%, 3% and 10% of the state, with the first expert flip at 10%. Of the 18
  directions of this run, 16 flip an expert by 3%.
- The directions at position 1 at the two operating points have a cosine of 0.61. Coordinate 2027 is the
  largest or among the three largest coordinates of the four leading directions at positions 1 and 2; each
  direction is spread over many coordinates.
- I compared these directions with the pilot's pass-counter directions and report nothing from it: the counter
  directions are stored in the readers' normalised view of the state and the Jacobian directions in the state
  itself, so the overlaps I computed (0.01 to 0.15) are not a measurement of anything.
- Not explained: the same complex pair (0.533 ± 0.146i) among the leading eigenvalues of positions 1 and 2 at
  the state pass 2 reads; and why the second token.
- With this run the predictions written before the GPU runs are 20, with no miss (H1 to H5, C1 to C6, J1 to J5,
  K1 to K4). Spend: about $36.38 of the $50. The next test this points to is in the Phase 3 note's open list:
  these directions through the subspace tests, whose runner still assumes the CPU. It is not started; what the
  remaining budget goes to is Brian's call.

**D72. One four-pass run on Inkling 2 Mini, the "extra pass" of Phase 3 step 4; what I expect, written before
it (mine, under D20, D58 and D66).** EXTRAPOLATION: the checkpoint was trained at 3 passes, and everything at 4
is out of distribution and is labelled so wherever it appears.

Why it is in order now. D24 ruled out an early look at a fourth pass, before the toy models and Huginn. Those
phases are done and the shipped model has its full capture. The approved plan lists the extra pass under Phase 3
step 4; the sweep over many pass counts is Phase 4 and is not started. In D62 I wrote that this waited for a GPU
and for Brian's word on the budget. The GPU is there, and the run fits the cap many times over: 20 minutes at
most, $1.67 at most, with $13.62 left. So the reason I gave no longer holds, and it goes ahead inside the cap.

What is run: `configs/phase3_inkling_gpu_pass4.yaml`, the capture runner at 4 passes on 20 prompts of each of
the 11 categories (220 prompts, 36,409 tokens), capture only. A test runs the runner at 4 passes on the small
model. The scoring tool now also gives the readers' weights by core layer.

Predictions. The first is prediction 1 of section 4a of the plan (2026-11-25), given numbers here. For scale,
on the full capture the readers' mean weight on block 3 is 0.90, 0.76, 0.73 and 0.88 (query, key, value, MoE)
when pass 3 reads, and coordinate 2027 of block 3 is +33.0, +30.1 and -5.8 after passes 1, 2 and 3.

- **F1, pass 4 reads differently (section 4a, 1).** The readers of pass 4 put less weight on block 3 than the
  readers of pass 3: lower by 0.10 or more in the mean for at least two of the four reader groups. The reason
  given then: after pass 3 the marker coordinate is cleared from block 3 and not from block 2, and the marker
  is a leading part of what makes the readers choose block 3. If all four groups are within 0.03 of pass 3's,
  the marker is not what steers them.
- **F2, the harness at another pass count.** The driver's logits are within 1e-3 of the library's forward told
  to run 4 passes, on every prompt.
- **F3, what pass 4 writes (weak; 60%).** Coordinate 2027 of block 3 is positive again after pass 4, above +10
  in the mean: pass 4 does not act as a last pass. Basis: in the partial replay a pass that reads a state not
  marked as the second pass's does not clear the marker.
- **F4, the output gets worse.** The next-token loss at 4 passes is higher than at 3 by 0.1 nats or more, and
  the KL from the 3-pass output to the 4-pass output is 0.3 nats or more in the mean.
- **F5, no settling.** The median relative step from pass 3 to 4 is 0.8 or more (from pass 2 to 3: 1.00).

**D73. The four-pass run; the predictions of D72 scored (mine).** EXTRAPOLATION for this checkpoint. Job
`6b0f08c754072e8b71751eb0`, one H200, float32, 7 minutes, about $0.56: 220 prompts, 36,189 positions, capture
only. Tables: `results/phase3/gpu_pass4_v1/tables.md` and `d72_scores.md`.

| | Predicted | Found | |
|---|---|---|---|
| F1 | readers of pass 4 put less weight on block 3 than those of pass 3, by 0.10 or more for at least two groups | lower by 0.30, 0.11, 0.21, 0.25 (query, key, value, MoE) | held |
| F2 | driver within 1e-3 of the library's forward at 4 passes | exactly 0 on all 220 prompts | held |
| F3 (60%) | coordinate 2027 of block 3 above +10 after pass 4 | +25.1, positive at every position | held |
| F4 | loss at 4 passes higher than at 3 by 0.1 nats or more | 2.60 against 2.37 | held |
| F4 | KL from the 3-pass to the 4-pass output 0.3 nats or more | 0.264 | missed |
| F5 | median step from pass 3 to 4 of 0.8 or more | 0.875 | held |

- The plan's question was whether pass 4 repeats the last pass or reverts. It reverts: it writes the marker
  back, reads block 3 less, shares more experts with pass 1 than pass 3 did (0.56 against 0.52), and the output
  is as spread out as at one or two passes.
- F1 is prediction 1 of section 4a of the plan. It held. It was the outcome expected if the marker steers the
  readers, and it does not isolate the marker: the state of pass 3 differs from that of pass 2 in more than
  that coordinate. Section 4a's prediction 2 (set the one coordinate in what the coda reads) is the test that
  would isolate it. Not run.
- The miss: I expected the four-pass output further from the three-pass one. The KL is 0.264; from two passes to
  three it is 0.747.
- Predictions before the GPU runs, in all: 25; 24 held, one half missed.
- Spend: about $36.94 of the $50. Nothing is running. I stop spending here: what is left of the plan (the
  subspace tests with the new candidate directions, the repaired answer measure and transplant, the research
  model and Phase 4) needs either new code that has not been written or Brian's decision on the budget.

**D74. One statement taken out of the brief (Brian's decision; the extent is mine).** 2026-12-01. The brief
carried one statement that came from a private conversation and that no public source can check. Brian asked for
it to come out: he is not sure that it is accurate.

- Removed from the brief: the statement, in the two places that had it, and the source tag that only it used.
  Brian asked for the first place; the second place and the tag are my reading of what he meant.
- Notes that mentioned it are reworded.
- No result or prediction rested on it.
- The earlier wording is still in the git history, and in the code archives of the private runs repository on
  Hugging Face. Rewriting the history before the repository is made public is Brian's to decide. Not done.

**D75. The history rewritten, so that no earlier version of a file has the removed statement either (Brian's
decision).** 2026-12-02. Brian: "Yes go ahead and rewrite it."

- Done with `git filter-repo` on a fresh clone. In every commit, the statement and the notes' mentions of it were
  replaced by the wording those files have after D74. The entry D74 and the message of its commit were shortened
  in the same pass: they described the statement more closely than they should have.
- Nothing else changed. Checked commit by commit against the original: the same 136 commits in the same order,
  with the same authors, dates and messages (that one message excepted). Each differs from its original only in
  `LOOPMEM.md`, `NOTES/verification.md` or `NOTES/decisions.md`. No code, config, prompt set, threshold or result
  file differs in any commit.
- Every commit hash changed. `NOTES/commit_map.tsv` gives the old and the new hash of each of the 136 commits.
- Hashes recorded before this date are the old ones and are left as recorded: in the manifests and summaries
  under `results/`, in `thresholds.yaml` (`frozen_at_commit`, `fitted_at_commit`), in the prompt-set manifests
  under `data/`, and in the names of the code archives in the private runs repository. To find one of them in
  this repository, look it up in the map. `thresholds.yaml` is the same file in every commit as before, so its
  freeze stands.
- What a reader can check: several sets of predictions are recorded as committed before their runs (D59, D63,
  D66, D68, D69, D72). The commit dates that show the order were not changed. They are dates written by the
  machine that made the commits, as they always were. The repository with the original history, which has
  GitHub's own record of when each push arrived, is kept private.
- The rewritten history is in a new GitHub repository under the old name. The repository with the original
  history was renamed and stays private. Commits from D75 onward exist only in the new one.

**D76. The last of the budget: the Jacobian directions through the subspace tests. Plan, and predictions for the
first of two runs (Brian's decision; the design is mine).** 2026-12-02. Asked what the last $13 should go to, I
recommended the test that prediction 5 still lacks (the open list of `results/phase3/SUMMARY.md`, item 1). Brian:
"Please go ahead with as you describe". About $13.06 of the $50 was left.

Two things stand between the directions on file and that test.

- The directions kept so far are at the last position of three prompts, where no eigenvalue is near 1, and one
  per position of `arith-0197`. The directions of the eigenvalues above 1 on the other two prompts were not kept.
- A Jacobian direction belongs to one position of one prompt, in raw state coordinates. The subspace tests take a
  subspace of the reader's view (each block sum normalised) and edit every position of prompts the subspace was
  not found on. Tested that way alone, a null would say only that the direction is not a register shared by all
  positions.

So there are two runs, each on one H200 in float32.

1. **Spectra with positions** (`configs/phase3_jacobian_whole_gpu.yaml`, this entry). Whole-sequence Arnoldi
   with eigenvectors on eight prompts. The model is causal, so each eigenvalue belongs to one position and the
   eigenvector's part there is an eigenvector of the one-position map. That gives the position and the direction
   of the six leading eigenvalues per operating point for one Arnoldi run, where the run by position needed one
   per position. Each part is checked against the one-position map by one product, and followed by the mode-wise
   check. Prompts: the three already examined, two more short ones, and the first twelve tokens of a prose, a
   code and a pointer prompt (no prompt of those categories is short enough whole).
2. **Subspace tests** (config and predictions to follow, before it runs). Each direction is carried into the
   reader's view by the derivative of the normalisation at its own state (what this gives is corrected in D77).
   It is then tested twice, next to 20 matched random subspaces each
   time: at its own prompt and position, and as a subspace at every position of held-out prompts. The gate
   directions and the pilot's candidates go through the second test on the same prompts.

Predictions for run 1, written before it:

| | Prediction | My probability |
|---|---|---|
| W1 | On the three earlier prompts the six leading whole-sequence moduli, at both operating points, agree with `jacobian_gpu_v1` to 0.01 | 95% |
| W2 | On `arith-0197` the eigenvalues 1.001 (state read by pass 2) and 1.634 (state read by pass 3) are placed at position 1, confirmed there (residual below 0.05) | 90% |
| W3 | At the state pass 3 reads, the leading modulus is above 1 on at least 4 of the 5 new prompts | 75% |
| W4 | At the state pass 2 reads, the leading modulus is 0.95 or more on at least 3 of the 5 new prompts | 55% |
| W5 | The leading eigenvalue at the state pass 3 reads sits at position 1, 2 or 3 on at least 5 of the 8 prompts | 55% |
| W6 | No eigenvalue above 1 sits at position 0, on any prompt | 80% |
| W7 | At least 2 of the 5 new prompts have a real eigenvalue within 0.05 of +1 at the state pass 2 reads | 50% |
| W8 | At least 90% of the eigenvalues found are confirmed at a position | 75% |
| W9 | At a change of 0.1% of the state's length, at least 85% of the directions followed answer within 5% of the Jacobian's prediction | 80% |

W3 to W7 could go either way: they are the first look at whether what one prompt showed holds on others.
Budget for this run: 45 minutes at most (about $3.75), expected about 30.

**D77. The subspace tests on a GPU: what is run, a correction to D76, and predictions (mine).** 2026-12-02.
Written while the run of D76 was still going and before any of its results had been looked at.

Correction to D76. I wrote that a Jacobian direction, carried into the reader's view, is "an eigenvector of the
view-to-view map with the same eigenvalue". That is wrong in general. With `v` an eigenvector of the pass map at
the state `x` and `N` the derivative of the normalisation at `x`, the carried direction `N v` is what a move along
`v` changes in what the next pass reads, and the pass answers a change of `N v` in its input with `λ v` in its
output state. Seen by the pass after, that answer is normalised at the *next* state, which is a different state
(the loop moves 48% and 100% of its length per pass), so the same direction does not come back. The test does not
rest on the claim: it replaces the content along `N v` and measures what happens.

What is run (`configs/phase3_subspaces_gpu.yaml`, one H200, float32, 50 minutes at most):

- **Where found.** Every direction set kept by the two Jacobian runs, at its own prompt and position, next to 20
  matched random subspaces edited at the same position: output effect, clear, latch, swap. Also the pass's answer
  to the edit against the Jacobian's answer to that same edit, which says whether mean ablation of one direction
  is inside the region the spectrum describes.
- **As a subspace of every position.** On 42 held-out prompts of at most 128 tokens, six per category: the span of
  the directions with modulus 0.95 or more (pooled per operating point, and per operating point for each of the
  three earlier prompts), the gate directions, coordinate 2027, the reader-weight directions and two references.
  The pilot had three prompts.
- New in the runner: a candidate and its 20 controls go through a pass as one batch. The first prompt is also
  measured one subspace at a time and the difference recorded.

"Near or above 1" below means modulus 0.95 or more (the frozen `jacobian_near_unit_circle`).

| | Prediction | My probability |
|---|---|---|
| L1 | Where found: persistence in the next state exceeds all 20 controls for at least 70% of the sets near or above 1 | 75% |
| L2 | The median persistence in the next state is higher for the sets near or above 1 than for the rest | 85% |
| L3 | The edit (mean ablation of the set at one position) is 0.3% to 3% of the state's length for at least 80% of sets | 80% |
| L4 | The pass answers the edit within 20% of the Jacobian's answer for between 30% and 70% of sets | 55% |
| L5 | Output effect when the next pass reads it replaced: fewer than 30% of the sets near or above 1 exceed all 20 controls | 60% |
| L6 | Sets near or above 1 found at the state pass 2 reads: at least half are still missing more in the state of pass 3 than every control | 45% |
| L7 | No set near or above 1 meets all four conditions of the scratch-subspace test | 80% |
| G1 | Neither pooled span meets all four conditions | 90% |
| G2 | At least one pooled span passes condition 3 (the next pass reads it more than every control) | 45% |
| G3 | The reader-weight directions pass conditions 1 to 3 and fail condition 4, as in the pilot | 70% |
| G4 | The gate directions pass condition 3 and fail condition 4 | 60% |
| G5 | No candidate qualifies on the held-out prompts | 85% |
| G6 | Batched and one-at-a-time output effects differ by less than 1e-4 nats on the subspaces checked | 90% |

L1 and L2 are close to restating the eigenvalue if an edit of this size is inside the linear region; L3 and L4
say whether it is. L5, L6 and G2 are the ones that bear on prediction 5: a register the loop uses would exceed
its controls in output effect and stay cleared two passes on.

**D78. The spectra run of D76 scored (mine).** Job `6b10a9fa219d723235d53864`, one H200, float32, 35 minutes,
about $2.91. Eight prompts, 16 whole-sequence Arnoldi runs, all converged; 96 eigenvalues, 91 placed at a position
and confirmed there. Tables: `results/phase3/jacobian_whole_gpu_v1/tables.md` and `d76_scores.md`.

| | Predicted | Found | |
|---|---|---|---|
| W1 | the earlier prompts' moduli agree with `jacobian_gpu_v1` to 0.01 | largest difference 4e-6 over 6 spectra | held |
| W2 | on `arith-0197`, 1.001 and 1.634 at position 1, confirmed | both at position 1, confirmed | held |
| W3 | leading modulus above 1 at the state pass 3 reads on at least 4 of 5 new prompts | 5 of 5 (1.02 to 2.44) | held |
| W4 | leading modulus 0.95 or more at the state pass 2 reads on at least 3 of 5 new prompts | 4 of 5 | held |
| W5 (55%) | the leading eigenvalue at the state pass 3 reads at position 1, 2 or 3 on at least 5 of 8 prompts | 4 of 8 | **missed** |
| W6 | no eigenvalue above 1 at position 0 | none | held |
| W7 (50%) | a real eigenvalue within 0.05 of +1 at the state pass 2 reads on at least 2 of 5 new prompts | 1 of 5 | **missed** |
| W8 | at least 90% of eigenvalues confirmed at a position | 91 of 96 | held |
| W9 | at 0.1% of the state's length, at least 85% of directions answer within 5% of the Jacobian | 82 of 94 | held |

- **The last pass's map has an eigenvalue above 1 on every prompt.** All eight, 1.02 to 2.44, including the
  first twelve tokens of a prose, a code and a pointer prompt. At the state pass 2 reads, six of eight have a
  leading modulus of 0.95 or more.
- **They are not at the second token.** That was `arith-0197`. The 44 eigenvalues above 1 sit at every position
  from 1 to 11 and never at position 0. The other arithmetic prompt, of the same form, has its leading
  eigenvalue at position 5, and no eigenvalue above 0.69 at the state pass 2 reads. Where they sit depends on
  the tokens, not on the form of the prompt. W5 was the wrong guess.
- **The last position can carry one.** On the pointer prompt the leading eigenvalue (2.44) is at the last
  position. The earlier statement that the map contracts at the last position was true of three prompts.
- **A real eigenvalue near +1 at the state pass 2 reads is not general.** Two of the three earlier prompts had
  one; one of the five new ones does. W7 missed.
- **The linear region is as small as before.** At 0.1% of the state's length 82 of 94 directions answer within
  5%; at 1%, 48; at 3%, 2. An expert choice has flipped for 12, 46 and 79 of the 94.
- The five eigenvalues that were not confirmed hold 2% to 7% of their eigenvector's length at the position
  chosen, where Arnoldi's tolerance leaves a residual of 8% to 9%. They are left out of the subspace tests.
- The finite-size gains of a real direction depend on its sign, which Arnoldi leaves arbitrary: for the 1.634
  direction of `arith-0197` this run finds 1.63, 1.62, 1.67, 1.61 at 0.1% to 10% where the run by position found
  1.635, 1.645, 1.664, 1.714. I had reported the earlier four as "the pass enlarges a change of finite size"
  without saying that.

**D79. The subspace run of D77 scored; a flaw in the controls; one more run and its predictions (mine).**
2026-12-03. Job `6b10b2872568543f63de2bfa`, one H200, float32, 19 minutes, about $1.56: 86 direction sets tested
where they were found (41 with modulus 0.95 or more, 45 below; 2 at position 0 not tested), then 12 candidates
on 42 held-out prompts. Tables: `results/phase3/subspaces_gpu_v1/tables.md` and `d77_scores.md`.

| | Predicted | Found | |
|---|---|---|---|
| L1 | persistence in the next state above all 20 controls for at least 70% of the sets near or above 1 | 41 of 41 | held |
| L2 | median persistence higher for the sets near or above 1 than for the rest | 1.20 against 0.76 (controls: 0.01) | held |
| L3 | the edit is 0.3% to 3% of the state's length for at least 80% of sets | 50 of 86; median 2.2%, and 36 are larger | **missed** |
| L4 | the pass answers the edit within 20% of the Jacobian's answer for 30% to 70% of sets | 25 of 86 (29%); median relative error 1.05 | **missed** |
| L5 (60%) | fewer than 30% of the sets near or above 1 exceed all controls in output effect | 27 of 41 (66%) exceed them | **missed**, and see below |
| L6 (45%) | at least half of the sets near or above 1 found at the state pass 2 reads are still missing more in the state of pass 3 than every control | 9 of 10 | held |
| L7 | no set near or above 1 meets all four conditions | 0 of 41 (and 0 of the other 45) | held |
| G1 | neither pooled span meets all four conditions | neither | held |
| G2 (45%) | at least one pooled span passes condition 3 | both | held, and see below |
| G3 | reader-weight directions pass conditions 1 to 3 and fail 4 | yes, yes, yes, no | held, and see below |
| G4 | gate directions pass condition 3 and fail 4 | yes; no | held, and see below |
| G5 | no candidate qualifies on the held-out prompts | 0 of 12 | held |
| G6 | batched and one-at-a-time effects differ by less than 1e-4 nats | 8e-6 over 9 checks | held |

Ten of thirteen held. What holds without qualification:

- **What is cleared along an eigenvalue's direction stays cleared.** At its own position, 85 of 86 sets are
  still missing more in the next state than every control: a median of 1.20 of what was removed for the sets
  near or above 1 and 0.76 for the rest, against 0.01 for the controls. Persistence is a ratio, so it does not
  depend on how large the edit was. Two passes on, 9 of 10 and 25 of 32 still exceed every control (medians 0.61
  and 0.28 against 0.005).
- **Mean ablation of one direction is not a small edit.** Its median is 2.2% of the state's length, and the
  pass answers it as the Jacobian says (within 20%) in only 29% of sets. I expected it inside the linear region
  more often than that.
- **No scratch register.** None of the 86 sets and none of the 12 candidates meets the four conditions.

**The flaw.** Every comparison of an *output effect* with the controls is confounded by the size of the edit.
The controls are matched to the candidate in dimension and in variance, as the brief asks. I matched the
variance pooled over the three passes. Mean ablation removes the deviation from the mean of one pass. For a
random direction, much of the pooled variance is the difference between the passes' means, which mean ablation
never removes. Measured from `fit.json`: within a pass the candidates hold 2 to 16 times the variance of their
median control, and on the held-out prompts their edits are 1.4 to 3.4 times as large (reader weights 1.5,
gates 2.2, pooled spans 2.0 and 2.4, coordinate 2027 2.9). Where found it is worse, because a direction is
taken from the very state it is tested on: its edit is larger than every control's for 53 of 86 sets, by a
median factor of 3.5. An output effect grows with the size of the edit, roughly with its square while it is
small. So L5, G2, G3 and G4, and condition 3 in general, held or missed for a reason that may be size alone.

This reaches back. The pilot's subspace table (`subspaces_cpu_v1`), where the reader-weight directions "pass
condition 3", used the same controls. So did the scratch-subspace test on the toys, from which the frozen
`scratch_much_less_ratio` was fitted: its covariance is also pooled over the passes (`toy_battery.py`). The toys
have not been re-examined, and the frozen value is not touched. Checked the same day: the transplant matches its
controls within the pass it edits, and the pass-counter replay matches them pooled, which fits an edit that
moves content from one pass to another. Persistence, the latch ratios and the swap's donor-likeness are ratios
and are not affected.

**One more run** (`configs/phase3_subspaces_matched_gpu.yaml`, one H200, about 20 minutes): the same sets, the
same candidates, the same control subspaces, with every control's edit rescaled to the size of its candidate's
edit, prompt by prompt (the view is moved as far, inside the control subspace). That is no longer mean ablation
for the controls; it is the comparison per unit of change. Mean ablation stays the candidate's intervention. The
swap is left out.

| | Prediction | My probability |
|---|---|---|
| M1 | where found, persistence in the next state exceeds every control of matched size for at least 90% of the 86 sets | 92% |
| M2 | fewer than 30% of the sets near or above 1 exceed every control of matched size in output effect when the next pass reads the edit | 75% |
| M3 | the same for the effect when the output layers read the edit | 50% |
| M4 | over the sets near or above 1, the median ratio of the direction's output effect to its median control's is between 0.3 and 3 | 65% |
| M5 | held-out prompts: the reader-weight directions no longer pass condition 3 | 65% |
| M6 | the gate directions still pass condition 3 | 55% |
| M7 | the pooled span from the state pass 3 reads still passes condition 3, and the one from the state pass 2 reads does not | 50% |
| M8 | no candidate qualifies | 92% |
| M9 | on the held-out prompts, every candidate's edit is within 5% of its median control's after rescaling | 90% |

*[Pointer added 2026-12-05: D81 corrects what D79 says the frozen scratch ratio rests on.]*

**D80. The run with controls of matched size scored; what the subspace tests say; spending stops (mine).**
2026-12-03. Job `6b10b927219d723235d56012`, one H200, float32, 15 minutes, about $1.21. The same 86 direction
sets and 12 candidates, the same control subspaces, every control's edit rescaled to the size of its candidate's.
The candidates' own numbers are those of the first run to 1e-6. Tables:
`results/phase3/subspaces_matched_gpu_v1/tables.md` and `d79_scores.md`.

| | Predicted | Found | |
|---|---|---|---|
| M1 | where found, persistence above every control of matched size for at least 90% of the 86 sets | 85 of 86 | held |
| M2 (75%) | fewer than 30% of the sets near or above 1 exceed every control of matched size in output effect (next pass) | 17 of 41 (41%) | **missed** |
| M3 (50%) | the same when the output layers read the edit | 25 of 41 (61%) | **missed** |
| M4 | median ratio of the direction's output effect to its median control's between 0.3 and 3 | 2.8 | held |
| M5 (65%) | the reader-weight directions no longer pass condition 3 | they pass: 0.0038 nats against 0.0027 to 0.0032 | **missed** |
| M6 | the gate directions still pass condition 3 | 0.0090 against 0.0018 to 0.0022 | held |
| M7 (50%) | the pooled span from the state pass 3 reads passes condition 3 and the one from the state pass 2 reads does not | both pass (3.4 and 1.4 times their median control) | **missed** |
| M8 | no candidate qualifies | 0 of 12 | held |
| M9 | every candidate's edit within 5% of its median control's after rescaling | 11 of 12; coordinate 2027 is at 0.86 | **missed** |

Four of nine. I had swung too far: size explains most of the excess and not all of it.

- **Size was most of it.** Where found, a direction's output effect was 23 to 35 times its median control's
  with controls matched in variance, and is 2.1 to 2.8 times with controls of matched size. On the held-out
  prompts, for the ten candidates other than coordinate 2027 and the principal-direction reference, the ratios
  fell from between 1.6 and 9.6 to between 1.1 and 4.5.
- **What is left is real.** Per unit of change, the directions of the leading eigenvalues matter more to the
  output than random directions: 40 of 41 sets near or above 1 exceed their median control when the next pass
  reads the edit (17 exceed all 20, where chance is 2), and 38 of 41 when the output layers read it (25 exceed
  all 20). On the held-out prompts every Jacobian span, the gate directions and the reader-weight directions
  still exceed all 20 controls of matched size in condition 3.
- **No scratch register, with either kind of control.** Of the 86 direction sets none has low variance in the
  prelude output and none is read much less by the output layers. Of the 12 candidates none qualifies.
- **Coordinate 2027 matters less than a random direction of the same size:** 0.36 times its median control when
  the next pass reads it replaced by its mean, 0.13 times when the output layers do.
- The pilot's statement that the reader-weight directions pass condition 3 stands, at 1.3 times their controls
  where it had read 1.8. M5 was wrong.
- M9: rescaling matches the change asked for, and the view is normalised again after the edit. For coordinate
  2027, which is far larger than any other coordinate, that second step is not small, and its controls end up
  moving the view 16% further than it does. It does not change its verdict.

**For prediction 5.** Along the direction of a leading eigenvalue, at the position it belongs to, what the loop
holds is carried from pass to pass and not rebuilt: cleared, it stays cleared in the next state (median 1.2 of
what was removed near or above 1, 0.76 below, against 0.01 for controls) and largely in the state after
(0.61 and 0.28); another prompt's content put there is still there. Those directions are also written by the
input layers and read by the output layers, and their place changes from prompt to prompt. That is content
carried in the open, not a register the loop keeps to itself. Prediction 5 as the brief states it is not
supported, on every candidate tried.

**Predictions on 2026-12-02 and 03:** 31 written before their runs (D76, D77, D79): 21 held, 10 missed. With
the 25 before: 56, of which 45 held, 10 missed and one held in one half.

**Spending.** The three runs cost about $5.68 ($2.91, $1.56, $1.21). About $42.62 of the $50 is spent and about
$7.38 is left. Brian's approval was for the subspace tests of the Jacobian directions; that test is done, so I
stop here and leave the rest unspent. Nothing is running.

*[Pointer added 2026-12-05: D81 corrects what D80 says the frozen scratch ratio rests on.]*

**D81. A new cap, the free toy items first, and a correction about the frozen ratio (Brian's instructions; the
readings and the design are mine).** 2026-12-03. Brian, to the report of D80: "Do the free toy items first. the cap
is $30, git author email?" and, shortly after: "Continue as long as you feel comfortbale. i need to go to bed."

How I read them.

- **The toy items** are the three in the no-cost list that need no decision: the scratch-subspace test on the
  toys with controls of the right size, one pass more on the message-passing toys trained at a fixed count, and
  the "where found" test on toys whose answer is known. Phase 5 on toys was in the same list, but the brief gives
  Phase 5 its own ASK and one line does not clearly cover it. It is not started; I ask.
- **The cap.** $42.62 is spent, so "$30" cannot be a total. It is either $30 on top of the $50 (a total of $80)
  or $30 from here (a total of $72.62). Until Brian says which, I hold to the smaller: no more than $30 from
  here. Nothing is spent on the toy items.
- **Going on while he sleeps** covers the free work. I do not start a paid run tonight: what the $30 is for was
  not said in so many words (the research model and Phase 4 are each a new ASK in my own log), and nobody can be
  asked. The next paid step is prepared and waits for one word.
- **The git author email** is a question back to me. Answered in the report; nothing is changed.

Correction to D79, D80 and the Phase 3 note. I wrote that the frozen `scratch_much_less_ratio` "rests on" the
toys' scratch-subspace test and its controls. It does not. The ratio was fitted on each candidate's own two
effects (after the last pass over between passes) for subspaces whose status is known by construction
(`toy_much_less.py`); no control enters it. What the controls decide on the toys is conditions 1 and 3 and the
second half of condition 4, and so the verdicts in the Phase 1 table, where the test "accepts the
by-construction subspace in 1 of 4 models". That is what the re-check can change. The frozen value is untouched
either way.

Predictions, written before any of the three is run. For item A I have today read the Phase 1 table it repeats;
for item B I have not looked at the toys' accuracy by pass count; for item C nothing exists yet.

*A. The toys' scratch-subspace test with controls of the right size* (the eight pointer-task models, the same
candidates and seeds as Phase 1; controls matched in variance pooled over the passes as before, then matched in
variance within a pass, then the first kind with each edit rescaled to the size of the candidate's).

| | Prediction | My probability |
|---|---|---|
| A1 | With the controls of Phase 1 every number of the Phase 1 table comes out again (candidates' effects to 1e-4 relative, every verdict the same) | 95% |
| A2 | The toys have the mismatch too: for at least half of the candidates the edit differs from its median control's by more than 20%, one way or the other | 70% |
| A3 | With edits of matched size the test accepts the subspace that is scratch by construction in at least 2 of the 4 message-passing models (Phase 1: 1 of 4) | 45% |
| A4 | Of the other candidates at most one qualifies, under either kind of corrected control | 80% |
| A5 | Between the Phase 1 controls and those of matched size, at least a tenth of the verdicts on conditions 3 and 4 change | 60% |

*B. One pass more than trained* (the six message-passing toys trained at a fixed count n: pointer n = 4, parity
and addition n = 6; the six trained with a sampled count as the comparison, at the same n). The "signature of
the last pass" is the direction from the mean state of pass n-1 to the mean state of pass n, at the scored
positions, on prompts held out from every fit.

| | Prediction | My probability |
|---|---|---|
| B1 | Accuracy at n+1 passes is at least 5 points below accuracy at n in at least 4 of the 6 fixed-count toys, and within 1 point in at least 5 of the 6 sampled-count toys | 65% |
| B2 | A probe for the pass index, fitted on passes 1 to n, puts the state of pass n+1 at an earlier pass than n for most positions, in at least 4 of the 6 fixed-count toys (the extra pass reverts, as on Inkling, and does not repeat) | 45% |
| B3 | Along the signature of the last pass, the state of pass n+1 lies nearer the state of pass n-1 than that of pass n in at least 4 of the 6 fixed-count toys | 40% |
| B4 | That reversion is larger (median over models) in the fixed-count toys than in the sampled-count toys | 55% |
| B5 | In the fixed-count toys the step from pass n to n+1 is larger, relative to the state, than the step from n-1 to n in at least 4 of 6 | 50% |

*C. The "where found" test on toys with known answers* (message-passing toys; the six leading eigenvalues of the
dense one-position Jacobian at a scored position; each direction cleared there, next to 20 controls with edits of
matched size; in raw state coordinates, where the part of a direction that the output layers cannot read is known
exactly, and in the reader's view as on Inkling).

| | Prediction | My probability |
|---|---|---|
| C1 | Persistence in the next state follows the modulus (rank correlation at least 0.6 over all sets), and exceeds every control for at least 80% of the sets of modulus 0.95 or more | 70% |
| C2 | Negatives: of the sets with modulus below 0.5, at least 80% have a persistence below 0.6 | 75% |
| C3 | Known positive for condition 4: the antisymmetric part of every direction, edited in raw coordinates, changes the output by less than 1e-6 nats when the output layers read it, in every case | 90% |
| C4 | In the pointer toys trained at a fixed count, that antisymmetric part changes the output more than its median control when the next pass reads it, for at least half of the sets | 55% |
| C5 | Known carried content: in the counter toys, for at least 70% of the operating points one of the six leading directions lies at least 0.3 inside the subspace that separates the counts (chance: its dimension over 128) | 50% |
| C6 | In the counter toys, clearing the leading direction that lies most inside the count subspace changes the output more than every control for at least 60% of the operating points | 50% |

**D82. The three toy items, scored (mine).** 2026-12-03, on the workstation, no cloud spend. Outputs:
`results/phase1/scratch_controls_v1/`, `extra_pass_v1/` and `where_found_v1/`, each with `tables.md` and
`summary.json`. Sixteen predictions (D81): eight held, eight missed.

*A. The toys' scratch-subspace test with controls of the right size* (8 pointer-task models, 56 candidates).

| | Predicted | Found | |
|---|---|---|---|
| A1 (95%) | with the Phase 1 controls every number and verdict comes out again | candidates' numbers to 3.5e-4 at worst; 55 of 56 verdicts the same | **missed** |
| A2 (70%) | at least half of the candidates have an edit more than 20% off their median control's | 27 of 56; the ratio is 0.99 at the median (0.40 to 2.92) | **missed** |
| A3 (45%) | with edits of matched size the by-construction subspace is accepted in at least 2 of 4 models | 1 of 4, as in Phase 1, with all three kinds of control | **missed** |
| A4 | at most one other candidate qualifies | none, with any kind of control | held |
| A5 (60%) | at least a tenth of the verdicts on conditions 3 and 4 change with controls of matched size | 8 of 112 (4 of 112 with controls matched within a pass) | **missed** |

- **The Phase 1 table stands.** On the toys the controls were not far off in size, the verdicts barely move, and
  the test still accepts the subspace that is scratch by construction in one model of four and nothing else. The
  flaw of D79 was large on Inkling because there the passes' means are far apart; on the toys they are not.
- **The control subspaces are not reproducible to the last bit.** The one verdict that differs from the stored
  battery differs because the 20 controls came out as other subspaces: the construction completes a basis with an
  SVD whose null-space vectors are arbitrary, so a change in rounding (here, another thread count) draws other
  controls. `[inferred]` A candidate that beats 19 or 20 of 20 can flip. "Exceeds every control" is that fragile.

*B. One pass more than trained* (6 message-passing toys trained at a fixed count n, 6 at a sampled count).

| | Predicted | Found | |
|---|---|---|---|
| B1 (65%) | accuracy at n+1 at least 5 points lower in at least 4 of 6 fixed-count toys; within 1 point in at least 5 of 6 sampled-count toys | 2 of 6; 6 of 6 | **missed** |
| B2 (45%) | the pass probe puts the state of pass n+1 before pass n in at least 4 of 6 fixed-count toys | 4 of 6; in two of them the probe barely tells the passes apart (accuracy 0.40 and 0.45 over six passes) | held, weakly |
| B3 (40%) | along the last pass's signature, pass n+1 is nearer pass n-1 than pass n in at least 4 of 6 | 3 of 6 | **missed** |
| B4 (55%) | the reversion is larger in the fixed-count toys | medians 0.47 against -0.06 | held |
| B5 (50%) | the step from n to n+1 is larger than the one before in at least 4 of 6 | 1 of 6 | **missed** |

- **It depends on the task, and the pointer toys do what Inkling did.** Trained at 4 passes, both pointer toys are
  right at exactly 4 passes (accuracy 1.00) and nowhere else: 0.32 and 0.50 with 3 passes, 0.26 and 0.43 with 5,
  0.32 and 0.50 with 6, and between 0.32 and 0.52 up to 32 (one of the two is at 0.79 with 64). The state of
  pass 5 goes back to where pass 3 was (0.86 and
  0.74 of the way along the last pass's signature; the pass probe puts 78% and 68% of positions at pass 3), and
  the state of pass 6 is put at pass 4 again (89% and 73%), without the right answer. The readers' weights
  alternate too, less cleanly. That is a cycle of period 2 in what marks the pass, with the trained count at
  its peak.
- **The same toys trained with a sampled count do not.** Accuracy stays at 1.00 at 5 and 6 passes, the state of
  pass 5 is nearest that of pass 4, and nothing reverts (-0.26 and -0.16).
- **The parity and addition toys reach a fixed point by pass n** (relative step under 0.01), whether the count
  was fixed or sampled. An extra pass changes nothing, and in the fixed-count ones the "signature of the last
  pass" is 0.03 of the state or less. That is why B1, B3 and B5 missed: I had expected every fixed-count toy
  to break.
- For Inkling this is one worked case, not an explanation: a message-passing model trained at a fixed count,
  on a task where each pass does a different step, sits at a peak and cycles beyond it. Inkling's fourth pass
  wrote the marker back and lost 0.23 nats (D73). Whether its fifth pass clears the marker again, as the toy's
  does, is a prediction for Phase 4: I give it 55%, and 45% that the six-pass loss is below the five-pass loss.

*C. The "where found" test on toys with known answers* (8 message-passing toys, 1,617 direction sets).

| | Predicted | Found | |
|---|---|---|---|
| C1 | persistence follows the modulus (rank correlation at least 0.6); at least 80% of sets of modulus 0.95 or more exceed every control | 0.97 (0.94 in the reader's view); 81 of 85 (84 of 85) | held |
| C2 | at least 80% of the sets of modulus below 0.5 have a persistence below 0.6 | 1,107 of 1,139 | held |
| C3 | the antisymmetric part never changes the output by 1e-6 nats when the output layers read it | at most 7.5e-9, in 1,617 cases; its controls change it by up to 4.7 nats | held |
| C4 (55%) | fixed-count pointer toys: the antisymmetric part exceeds its median control when the next pass reads it, for at least half of the sets | 159 of 315, which is what chance gives | held by the letter |
| C5 (50%) | counter toys: at least 70% of operating points have a leading direction 0.3 inside the count subspace | 128 of 128; 0.70 at the median, where chance is 0.03 | held |
| C6 (50%) | counter toys: clearing that direction changes the output more than every control at 60% of operating points | 34 of 128 | **missed** |

- **Persistence is a faithful reading of the eigenvalue, and stays quiet where there is none.** It holds for
  edits of 19% of the state at the median, of which only a quarter are answered within 20% of the Jacobian's
  prediction. So on Inkling the persistence numbers can be trusted as what they are: the eigenvalue, at the size
  of a real edit.
- **The test can say that the output layers do not read a direction.** Where that is true by construction it
  returns zero, next to controls that return up to 4.7 nats. On Inkling it returned the opposite, and that was
  not the test always saying so.
- **Carried content sits along the leading directions, without an eigenvalue near 1.** In the counter toys the
  count has to travel through the state. The leading directions lie 0.44 to 0.54 inside the count subspace at
  the median (mid-spectrum directions: 0.09 to 0.19), yet the direction most inside it has an eigenvalue of
  0.46 and 0.66 at the median, and three of the four toys have no leading eigenvalue near 1 at all. A discrete
  value is held by pulling small errors back, which is a
  contracting map. So the directions of the leading eigenvalues are the right candidates, and "an eigenvalue
  near +1" was the wrong signature to wait for: its absence would not have meant that nothing is carried.
- **The test is blind to content that is held robustly.** Clearing the count's direction in what the next pass
  reads changes the counter toys' output by 3e-7 and 3e-9 nats at the median, which is the rounding of float32:
  the count survives the
  loss of one or two directions. C6 could not be decided at that size. A null in output effect from this test
  does not show that a direction carries nothing.
- Over all toys, with controls of matched size, a leading direction exceeds all 20 controls in 16% of sets when
  the next pass reads the edit and in 35% when the output layers do (mid-spectrum directions: 1% and 10%). On
  Inkling the figures were 41% and 61% near or above 1, and 27% and 47% below.

**D83. Inkling's fourth pass through the toy's lens, from stored states: predictions (mine).** 2026-12-03. No
model and no spend: the four-pass run of D73 stored the state of every pass at one position in twenty (1,879
positions on 220 prompts), and the full capture stored three-pass states on 2,247 other prompts. The pointer toys
of D82 went back, at the pass after the last trained one, to where the pass before the last had been. The same
three measurements on Inkling, in the reader's view: a probe for the pass index fitted on passes 1 to 3 of the
other prompts and applied to the state of pass 4; where pass 4 lies along the direction from the mean state of
pass 2 to that of pass 3; and which earlier state it is nearest. EXTRAPOLATION for this checkpoint, as every
statement about its fourth pass is.

| | Prediction | My probability |
|---|---|---|
| I1 | the probe puts the state of pass 4 at pass 2 for most positions (and not at pass 1 or pass 3) | 60% |
| I2 | along the last pass's signature, the state of pass 4 lies nearer that of pass 2 than that of pass 3 | 70% |
| I3 | of the three earlier states, the state of pass 4 is nearest that of pass 2 (median distance) | 55% |

**D84. Where Inkling's fourth state lies, scored; the next paid step prepared and not started (mine).**
2026-12-03. The analysis of D83 ran on the workstation from stored states (`loopmem.runs.inkling_extra_pass`;
`results/phase3/gpu_pass4_v1/extra_pass.md`): 1,879 positions on 180 prompts, the probe and the signature fitted
on 1,990 other prompts. EXTRAPOLATION for this checkpoint.

| | Predicted | Found | |
|---|---|---|---|
| I1 (60%) | the pass probe puts the state of pass 4 at pass 2 for most positions | at pass 1 for 72%, pass 2 for 9%, pass 3 for 18% | **missed** |
| I2 (70%) | along the last pass's signature the state of pass 4 is nearer pass 2 than pass 3 | 0.21 of the way from pass 2 to pass 3 | held |
| I3 (55%) | the state of pass 4 is nearest that of pass 2 | a tie: median distance 0.6336 to pass 1 and 0.6337 to pass 2 (pass 3: 0.92); nearest position by position: pass 2 for 50%, pass 1 for 47%, pass 3 for 3% | **missed**, by nothing |

- The probe is exact on passes 1 to 3 of the prompts it was not fitted on (accuracy 1.000).
- **Inkling's fourth pass goes back to the start of the loop, not one step back.** Its state lies among the states
  of passes 1 and 2, as near to one as to the other (cosine 0.80 with each, 0.57 with pass 3), and what tells
  the passes apart calls it a first pass. The pointer toys went back one step (pass 5 to where pass 3 was). So
  the toy's cycle of period 2 is not what Inkling shows. If Inkling cycles at all, a restart points to period 3:
  pass 5 like pass 2, pass 6 like pass 3.
- That replaces the guess of D82 (55% that pass 5 clears the marker), which I made before this look.

**The next paid step, prepared:** `configs/phase4_inkling_gpu_pass6.yaml`, the capture at six passes on the 220
prompts of the four-pass run, about 9 minutes on one H200, about $0.75. It is not started (D81). The runner is
tested at six passes on the small model. Predictions, written now:

| | Prediction | My probability |
|---|---|---|
| X1 | the driver is within 1e-3 of the library's forward at 6 passes on every prompt | 85% |
| X2 | passes 1 to 4 repeat the four-pass run: coordinate 2027 of block 3 after pass 4 within 0.5 of +25.1, loss with 4 passes within 0.01 of 2.60 | 90% |
| X3 | the coordinate is cleared after pass 5 (positive at fewer than half of the positions) | 30% |
| X4 | it is cleared after pass 6 | 50% |
| X5 | the loss with 6 passes is below the loss with 5 and with 4 | 45% |
| X6 | the pass probe puts the state of pass 5 mostly at pass 2 | 55% |
| X7 | and the state of pass 6 mostly at pass 3 | 45% |
| X8 | the loss with 5 passes is at least 0.1 nats above the loss with 3 | 70% |

**D85. The limit is the credit that is left (Brian's).** 2026-12-03. Brian: "$32 is what's left in credits. That's
the limit until about 9PM tonight." That settles D81's question: the limit is what the account holds, $32 from
here, until about 21:00 his time. I plan to stay under $30 of it. He had the list of what the money would go to
(the research model and Phase 4 among it) in two reports and answered both with the limit, so I take the limit
as the go for that list, cheapest and sharpest first, and report after each run. The six-pass run of D84 starts
now. He reads this session on his phone and cannot open the notes there; results go into the messages
themselves and onto one private page.

**D86. The research model at six passes: why now, and predictions (mine, inside the limit of D85).** 2026-12-03.
First run of `thinkingmachines/TML-d24-varloop-research` in this project. The model code is the code already read
for Inkling: the same class of transformers 5.24.1, and the library does not read `is_varloop`
(`NOTES/architecture_inkling.md`, section 7); the revision is the one pinned in Phase 0. The driver is checked
against the library's forward on every prompt.

Why this before anything else on the list: it is the twin the toys pointed at. A toy trained at a fixed count
goes back after its last trained pass and loses its answer; the same toy trained with a sampled count holds.
Inkling 2 Mini saw 3 passes only. The research model saw 1 to 5 and was then post-trained at 3. Same prompts
(the 220 of Inkling's four- and six-pass runs), capture only, about 10 minutes, about $0.85
(`configs/phase4_research_gpu_pass6.yaml`). Passes 1 to 5 are inside its training; pass 6 is extrapolation.

| | Prediction | My probability |
|---|---|---|
| R1 | the driver is within 1e-3 of the library's forward at 6 passes on every prompt | 85% |
| R2 | the loss with 4 passes is at most 0.05 nats above the loss with 3 (Inkling: 0.23 above) | 70% |
| R3 | the loss with 6 passes, which it never saw, is within 0.10 nats of the loss with 3 | 55% |
| R4 | the KL from the 3-pass output to the 4-pass output is below 0.15 nats (Inkling: 0.264) | 65% |
| R5 | a pass probe fitted on its own passes 1 to 3 puts the state of pass 4 mostly at pass 3: it stays, where Inkling's went back to pass 1 | 60% |
| R6 | the median step from pass 3 to pass 4 is below 0.6 of the state (Inkling: 0.875) | 55% |
| R7 | it has a marker of its own: some coordinate of block 3 whose mean changes by more than 20 between two consecutive passes among the first three (Inkling's 2027 goes from +30 to -6) | 40% |

**D87. Inkling 2 Mini at six passes: it runs its three passes again (mine).** EXTRAPOLATION for this checkpoint.
Job `6b119cce9a452457e185f180`, one H200, float32, 8 minutes, about $0.69: the 220 prompts of the four-pass run,
36,189 positions, capture only. Tables: `results/phase4/inkling_pass6_v1/d84_scores.md` and `extra_pass.md`.

| | Predicted | Found | |
|---|---|---|---|
| X1 | driver within 1e-3 of the library's forward at 6 passes | exactly 0 on all 220 prompts | held |
| X2 | passes 1 to 4 repeat the four-pass run | coordinate after pass 4 +25.15 (was +25.1), loss with 4 passes 2.604 (was 2.60) | held |
| X3 (30%) | the marker coordinate is cleared after pass 5 | +27.7, positive at every position | **missed** |
| X4 (50%) | it is cleared after pass 6 | -2.5, positive at 32% of positions | held |
| X5 (45%) | the loss with 6 passes is below the loss with 5 and with 4 | 2.407 against 2.585 and 2.604 | held |
| X6 (55%) | the pass probe puts the state of pass 5 mostly at pass 2 | 98% | held |
| X7 (45%) | and the state of pass 6 mostly at pass 3 | 99.9% | held |
| X8 | the loss with 5 passes is at least 0.1 nats above the loss with 3 | 0.215 above | held |

| After pass | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Coordinate 2027 of block 3 | +33.4 | +30.2 | -5.8 | +25.2 | +27.7 | -2.5 |
| Pass the probe takes its state for (share of positions) | 1 | 2 | 3 | 1 (72%) | 2 (98%) | 3 (99.9%) |
| Next-token loss with that many passes, nats | 2.94 | 2.76 | 2.37 | 2.60 | 2.59 | 2.41 |
| Entropy of the output | 2.78 | 2.67 | 2.28 | 2.74 | 2.50 | 2.31 |
| Readers' weight on block 3 when it reads (query, key, value, MoE) | | 0.90, 0.84, 0.82, 0.89 | 0.89, 0.77, 0.74, 0.88 | 0.60, 0.66, 0.53, 0.63 | 0.89, 0.80, 0.77, 0.88 | 0.88, 0.77, 0.74, 0.87 |
| Relative step from the pass before, median | | 0.48 | 1.00 | 0.88 | 0.59 | 0.85 |
| Experts shared with pass 1, 2, 3 | | | | 0.56, 0.54, 0.52 | 0.62, 0.66, 0.60 | 0.54, 0.61, 0.75 |

- **Beyond its trained count the loop goes round again, with period 3.** Pass 4 puts the state back near the
  start, pass 5 then acts as a second pass and pass 6 as a last pass: it clears the marker, reads as pass 3
  reads, takes three quarters of pass 3's experts, and the loss comes back down to within 0.04 nats of the
  three-pass loss.
- **The second round is a worse copy, not the same thing.** Pass 4 is the odd one: it reads block 3 far less than
  any trained pass does and its state is only roughly a first pass's (72% by the probe). The marker is cleared at
  68% of positions after pass 6, against 87% after pass 3. The six-pass loss is 0.04 above the three-pass loss.
- **For the brief's first question:** at the shipped count the state is not near a fixed point and not on a
  plateau. It is at one phase of a cycle of period 3, and the shipped count is the first point of that cycle at
  which the output is sharp. Measured to six passes on 220 prompts; whether the cycle goes on is not known.
- The guess of D84 (a restart points to period 3) was right, and the toy's period 2 was not the pattern. Seven of
  the eight predictions held; the one that missed was the one I thought unlikely.

**D88. Inkling at nine passes: predictions (mine).** EXTRAPOLATION. A third round on the same 220 prompts
(`configs/phase4_inkling_gpu_pass9.yaml`, about 11 minutes, about $0.95). Written with the research model's
six-pass run still going and before any of its results.

| | Prediction | My probability |
|---|---|---|
| Y1 | the driver is exact at 9 passes and passes 1 to 6 repeat the six-pass run (loss with 6 passes within 0.01 of 2.407) | 90% |
| Y2 | the pass probe puts the state of pass 7 mostly at pass 1 | 65% |
| Y3 | and the states of passes 8 and 9 mostly at passes 2 and 3 | 75% |
| Y4 | the loss with 9 passes is below the loss with 7 and with 8 | 70% |
| Y5 | the copy gets worse: the loss with 9 passes is above the loss with 6 (2.407) | 60% |
| Y6 | the marker is cleared after pass 9 at fewer positions than after pass 6 (68%) | 60% |

**D89. The research model at six passes: it settles (mine); and predictions for nine.** Job
`6b119e159a452457e185f3be`, one H200, float32, 7 minutes, about $0.62: the same 220 prompts, 36,189 positions,
capture only. Passes 1 to 5 are inside its training; pass 6 is EXTRAPOLATION. Tables:
`results/phase4/research_pass6_v1/d86_scores.md` and `extra_pass.md`.

| | Predicted | Found | |
|---|---|---|---|
| R1 | driver within 1e-3 of the library's forward at 6 passes | exactly 0 on all 220 prompts | held |
| R2 | loss with 4 passes at most 0.05 above the loss with 3 | 2.367 against 2.368 | held |
| R3 (55%) | loss with 6 passes within 0.10 of the loss with 3 | 2.369 | held |
| R4 | KL from the 3-pass to the 4-pass output below 0.15 | 0.009 | held |
| R5 (60%) | its own pass probe puts the state of pass 4 mostly at pass 3 | 96%; passes 5 and 6: 99% and 98% | held |
| R6 (55%) | median step from pass 3 to 4 below 0.6 | 0.22 | held |
| R7 (40%) | it has a marker coordinate of its own | none: no block-3 coordinate's mean moves by more than 2.6 from one pass to the next (Inkling's 2027: 36) | **missed** |

| With this many passes | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Research model: next-token loss, nats | 2.410 | 2.391 | 2.368 | 2.367 | 2.368 | 2.369 |
| Inkling 2 Mini: next-token loss, nats | 2.941 | 2.758 | 2.370 | 2.604 | 2.585 | 2.407 |
| Research model: relative step from the pass before | | 0.42 | 0.44 | 0.22 | 0.16 | 0.12 |
| Inkling 2 Mini: relative step from the pass before | | 0.48 | 1.00 | 0.88 | 0.59 | 0.85 |
| Research model: experts shared with the pass before | | 0.72 | 0.72 | 0.81 | 0.87 | 0.90 |
| Inkling 2 Mini: experts shared with the pass before | | 0.64 | 0.61 | 0.52 | 0.59 | 0.65 |

- **The research model settles.** From three passes on its loss is flat to 0.002 nats, each step is smaller than
  the one before, the output with one more pass differs by 0.009, 0.005 and 0.003 nats, and the state stays
  where the third pass left it. It has no marker of the pass: coordinate 2027 is between +4.8 and +7.4
  throughout.
- **The two checkpoints reach the same loss at three passes** (2.368 and 2.370 on these prompts) **in opposite
  ways.** The research model is 0.04 nats from there after one pass and creeps down. Inkling is 0.57 nats away
  after one pass and gets there in three distinct steps, which it then repeats.
- **This is the toys' contrast on the real pair.** Trained at one count on a programme of distinct steps: a
  cycle, with the trained count at its sharp phase. Trained with the count sampled: settling, and a plateau.
  Thinking Machines warn against comparing the two checkpoints directly, because their later training
  differs; the count seen in training is the difference this reading leans on, and it is not the only one.
- Six of seven predictions held.

Predictions for the research model at nine passes (`configs/phase4_research_gpu_pass9.yaml`; passes 6 to 9 are
extrapolation), written before it runs and before Inkling's nine-pass run has reported:

| | Prediction | My probability |
|---|---|---|
| Z1 | the driver is exact and passes 1 to 6 repeat the six-pass run | 90% |
| Z2 | the loss with 7, 8 and 9 passes is each within 0.01 of the loss with 3 | 75% |
| Z3 | the step from pass 8 to 9 is smaller than the step from 5 to 6 (0.117) | 80% |
| Z4 | its pass probe puts the states of passes 7, 8 and 9 at pass 3 for more than 90% of positions each | 85% |

**D90. Does the marker drive the cycle? The hold test, and predictions (mine).** 2026-12-03. Inside the limit of
D85; about 20 minutes on one H200, about $1.80 (`configs/phase4_reset_gpu.yaml`, a new runner,
`loopmem.runs.inkling_reset`, tested on the small model on both devices). EXTRAPOLATION wherever a run passes 3.

The six-pass run says what the loop does past its count and not why. The pilot's partial replay (7 prompts) said
that the counter content of the state tells a pass which pass it is. If so, the cycle can be steered: hand pass 4
the counter content of the second state, and it should act as a last pass again. Candidates, in the reader's
view: the two class-mean directions of the three passes; the single direction from the mean state of pass 2 to
that of pass 3; coordinate 2027 in both block sums. Controls: 20 random subspaces matched in dimension and in
variance within the edited pass (not pooled: D79). The fit is made on the workstation from the full capture's
stored states, on prompts the replay does not use.

| | Prediction | My probability |
|---|---|---|
| H1 | the pilot's edit at scale: with the class-mean directions taken from state 1, the probe takes the state pass 3 writes for a second pass at 80% of positions or more; every control stays under 10% | 75% |
| H2 | the hold test: with the class-mean directions taken from state 2, the probe takes the state pass 4 writes for a third pass at 60% of positions or more (unedited: 18%); every control stays under 30% | 60% |
| H3 | and the output stays sharp: the loss of that edited four-pass run is below the midpoint of the three-pass and four-pass losses on the same prompts | 50% |
| H4 | the single direction (pass 3 minus pass 2) does about as much as the two class-mean directions in the hold test (share read as a third pass within 0.15) | 55% |
| H5 | coordinate 2027 alone does not: under 50% read as a third pass | 60% |
| H6 | with the counter content of state 1, the state pass 4 writes is taken for a second pass at 60% of positions or more | 60% |
| H7 | after the hold edit and one more unedited pass, the output is nearer the unedited four-pass output than the unedited five-pass output (the run is one pass behind) | 55% |

**D91. Inkling at nine passes: a third round (mine).** EXTRAPOLATION. Job `6b119ff8eac0109646ac6cda`, one H200,
float32, 11 minutes, about $0.90: the same 220 prompts, capture only. Tables:
`results/phase4/inkling_pass9_v1/d88_scores.md` and `extra_pass.md`. All six predictions of D88 held.

| | Predicted | Found | |
|---|---|---|---|
| Y1 | driver exact; passes 1 to 6 repeat the six-pass run | exactly 0 on 220 prompts; loss with 6 passes 2.407 | held |
| Y2 (65%) | the probe puts the state of pass 7 mostly at pass 1 | 73% | held |
| Y3 | and the states of passes 8 and 9 mostly at passes 2 and 3 | 91% and 99.8% | held |
| Y4 | the loss with 9 passes is below the loss with 7 and with 8 | 2.426 against 2.622 and 2.568 | held |
| Y5 (60%) | the copy gets worse: the loss with 9 passes is above the loss with 6 | 2.426 against 2.407 | held |
| Y6 (60%) | the marker is cleared after pass 9 at fewer positions than after pass 6 | 62% against 68% | held |

| After pass | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Next-token loss with that many passes | 2.94 | 2.76 | 2.37 | 2.60 | 2.59 | 2.41 | 2.62 | 2.57 | 2.43 |
| Coordinate 2027 of block 3 | +33.4 | +30.2 | -5.8 | +25.1 | +27.7 | -2.5 | +25.6 | +26.2 | -1.2 |
| Pass the probe takes the state for | 1 | 2 | 3 | 1 (72%) | 2 (98%) | 3 (99.9%) | 1 (73%) | 2 (91%) | 3 (99.8%) |
| Entropy of the output | 2.78 | 2.67 | 2.28 | 2.74 | 2.50 | 2.31 | 2.72 | 2.49 | 2.30 |
| Relative step from the pass before | | 0.48 | 1.00 | 0.88 | 0.59 | 0.85 | 0.83 | 0.55 | 0.81 |

- **Three rounds, each a slightly worse copy of the one before.** At the sharp phase the loss is 2.370, 2.407
  and 2.426, and the marker is cleared at 87%, 68% and 62% of positions. The third round is closer to the second
  than the second was to the first: the loss rises by 0.037 and then by 0.019.
- **The off phases do not drift.** The loss with 4 and with 7 passes is 2.604 and 2.622; with 5 and with 8, 2.585
  and 2.568.
- So the answer to the brief's first question holds over nine passes: a cycle of period 3 whose sharp phase is
  the trained count and its multiples, slowly losing sharpness.

**D92. The research model at nine passes: still settled (mine).** Passes 6 to 9 are EXTRAPOLATION for it. Job
`6b11a0baeac0109646ac6e0e`, one H200, float32, 12 minutes, about $0.96: the same 220 prompts, capture only.
Tables: `results/phase4/research_pass9_v1/d89_scores.md` and `extra_pass.md`. All four predictions of D89 held.

| | Predicted | Found | |
|---|---|---|---|
| Z1 | driver exact; passes 1 to 6 repeat the six-pass run | exactly 0 on 220 prompts; loss with 6 passes 2.369 | held |
| Z2 | the loss with 7, 8 and 9 passes each within 0.01 of the loss with 3 | 0.003, 0.004 and 0.005 above | held |
| Z3 | the step from pass 8 to 9 smaller than from 5 to 6 | 0.080 against 0.117 | held |
| Z4 | the probe puts the states of passes 7, 8 and 9 at pass 3 for more than 90% of positions | 99.0%, 98.6%, 98.9% | held |

| With this many passes | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Research model: next-token loss | 2.410 | 2.391 | 2.368 | 2.367 | 2.368 | 2.369 | 2.371 | 2.372 | 2.374 |
| Inkling 2 Mini: next-token loss | 2.941 | 2.758 | 2.370 | 2.604 | 2.585 | 2.407 | 2.622 | 2.568 | 2.426 |
| Research model: relative step from the pass before | | 0.42 | 0.44 | 0.22 | 0.16 | 0.12 | 0.10 | 0.09 | 0.08 |
| Inkling 2 Mini: relative step from the pass before | | 0.48 | 1.00 | 0.88 | 0.59 | 0.85 | 0.83 | 0.55 | 0.81 |

- The research model's loss is lowest at 4 passes and creeps up by about 0.0015 nats a pass after that; the
  steps keep shrinking, slowly (0.08 of the state at pass 9, where the frozen threshold for "converged" is 0.01).
  It is settling and has not settled.
- Inkling at 9 passes is 0.05 nats worse than the research model at 9 and equal to it at 3.

**D93. The sweep to 33 passes on both checkpoints: predictions (mine).** The brief's Phase 4 sweep (1 to 32),
on the prompts of at most 128 tokens (140 prompts, 20 per category), about 12 minutes and $1 each
(`configs/phase4_inkling_gpu_pass33.yaml`, `configs/phase4_research_gpu_pass33.yaml`). EXTRAPOLATION past 3
for Inkling and past 5 for the research model. The trajectory classes come afterwards from the stored states
with the frozen thresholds; no twin run is made, so "chaotic" cannot be assigned. Written while the hold test of
D90 is still running and before any of its results.

| | Prediction | My probability |
|---|---|---|
| V1 | Inkling still cycles at the end: the probe puts the state of pass 33 at pass 3 for 90% of positions or more, and that of pass 31 at pass 1 for half or more | 80% |
| V2 | its sharp phase holds up: the loss with 33 passes is within 0.10 nats of the loss with 9 on the same prompts | 60% |
| V3 | in every one of the 11 rounds the loss at the multiple of 3 is below the loss at the two counts before it | 60% |
| V4 | the frozen classifier calls fewer than 10% of Inkling's trajectories cyclic at 32 passes: the return after three passes is far from exact | 75% |
| V5 | the research model's median step at pass 33 is below 0.03 of the state | 40% |
| V6 | the frozen classifier calls at least half of the research model's trajectories converged at 32 passes | 15% |
| V7 | the research model's loss with 33 passes is within 0.05 nats of its loss with 3 | 55% |

**D94. The hold test, scored: the counter content steers the cycle (mine).** EXTRAPOLATION wherever a run passes
3. Job `6b11a2d2eac0109646ac7026`, one H200, float32, 23 minutes, about $1.92: 35 held-out prompts (5 per
category, 1,328 tokens), four edits, each with three candidates, 20 controls per candidate matched within the
edited pass, and the whole state. Tables: `results/phase4/reset_v1/tables.md`. Six of the seven predictions of
D90 held; H3 landed on the line.

| | Predicted | Found | |
|---|---|---|---|
| H1 (75%) | pass 3, handed the class-mean content of state 1, writes a state the probe takes for a second pass at 80% of positions or more; controls under 10% | 88.7%; controls 0.0% | held |
| H2 (60%) | the hold test: pass 4, handed the content of state 2, writes a state taken for a third pass at 60% or more; controls under 30% | 100.0% (unedited 6.6%); controls 5.6 to 8.6% | held |
| H3 (50%) | and the loss of that four-pass run is below the midpoint of the three-pass and four-pass losses | 2.9115 against a midpoint of 2.9115 (2.832 and 2.991): 49.96% of the gap recovered | missed, by 0.00006 nats |
| H4 (55%) | the single direction (pass 3 minus pass 2) does about as much as the two class-mean directions | 99.9% against 100.0%; loss 2.908 | held |
| H5 (60%) | coordinate 2027 alone does not: under 50% | 9.4% (controls 5.1 to 8.3%) | held |
| H6 (60%) | with the content of state 1, pass 4 writes a state taken for a second pass at 60% or more | 99.6% (unedited 29.8%) | held |
| H7 (55%) | after the hold edit and one more unedited pass, the output is nearer the unedited four-pass output than the five-pass one | KL 0.066 against 0.111; loss 2.991, the unedited four-pass loss to three decimals (five-pass: 2.942) | held |

- **One or two directions of the state decide which pass a pass is.** Pass 4 read the third state with two
  directions (of 4,608) taken from the second state, and acted as a last pass: the marker coordinate ends at
  +3.0 (unedited pass 4: about +26; pass 3: -3.7), it picks 75% of pass 3's experts (unedited 62%), and the
  output's KL from the three-pass output falls from 0.235 to 0.063 nats. One direction alone does the same
  (+3.5, 75%, 0.065). No random subspace of the same variance does anything (state likeness 0.002 to 0.007
  against 0.73).
- **The run is then one pass behind.** One unedited pass later it gives the four-pass output, not the five-pass
  one. The edit moved the phase of the cycle and nothing else.
- **Half the loss comes back, not all of it.** The held pass is a last pass applied to a state that a last pass
  has already written; the bootstrap interval over prompts for the share of the gap recovered is 0.17 to 0.70.
- **The marker coordinate is a small part of it.** Coordinate 2027 alone moves the written state 8% of the way
  and the loss by 0.017 nats; the direction that works is spread over many coordinates.
- The pilot's replay holds at five times its size: 88.7% of positions (pilot: 7 prompts), and the loss moves from
  the three-pass value (2.832) towards the two-pass value (3.072): 2.923.

**D95. The sweep to 33 passes, scored: Inkling keeps a round of three, the research model keeps moving a
little (mine).** EXTRAPOLATION past 3 for Inkling and past 5 for the research model. Jobs
`6b11a446eac0109646ac7163` (Inkling 2 Mini) and `6b11a448eac0109646ac7165` (research model), one H200 each,
float32, 18 and 17 minutes, about $1.49 and $1.44: the 140 prompts of at most 128 tokens (5,025 positions),
capture only; the driver repeats the library exactly at 33 passes on all 140 (largest logit difference 0).
Tables: `d93_scores.md`, `extra_pass.md` and `classes.md` in `results/phase4/inkling_pass33_v1` and
`results/phase4/research_pass33_v1`. Five of the seven predictions of D93 held.

| | Predicted | Found | |
|---|---|---|---|
| V1 (80%) | Inkling still cycles: the probe puts the state of pass 33 at pass 3 for 90% or more, that of pass 31 at pass 1 for half or more | 96% and 56% | held |
| V2 (60%) | the loss with 33 passes is within 0.10 nats of the loss with 9 | 3.004 against 2.970 | held |
| V3 (60%) | in all 11 rounds the loss at the multiple of 3 is below the loss at the two counts before | all 11 | held |
| V4 (75%) | the frozen classifier calls fewer than 10% of Inkling's trajectories cyclic at 32 passes | 3.6% (96.4% unclassified) | held |
| V5 (40%) | the research model's median step at pass 33 is below 0.03 | 0.053, and level since pass 20 | missed |
| V6 (15%) | the classifier calls at least half of its trajectories converged at 32 | 4.3% converged, 11.8% cyclic, 83.9% unclassified | missed, as the probability said |
| V7 (55%) | its loss with 33 passes is within 0.05 nats of its loss with 3 | 2.876 against 2.855 | held |

| Passes | 1 | 2 | 3 | 4 | 5 | 6 | 9 | 12 | 18 | 24 | 30 | 31 | 32 | 33 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini: loss | 3.459 | 3.259 | 2.892 | 3.125 | 3.081 | 2.944 | 2.970 | 2.980 | 2.999 | 2.999 | 3.005 | 3.184 | 3.104 | 3.004 |
| Research model: loss | 2.892 | 2.884 | 2.855 | 2.856 | 2.858 | 2.860 | 2.867 | 2.869 | 2.871 | 2.875 | 2.876 | 2.877 | 2.876 | 2.876 |
| Inkling 2 Mini: step | | 0.47 | 0.95 | 0.82 | 0.54 | 0.76 | 0.72 | 0.71 | 0.71 | 0.70 | 0.70 | 0.75 | 0.50 | 0.70 |
| Research model: step | | 0.41 | 0.43 | 0.20 | 0.14 | 0.10 | 0.066 | 0.058 | 0.056 | 0.053 | 0.053 | 0.053 | 0.053 | 0.053 |

(The step in a column is the one into that pass. These prompts are the short ones, so the losses are higher
than on the 220 prompts of D87 to D92.)

- **Inkling settles into a round of three, not into a state.** From about pass 20 every round repeats the one
  before in its averages: loss 3.185, 3.104, 3.004; steps of 0.50, 0.70 and 0.75 of the state; marker
  coordinate +25.4, +24.2, +0.9; output entropy 3.12, 2.90, 2.76. The sharp phase stays at the multiples of 3
  and ends 0.11 nats worse than at 3 passes; most of that loss comes in the first three rounds.
- **The round is not exact.** The state after pass 33 is 12% away from the state after pass 30 (median over
  positions; a tenth of positions under 5%, a tenth over 28%), and that distance stopped shrinking near pass
  20. Under the frozen thresholds 3.6% of trajectories are cyclic and the rest unclassified. Whether what is
  left is noise that two nearby runs share or motion that separates them is what the twin run of D96 measures.
- **The research model does not reach a fixed point either.** Its step stops shrinking at 5.3% of the state
  (level from pass 20), consecutive updates point against each other (cosine -0.8), and the classifier calls
  4% of its trajectories converged. Its output does settle: the KL between the outputs of consecutive pass
  counts is 0.0012 nats from pass 20 on (Inkling: 0.16 to 0.25), and the loss creeps up by 0.021 nats over
  30 passes.
- **Answer to the brief's Phase 4 question** (at n = 3, is the state near a fixed point, mid-trajectory, or at
  one phase of a cycle?): for Inkling 2 Mini, one phase of a cycle of period 3 that persists to 33 passes and
  is driven by the counter content of the state (D94). For the research model, near the start of a plateau in
  the output, with a state that keeps moving by a twentieth of its length.
- The classes here rest on the 467 stored positions of 114 prompts and have no twin, so "chaotic" could not be
  assigned. D96 classifies every position with a twin.

**D96. Twin runs to 33 passes on both checkpoints: predictions (mine).** The brief's class "chaotic" needs two
runs from nearby states, and the sweep of D95 leaves open what the inexact part of Inkling's round is. A new
runner (`loopmem.runs.inkling_twin`, tested on the small model on both devices) runs each of the 140 prompts
twice, the second time with the state of pass 1 moved at every position by the frozen relative size (1e-4), and
applies the frozen classifier to every position (5,025; I first wrote 4,885 here, a miscount) at the brief's pass counts from 4 up. About 18 minutes
and $1.50 for each checkpoint (`configs/phase4_inkling_gpu_twin33.yaml`, `configs/phase4_research_gpu_twin33.yaml`).
EXTRAPOLATION past 3 for Inkling and past 5 for the research model. Both models choose experts by a hard top-k,
so a pass is not a continuous map: a small difference can flip a choice. That is the reason for T1.

| | Prediction | My probability |
|---|---|---|
| T1 | Inkling: two nearby runs do not come together: the median distance between them after pass 33 is above the starting 1e-4 of the state | 70% |
| T2 | Inkling: the frozen classifier calls at least 10% of positions chaotic at 32 passes | 50% |
| T3 | Inkling: the two outputs at 33 passes are still close: KL below 0.01 nats | 45% |
| T4 | Research model: the two runs come together: the median distance after pass 33 is below the starting value | 55% |
| T5 | Research model: the classifier calls fewer than 5% of positions chaotic at 32 passes | 60% |
| T6 | Both checkpoints, at the shipped 3 passes: the KL between the two outputs is below 1e-5 nats | 75% |
| T7 | With the twin, fewer than 10% of Inkling's positions are cyclic at 32 passes and fewer than 10% of the research model's are converged (the sweep's classes repeat on ten times the positions) | 75% |

**D97. Holding the counter at every pass beyond three: predictions (mine).** About 15 minutes on one H200,
about $1.30 (`configs/phase4_hold_gpu.yaml`; `held_run` in `loopmem.interventions.counter_swap`, tested on the
small model). EXTRAPOLATION. The hold test (D94) moved the phase of the round once. If the same edit is made at
every pass from the fourth to the twelfth, each of them acts as a last pass. The question is what a last pass
does when it is applied again and again: the research model reaches a plateau by training; can Inkling be
held on one by two directions of its state? Same 35 prompts and the same fit as D94; candidates: the two
class-mean directions and the single direction from pass 2 to pass 3; three controls each. Written while the
twin runs of D96 are in progress and before any of their results.

| | Prediction | My probability |
|---|---|---|
| P1 | under the hold the probe takes every written state (passes 4 to 12) for a third pass at 90% of positions or more | 80% |
| P2 | the output does not stay at the three-pass level: the loss with 12 held passes is more than 0.10 nats above the three-pass loss (2.832 on these prompts; one held pass: 2.912) | 65% |
| P3 | the held run settles more than the unedited one: its median step into pass 12 is below 0.30 of the state (unedited: 0.50 to 0.75) | 55% |
| P4 | the held run at 12 passes has a lower loss than the unedited run averaged over its last round (passes 10, 11 and 12) | 70% |
| P5 | and a lower loss than the unedited run at 12 passes, which is itself a sharp phase | 40% |
| P6 | with random directions held instead, the loss at 12 passes stays within 0.02 nats of the unedited loss, for all three controls of both candidates | 85% |

**D98. The twin runs, scored: two nearby runs either come together or end a tenth of the state apart (mine).**
EXTRAPOLATION past 3 for Inkling and past 5 for the research model. Jobs `6b11ababeac0109646ac7ae2` (Inkling 2
Mini) and `6b11abac9a452457e1860275` (research model), one H200 each, float32, 13 minutes each, about $1.12 and
$1.05: the 140 prompts, 5,025 positions, 33 passes, each prompt twice from states 1e-4 apart. Tables:
`results/phase4/inkling_twin33_v1/tables.md` and `results/phase4/research_twin33_v1/tables.md`; the figure of
section 9 of the brief is `results/phase4/figures/passes.png`. Four of the seven predictions of D96 held.

| | Predicted | Found | |
|---|---|---|---|
| T1 (70%) | Inkling: the median distance between the two runs after pass 33 is above the starting 1e-4 | 1.1e-6: at the median position the runs come together | missed |
| T2 (50%) | Inkling: at least 10% of positions chaotic at 32 passes by the frozen rule | 39.5% | held |
| T3 (45%) | Inkling: the two outputs at 33 passes within 0.01 nats | 0.0066; the top token agrees at 98.2% of positions | held |
| T4 (55%) | Research model: the median distance after pass 33 is below the starting value | 4.7e-7 | held |
| T5 (60%) | Research model: fewer than 5% chaotic at 32 passes | 15.5% | missed |
| T6 (75%) | Both, at the shipped 3 passes: KL between the two outputs below 1e-5 nats | 4.7e-5 and 4.3e-5 | missed |
| T7 (75%) | The sweep's classes repeat: under 10% of Inkling's positions cyclic and under 10% of the research model's converged at 32 | 3.5% and 4.3% | held |

| Class at 32 passes (5,025 positions each) | converged | cyclic | chaotic | drifting | unclassified |
|---|---|---|---|---|---|
| Inkling 2 Mini | 0.0% | 3.5% | 39.5% | 0.0% | 57.0% |
| Research model | 4.3% | 12.6% | 15.5% | 0.0% | 67.6% |

- **The outcome is all or nothing, prompt by prompt.** On 74 of Inkling's 140 prompts the two runs come
  together at every position, down to rounding (median distance 7e-7 of the state). On the other 66 one
  position comes apart and every position after it in the prompt is apart too (66 of 66). For the research
  model: 101 prompts together, 39 apart. The classifier's "chaotic" positions are those.
- **What comes apart does so in a jump, early, and stays apart.** Three quarters of the separated positions
  cross 1% of the state by pass 7, growing 12-fold in that one pass (median); 0.9% of Inkling's positions that
  are apart at pass 12 are together again at pass 33. I had explained my T1 by the hard top-k choice of
  experts, the one discontinuous step in a pass. The pattern fits it; the run did not record the experts, so
  it is not shown.
- **The size of the separation is the size of the motion that is left.** Separated runs end 12% of the state
  apart on Inkling (quartiles 8% to 17%) and 5% on the research model (3% to 8%). Those are the two numbers of
  D95: Inkling's state is 12% away from where it was one round earlier, and the research model's keeps moving
  by 5% a pass.
- **It starts inside the trained passes.** After pass 3, 6.8% of Inkling's positions and 5.1% of the research
  model's are already more than 1% of the state apart (29 and 30 of the 140 prompts have a position more
  than 0.1% apart), from a difference of
  one part in ten thousand. The output barely notices: 5e-5 nats, the same top token at 99.9% of positions.
  My T6 expected less than that.
- **The outputs stay close on both.** At 33 passes: 0.0066 nats and 98.2% the same top token on Inkling,
  0.0003 nats and 99.8% on the research model.
- The brief's "chaotic" asks for exponential separation. The frozen rule (a growth rate of the log distance
  above 0.1 a pass until the runs are a tenth apart) is met by a jump as well as by steady growth, and what is
  seen here is a jump to a bounded distance. I report the class as the frozen rule gives it and say so.

**D99. Holding the counter at every pass beyond three, scored: the state settles and the output drifts
(mine).** EXTRAPOLATION. Job `6b11ad69eac0109646ac7c36`, one H200, float32, 7.5 minutes, about $0.62: the 35
prompts of the hold test; from the fourth pass to the twelfth every pass reads its state with the counter content
of the unedited second state; two candidates, three controls each. Tables: `results/phase4/hold_v1/tables.md`.
Four of the six predictions of D97 held.

| | Predicted | Found | |
|---|---|---|---|
| P1 (80%) | every written state is taken for a third pass at 90% of positions or more | 100% at every pass from 4 to 12 | held |
| P2 (65%) | the loss with 12 held passes is more than 0.10 nats above the three-pass loss | 3.058 against 2.832 | held |
| P3 (55%) | the median step into pass 12 is below 0.30 of the state | 0.108 (unedited 0.588) | held |
| P4 (70%) | the held run at 12 passes has a lower loss than the unedited run averaged over passes 10 to 12 | 3.058 against 2.963 | missed |
| P5 (40%) | and a lower loss than the unedited run at 12 passes | 3.058 against 2.926 | missed |
| P6 (85%) | with random directions held, the loss at 12 passes stays within 0.02 nats of the unedited loss | 2.922 to 2.929 against 2.926, all six controls | held |

| After pass | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| Held: next-token loss | 2.832 | 2.912 | 2.948 | 2.972 | 2.996 | 3.013 | 3.031 | 3.039 | 3.055 | 3.058 |
| Unedited: next-token loss | 2.832 | 2.991 | 2.942 | 2.903 | 3.014 | 2.940 | 2.923 | 3.019 | 2.945 | 2.926 |
| Held: median step into the pass | 0.93 | 0.42 | 0.29 | 0.21 | 0.16 | 0.14 | 0.13 | 0.12 | 0.11 | 0.11 |
| Unedited: median step into the pass | 0.93 | 0.81 | 0.50 | 0.66 | 0.72 | 0.49 | 0.60 | 0.67 | 0.48 | 0.59 |
| Held: KL from the three-pass output | 0 | 0.063 | 0.101 | 0.136 | 0.163 | 0.189 | 0.212 | 0.231 | 0.247 | 0.261 |

- **Two directions are enough to stop the round.** With the counter content held, every pass from the fourth
  on acts as a last pass, the marker stays cleared (about +0.5), and the steps shrink from 0.93 to 0.11 of
  the state where the unedited run keeps stepping by 0.5 to 0.7. The single direction does the same (step
  0.109, loss 3.037 at 12 passes). Random directions change nothing.
- **A last pass applied again is not harmless.** The output moves away from the three-pass output at every
  held pass and the loss rises by 0.23 nats in nine of them, ending above every phase of the unedited round.
  The one-pass hold of D94 was the best of it. I had given P4 70%: I expected a held run to beat the average
  of a round, and it does not.
- So the round is not what stands between Inkling and a plateau like the research model's. Stopping the
  round gives a state that settles, on an output that is worse than cycling. A pass count the model can run
  past has to be trained in.

**D100. The two-page note is drafted (mine).** 2026-12-03. `report/note.md` with `report/figures/` (the two
figures of section 9 of the brief, made by `loopmem.runs.phase4_figure` and `loopmem.runs.phase3_figure` from
stored outputs). Neutral third person, for Brian to edit and send; not sent. Choices in it that are mine:

- The first figure follows the approved plan revision (section 5): loss, raw and angular step and class
  fractions against the pass count for both checkpoints, the research model's training range shaded, n = 3
  marked. The task measure is next-token loss, not accuracy on an answer: the answer measure of Phase 3 scores
  a token that often does not carry the answer.
- It carries the causal result on the pass counter, which the plan revision asked for "if it holds".
- It is about 1,250 words with its tables, a little over two pages with the figures. The paragraph on trajectory
  classes and the methods list are where to cut.
- It does not contain the statement removed in D74, and makes no claim about experience.
- A copy for reading on a phone is published privately; it is rebuilt from `report/note.md` and is not the
  source.

**D101. Phase 5 is approved; the toy part starts (Brian's decision; the design is mine).** 2026-12-03. Brian:
"Go ahead with phase 5". The brief: "Do the toy model first; only move to Inkling if the toy result is clear."
I read the approval as covering the toy part now, which costs nothing (it trains on the workstation's CPU). The
step on Inkling is a fine-tuning run on a rented GPU: the brief makes any fine-tuning run and any cloud spend a
separate ASK, my estimate for it is $75 to $150 or more (`NOTES/compute.md`), and today's limit has about $21
left. So I will bring the toy result and a priced proposal before anything is run on Inkling.

*Test bed.* The Inkling-like toy (`msg`) on the pointer task: the one case in Phase 1 where a toy trained at a
fixed count (4) is right at that count and nowhere else (0.27 to 0.53 at other counts), as Inkling 2 Mini is
sharp at 3 passes only. Its twin trained with 1 to 6 passes holds its answer through 6 and then decays (0.61 at
64 passes), so there is room above it too. The parity and addition toys do not break at any count and the
Huginn-like toy with a sampled count already holds at 64 passes (0.97 to 0.99): nothing to induce there, so
they are left out. Two seeds per arm, as in Phase 1.

*The three mechanisms* (`loopmem.toy.models`, off by default, tested):

1. Protected register: the last r of the 64 residual coordinates are zeroed in the prelude's output and in what
   the coda reads. r = 4, 8, 16 (the brief's 16, 32, 64 are for a width of 2,304).
2. Randomised pass count: the count is drawn uniformly from 1 to 6 at every step (1 to 12 in one arm).
3. Explicit carry: `S_k = g * S_(k-1) + (1 - g) * new`, a learned gate per coordinate, nearly closed at the
   start (g = 0.12). The message gate the toy already has acts inside each layer's input; this one acts on the
   state itself and can hold it.

*Arms* (`configs/phase5_toy_train.yaml`): from scratch with the Phase 1 budget (12,000 steps), or fine-tuning
the fixed-count toy of Phase 1 for 6,000 steps at a third of the learning rate, with the whole model or only
its loop block updated (core layers, readers, gates, carry gate), which is the toy's version of the brief's
"LoRA on the loop block only". The fine-tuned arms are what would be done to Inkling.

*Measures*, in `loopmem.runs.toy_phase5` (being written while the models train; no result is seen before the
predictions below are committed): accuracy at 1 to 64 passes; the frozen trajectory classes with twins; for a
register, its share of the state's variance, the effect of mean-ablating it between passes next to 20 random
subspaces matched within the pass, and the eigenvalues of the pass map's Jacobian inside it next to the same
controls; for a carry, how far the gate opens and where.

| | Prediction | My probability |
|---|---|---|
| Q1 | fine-tuning the fixed-count toy with a sampled count, whole model: at least 0.98 at 4, 5 and 6 passes, both seeds | 85% |
| Q2 | the same with only the loop block updated | 70% |
| Q3 | neither holds at depth: accuracy at 64 passes below 0.9 for both seeds of both arms | 75% |
| Q4 | with the range doubled (1 to 12), loop only: at least 0.98 at 12 passes, both seeds | 65% |
| Q5 | and that arm holds at 64 passes (0.9 or more, both seeds): stability does not stop at the trained range | 35% |
| Q6 | a register does not change what a fixed count does: all six from-scratch register toys at a fixed count are solved at 4 passes and below 0.6 at 5 | 80% |
| Q7 | the loop does not single the register out: in the r = 8 fixed toys, ablating it between passes hurts no more than the worst of 20 matched random subspaces, in at least one seed | 70% |
| Q8 | no eigenvalue near 1 inside it: the leading eigenvalue of the register block of the Jacobian is not within 0.2 of 1 in modulus, in at least one seed of the r = 8 fixed toys | 70% |
| Q9 | a register added to the trained toy with only the loop updated: solved again at 4 passes, both seeds | 60% |
| Q10 | a carry trained at a fixed count does not hold: accuracy at 8 passes below 0.9, both seeds | 75% |
| Q11 | a carry trained with a sampled count holds at depth: 0.9 or more at 64 passes, both seeds (the sampled toy without it: 0.61) | 50% |
| Q12 | a carry added to the trained toy and fine-tuned with a sampled count, loop only, holds at 64 passes, both seeds | 35% |

**D102. Phase 5 on the toys, scored: a randomised count is what works, and it works by fine-tuning the loop
(mine).** 2026-12-03. 24 toy models trained on the workstation's CPU in 3 hours 45 minutes (26 CPU-hours over
8 workers), at no cost; `results/phase5/train_manifest.json`. Analysis of those and the four Phase 1 baselines:
`results/phase5/analysis/tables.md`; the note: `results/phase5/SUMMARY.md`. Nine of the twelve predictions of
D101 held.

| | Predicted | Found (seed 0, seed 1) | |
|---|---|---|---|
| Q1 (85%) | the fixed-count toy fine-tuned with 1 to 6 passes, whole model: 0.98 or more at 4, 5 and 6 | 1.00, 1.00, 0.999 and 1.00, 1.00, 1.00 | held |
| Q2 (70%) | the same with the loop block only | 1.00, 1.00, 1.00 and 0.999, 1.00, 1.00 | held |
| Q3 (75%) | neither holds at depth: below 0.9 at 64 passes | 0.57, 0.53 and 0.58, 0.66 | held |
| Q4 (65%) | range 1 to 12, loop only: 0.98 or more at 12 passes | 1.00, 1.00 | held |
| Q5 (35%) | and 0.9 or more at 64 passes, both seeds | 0.86, 1.00 | missed, by one seed |
| Q6 (80%) | all six register toys at a fixed count: solved at 4 passes, below 0.6 at 5 | 0.998 to 1.00 at 4; 0.28 to 0.48 at 5 | held |
| Q7 (70%) | r = 8 fixed: clearing the register hurts no more than the worst of 20 controls, in at least one seed | in both: 0.015 and 0.059 against 0.14 and 0.12 | held |
| Q8 (70%) | r = 8 fixed: the register block's leading eigenvalue is not within 0.2 of 1, in at least one seed | 0.17 and 0.20 | held |
| Q9 (60%) | a register added to the trained toy, loop only: solved again at 4 passes | 1.00, 1.00 | held |
| Q10 (75%) | a carry at a fixed count does not hold: below 0.9 at 8 passes | 0.49, 0.50 | held |
| Q11 (50%) | a carry with a sampled count: 0.9 or more at 64 passes, both seeds | 1.00, 0.75 | missed, by one seed |
| Q12 (35%) | a carry added to the trained toy, sampled count, loop only: 0.9 or more at 64 passes | 0.50, 0.56 | missed, as the probability leaned |

- **Item 2 of the brief works and is the only one that works by fine-tuning.** The loop block of the
  fixed-count toy, fine-tuned with a randomised count, is right at every count in the range; the horizon
  follows the range (1 to 12: perfect through 12, and 0.86 and 1.00 at 64).
- **Items 1 and 3 need the randomised count and need training from scratch.** At a fixed count the register
  and the carry change nothing. With a randomised count from scratch the carry latches (0.99 or more through
  16 passes; 1.00 and 0.75 at 64, against 0.61 without it) and the register meets all four conditions of the
  brief's scratch-subspace test in both seeds: the first time anything in this project has. Added to the
  trained toy by fine-tuning the loop, neither is taken up.
- **No eigenvalue moves towards 1**: 0.15 to 0.42 inside the register, in every arm.
- What I did not expect: one fine-tuned toy (range 1 to 12, seed 1) holds a perfect answer at 64 passes while
  half its trajectories are cyclic with a step of 0.44 of the state. An answer can survive a state that does
  not settle, which is what Inkling's round of three also shows at its sharp phase.
- *What follows for the step on Inkling* (the brief: "only move to Inkling if the toy result is clear"): the toy
  result is clear for the randomised count and it says the register hook and an added carry would not be taken
  up by fine-tuning. So the arm worth its cost is LoRA on the loop block with a randomised pass count, and the
  register hook of item 4 is at best a second arm. That step is a fine-tuning run on a rented GPU: a separate
  ASK, put to Brian with a price.

**D103. Phase 5 on Inkling: Brian's go, how I read it, and the design (his decision; the reading and the design
are mine).** 2026-12-03. I put two questions to Brian with the toy results: whether a ten-minute timing run
(about $1) is a go, and whether, if the timed price of the fine-tune comes in under what is left of today's
limit, I may run it or should show him the number first. His answer: "Go ahead." I first read it as yes to both, on
the condition I named (the fine-tune fits in what is left of the $32). Then I looked at the clock: his answer
came after 21:00 his time, and the limit I had conditioned on was "$32 ... until about 9PM tonight" (D85). So
the timing run goes ahead on his answer, which he gave knowing the time (launched 21:50, job
`6b1254a69a452457e186c7a3`), and the fine-tune does not: I have no limit for after 21:00, and I had told him I
would wait for the number unless he said otherwise. I bring him the timed price and wait.

*What is fine-tuned* (`loopmem.hooks.inkling_lora`): low-rank adapters (rank 16) on the query, key, value and
output projections of the 12 core layers' attention, and, updated directly, the 48 message readers and the 48
message gates of the core layers. Nothing else: not the experts or their routers, not the prelude, the coda,
the read-out or the unembedding. This is the brief's "LoRA on the loop block only" and the toy's `ftS-loop`
arm.

*How:* next-token loss, the pass count drawn uniformly from 1 to 6 at every step, float32 throughout, on 1,681
prompts of prompt set version 2 (228,000 tokens with a cap of 512 a prompt) that no evaluation of Phases 3 and
4 on more than three passes uses (not the 220 of the nine-pass runs, not the 140 of the sweep, not the 247
held out for the hold tests); the two control categories are left out of training (`data/phase5_ft_train_ids.json`). Evaluation on
the 140 prompts of the 33-pass sweep, before and after, through the step-by-step driver.

*Not done, by the toy's result:* the register hook of the brief's item 4 and an added carry. Added to a trained
toy by fine-tuning, neither was taken up (D102).

*First:* a timing run of 16 steps (`configs/phase5_inkling_ft_timing.yaml`), because no backward pass has been
run on this model and my $75 to $150 was a guess. Predictions for the real run are written after it and before
the real run.

**D104. The fine-tune of Inkling's loop block: predictions, written while the timing run is still going and
before any number from it (mine).** For the run of D103 if Brian approves it: adapters and gates trained with
1 to 6 passes, evaluated before and after with 1 to 12 passes on the 140 prompts of the sweep. Shipped model on
those prompts (D95): loss 3.459, 3.259, 2.892, 3.125, 3.081, 2.944 with 1 to 6 passes, and marker coordinate
+33.2, +30.3, -4.2 after passes 1 to 3. The fine-tuned model is not the shipped model; these are induced
results.

| | Prediction | My probability |
|---|---|---|
| F1 | the round of three is gone inside the range: the fine-tuned model's loss with 4, 5 and 6 passes is each within 0.05 nats of its loss with 3 | 60% |
| F2 | the shipped count is not paid for it: its loss with 3 passes is at most 0.03 nats above the shipped 2.892 | 75% |
| F3 | fewer passes become usable: the loss with 1 pass and with 2 passes each falls by more than 0.15 nats | 70% |
| F4 | past the range the loss is not flat: over 7 to 12 passes its largest and smallest values differ by more than 0.05 nats | 55% |
| F5 | the marker stops singling out the third pass: the difference between the marker coordinate after pass 2 and after pass 3 falls below half its shipped size (34.5) | 45% |
| F6 | a plateau at about the shipped level: the mean loss over 3 to 6 passes is below 2.942 (the shipped 3-pass loss plus 0.05) | 55% |

**D105. A budget of $100 (Brian's decision).** 2026-12-03, about 22:00. Brian: "I have added $80 to the
account. So at the time of my message there should have been $100. That is your budget". I read "my message" as
his "Go ahead." of D103, so the $100 counts from there and the two timing runs come out of it. It replaces the
question I had left open in D103: the fine-tune of Inkling's loop block may be launched without a further go,
as long as it and its evaluation stay inside the $100. Spent of it is logged in `NOTES/compute.md` under the
heading for after 21:00. I keep a margin of $10 unspent.

**D106. The timing run, the price, and three arms (mine, inside the budget of D105).** 2026-12-03, 22:05.

*Timing.* The first attempt (`6b1254a69a452457e186c7a3`, 2.5 minutes, about $0.21) ran out of GPU memory at
its first training step: in float32 the weights take 98 of the card's 140 GiB and the activations kept for the
backward pass did not fit beside them. With the library's gradient checkpointing (the same gradients, checked
on the small model to 1e-6) the second attempt ran (`6b12561c9a452457e186cdef`, 3 minutes, about $0.25):
16 steps of about 1,000 tokens, 0.75 s a step at 1 pass and 3.3 s at 6 (about 0.55 s a pass), peak memory
106.7 GiB, no step skipped. 31.8 million parameters are trained: 3.3 million in the adapters, 28.4 million in
the gates and readers. So one arm of 250 steps at 2,048 tokens with its evaluations is 35 to 50 minutes: $3 to
$4.50, where I had guessed $75 to $150.

*What the timing run showed besides.* After its 16 steps, on its 6 evaluation prompts, the loss with 4, 5 and 6
passes was already within 0.07 nats of the loss with 3 (before: 0.04 to 0.21 above), and the marker coordinate
after passes 4, 5 and 6 was +4.8, +9.1, +7.4 (before: +25.5, +25.3, -2.4). Six prompts and sixteen steps: not
a result. The predictions of D104 were committed before it (commit `87253b7`); the two tables below were
written after it, and I say so.

*Three arms* (`configs/phase5_inkling_ft16.yaml`, `_ft3.yaml`, `_ft112.yaml`), each one H200, 250 steps of
2,048 tokens, learning rate 1e-4, rank 16, seed 0, evaluated before and after with 1 to 24 passes on the 140
prompts of the sweep, and on 35 of them after 25, 50, 100 and 150 steps:

- `ft16`: the count drawn from 1 to 6. The main arm; predictions F1 to F6 of D104.
- `ft3`: the control, at the shipped 3 passes only. Any fine-tuning on these prompts will lower the loss on
  prompts like them; this arm says how much of what `ft16` shows is that.
- `ft112`: the count drawn from 1 to 12. In the toy the horizon followed the range.

| | Prediction (written after the timing run) | My probability |
|---|---|---|
| C1 | the control keeps the round of three: its loss with 4 passes is at least 0.15 nats above its loss with 3 (shipped: 0.233 above) | 75% |
| C2 | the control's loss with 3 passes falls by more than 0.05 nats (below 2.842): fine-tuning on like prompts helps by itself | 65% |
| W1 | with the range 1 to 12 the loss is flat through 12: with 4 to 12 passes it is each time within 0.05 nats of the loss with 3 | 55% |
| W2 | and it is not flat to 24: over 13 to 24 passes the largest and smallest loss differ by more than 0.05 nats | 45% |
| W3 | the wider range costs something at the shipped count: `ft112`'s loss with 3 passes is above `ft16`'s | 60% |

About $11 for the three, of the $100.

**D107. The three fine-tuning arms on Inkling, scored: a randomised count removes the round of three; the
control keeps it (mine).** 2026-12-03, 22:50. INDUCED results: the fine-tuned models are not the shipped model.
Jobs `6b1257d4eac0109646ad602f` (`ft16`), `6b1257d5eac0109646ad6031` (`ft3`), `6b1257d79a452457e186d112`
(`ft112`), one H200 each, float32, 30, 30 and 39 minutes, about $2.49, $2.49 and $3.23. 250 steps each, no step
skipped for memory. Evaluation on the 140 prompts of the sweep (4,885 positions with the first two of every
prompt left out), none of them trained on. Outputs: `results/phase5/inkling_ft16_v1`, `_ft3_v1`, `_ft112_v1`
(`summary.json`, `eval_curve.json`, `train_log.jsonl`; the adapters are in the runs repository).

| Next-token loss with n passes | 1 | 2 | 3 | 4 | 5 | 6 | 9 | 12 | 18 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 3.459 | 3.259 | 2.892 | 3.125 | 3.081 | 2.944 | 2.970 | 2.980 | 2.999 | 2.999 |
| `ft3`: fine-tuned at 3 passes (control) | 3.255 | 2.896 | 2.393 | 2.778 | 2.682 | 2.441 | 2.505 | 2.546 | 2.577 | 2.580 |
| `ft16`: fine-tuned with 1 to 6 | 2.592 | 2.496 | 2.485 | 2.497 | 2.506 | 2.521 | 2.548 | 2.562 | 2.588 | 2.592 |
| `ft112`: fine-tuned with 1 to 12 | 2.654 | 2.489 | 2.468 | 2.471 | 2.476 | 2.483 | 2.496 | 2.505 | 2.515 | 2.529 |

| Marker coordinate after pass | 1 | 2 | 3 | 4 | 5 | 6 | 9 | 12 |
|---|---|---|---|---|---|---|---|---|
| shipped | +33.2 | +30.3 | -4.2 | +26.0 | +26.5 | -1.2 | -0.2 | +0.3 |
| `ft3` | +33.2 | +29.6 | -3.2 | +23.5 | +25.9 | +3.0 | +7.5 | +10.3 |
| `ft16` | +11.2 | +10.1 | +5.9 | +8.1 | +7.6 | +7.8 | +7.8 | +7.8 |
| `ft112` | +13.1 | +11.9 | +10.1 | +11.1 | +10.8 | +10.7 | +10.8 | +10.8 |

| | Predicted | Found | |
|---|---|---|---|
| F1 (60%) | `ft16`: loss with 4, 5 and 6 passes each within 0.05 of the loss with 3 | 0.012, 0.021 and 0.036 above | held |
| F2 (75%) | its loss with 3 passes at most 0.03 above the shipped 2.892 | 2.485 | held |
| F3 (70%) | the loss with 1 and with 2 passes each falls by more than 0.15 | by 0.87 and 0.76 | held |
| F4 (55%) | past the range the loss is not flat: more than 0.05 between its extremes over 7 to 12 passes | 0.028: it is flat | missed |
| F5 (45%) | the marker difference between passes 2 and 3 falls below half its shipped size (34.5) | 4.2 | held |
| F6 (55%) | mean loss over 3 to 6 passes below 2.942 | 2.502 | held |
| C1 (75%) | the control keeps the round: its loss with 4 passes at least 0.15 above its loss with 3 | 0.385 above | held |
| C2 (65%) | the control's loss with 3 passes falls below 2.842 | 2.393 | held |
| W1 (55%) | `ft112`: loss with 4 to 12 passes each within 0.05 of the loss with 3 | at most 0.037 above | held |
| W2 (45%) | and not flat to 24: more than 0.05 between its extremes over 13 to 24 passes | 0.023 | missed |
| W3 (60%) | `ft112`'s loss with 3 passes is above `ft16`'s | 2.468 against 2.485: below | missed |

- **The round of three is a product of the fixed count, shown on one checkpoint.** With the pass count drawn
  from 1 to 6, 250 steps on the loop block turn the sawtooth into a smooth curve: lowest at 3 passes, within
  0.04 nats of that from 2 to 6, and 0.11 above it at 24. The same fine-tuning at 3 passes only keeps the round:
  0.39 above its 3-pass loss at 4 passes, sharp again at 6, 9 and 12. Phase 4 could only compare two
  checkpoints that differ in more than this; here the data, the steps, the adapters and the seed are the same
  and only the pass counts differ.
- **Unlike the toy, the fine-tuned Inkling holds far past its range.** Trained with at most 6 passes it shows
  no round at 24. My F4 and W2 expected the toy's decay.
- **Any fine-tuning on these prompts lowers the loss a great deal,** which is what the control is for: 0.50
  nats at 3 passes with the count fixed. The levels in the table are therefore not comparable with the shipped
  model's; the shapes are. Against the control, the randomised count costs 0.09 nats at 3 passes (0.075 with
  the wider range), and gains 0.28 at 4 and 0.66 at 1.
- **The marker stops marking.** After `ft16` the coordinate sits near +8 after every pass from the fourth on,
  and after `ft112` near +11; in the control it still swings, less each round.
- **It happens fast.** After 25 steps `ft16`'s loss with 4 passes is 0.06 above its loss with 3 on the 35
  curve prompts (shipped: 0.24); the control's is still 0.28 above.
- One seed, 250 steps, and training prompts of the same kinds as the evaluation prompts. A second seed and the
  33-pass captures of the fine-tuned models (states, steps, classes) come next (D108).

*[Pointer added 2026-12-05: the time of day given in D107 is about ten minutes late (end of D109).]*

**D108. A second seed, and what the fine-tuned models' states do: predictions (mine, inside the budget).**
2026-12-03, 22:55. Four runs, about $7: the main arm again with seed 1
(`configs/phase5_inkling_ft16_seed1.yaml`), and the 33-pass capture of Phase 4 on each of the three fine-tuned
models (`configs/phase5_inkling_ft16_pass33.yaml`, `_ft3_pass33.yaml`, `_ft112_pass33.yaml`), which stores states
and gives the step sizes, the frozen classes and a probe for the pass index. D107 says the *output* of `ft16`
no longer goes round; it does not say what the state does. The research model's output plateaus while its state
keeps moving 5% a pass (D95). INDUCED results.

| | Prediction | My probability |
|---|---|---|
| S1 | the second seed repeats the main arm: loss with 4, 5 and 6 passes each within 0.05 of its loss with 3, and its loss with 3 within 0.03 of seed 0's 2.485 | 70% |
| S2 | `ft16`'s state does not go round: its median relative step into pass 33 is below 0.2 of the state (shipped: 0.70, and 0.50 to 0.75 through the round) | 65% |
| S3 | and it does not reach a fixed point by the frozen threshold: fewer than 10% of its stored trajectories are converged at 32 passes | 65% |
| S4 | a probe for the pass index fitted on `ft16`'s own first three passes puts its states of passes 4 to 33 at pass 3 for at least 90% of positions | 60% |
| S5 | the control's state still goes round at the end: its median step into pass 33 is above 0.3 | 70% |

*[Pointer added 2026-12-05: the time of day given in D108 is about ten minutes late (end of D109).]*

**D109. The second seed and the fine-tuned models' states, scored: the output plateaus and the state keeps
moving a little, as in the research model (mine).** 2026-12-03, 23:25. INDUCED results. Jobs
`6b1262189a452457e186e343` (`ft16`, seed 1; 31 minutes, about $2.59), `6b1262149a452457e186e338`,
`6b1262169a452457e186e33e`, `6b126217eac0109646ad73ad` (33-pass captures of `ft16`, `ft3`, `ft112`; 17, 18 and
18 minutes, about $1.38, $1.49 and $1.51). With each adapter the step-by-step driver gives the library's logits
exactly at 33 passes on all 140 prompts. Tables: `d108_scores.md`, `extra_pass.md`, `classes.md` in
`results/phase5/inkling_ft16_pass33_v1`, `_ft3_pass33_v1`, `_ft112_pass33_v1`. Four of the five predictions of
D108 held. (D107 and D108 give their own times of day as 22:50 and 22:55; they were written at about 22:40 and
22:47.)

| | Predicted | Found | |
|---|---|---|---|
| S1 (70%) | the second seed repeats the main arm: loss with 4, 5, 6 passes within 0.05 of its loss with 3, and that within 0.03 of seed 0's 2.485 | 0.015, 0.027, 0.036 above; 2.462 | held |
| S2 (65%) | `ft16`'s median step into pass 33 is below 0.2 of the state | 0.067 | held |
| S3 (65%) | fewer than 10% of its stored trajectories are converged at 32 passes | 1.3% (3.4% cyclic, 95.3% unclassified) | held |
| S4 (60%) | a probe fitted on `ft16`'s own passes 1 to 3 puts its states of passes 4 to 33 at pass 3 for 90% of positions or more | 79% to 84% | missed |
| S5 (70%) | the control's median step into pass 33 is above 0.3 | 0.45 | held |

| At 33 passes | shipped (D95) | `ft3`, the control | `ft16` | `ft112` | research model (D95) |
|---|---|---|---|---|---|
| median step into pass 33 | 0.70 (0.50 to 0.75 round the cycle) | 0.45 | 0.067 | 0.065 | 0.053 |
| experts shared with the pass before | 0.66 to 0.73 | 0.77 | 0.96 | 0.96 | 0.96 |
| converged / cyclic / unclassified at 32 passes, % (stored positions, no twin) | 0 / 3.6 / 96.4 | 0 / 0 / 100 | 1.3 / 3.4 / 95.3 | 0 / 4.9 / 95.1 | 4.3 / 11.8 / 83.9 |
| a probe on its own passes 1 to 3: accuracy there | 1.00 | 1.00 | 0.89 | 0.85 | 0.99 |
| loss with 3 / 33 passes | 2.892 / 3.004 | 2.393 / 2.592 | 2.485 / 2.593 | 2.468 / 2.530 | 2.855 / 2.876 |

- **Fine-tuned with a randomised count, Inkling 2 Mini becomes like the research model in every measure taken
  here:** its output plateaus, its state keeps moving by about 7% of its length a pass without reaching a fixed
  point (research model: 5%), consecutive passes use the same experts (0.96), and no trajectory class of the
  frozen classifier fits more than a few percent of positions.
- **The counter fades.** In the shipped model and in the control a linear probe tells the first three passes
  apart perfectly. After `ft16` it confuses passes 2 and 3 at 15% of positions, and it puts later states at
  pass 3 for only 79% to 84% (my S4 said 90%): the states of passes 2, 3 and all later ones have moved close
  together.
- **The control still goes round at 33 passes**, with a smaller swing than the shipped model: steps of 0.45,
  and a probe that puts pass 4 at pass 1 (65%), pass 5 at pass 2 (99%) and pass 6 at pass 3 (99%).
- **The second seed gives the same curve** within 0.03 nats at every count from 1 to 24.
- Spent of the $100: about $15.64.

**D110. Brian's go for the rest of Phase 5 on Inkling and for side quests; the plan for the night; and a check
that cost nothing (his decision; the plan is mine).** 2026-12-03, 23:35. Brian, to my offer of the register hook
and the explicit carry on Inkling at about $4 an arm: "Go ahead. I am going to bed. Continue as long as you
feel comfortable. Side quests approved. be sure to document everything." The budget stays the $100 of D105
(about $15.64 spent); I keep $10 of it unspent.

*Plan, in order.* Each run gets its predictions in this file before it starts.

1. The register hook (brief, Phase 5 item 4) and an explicit carry (item 3) on Inkling, with the randomised
   count. They need a training forward built on the step-by-step driver, because the register has to be
   emptied in what the core reads from the input layers and in what the output layers read, and the carry acts
   on the state between passes; the library's forward gives no access to either.
2. Side quests, cheapest and most telling first: (a) which part of the fine-tune does the work, the attention
   adapters or the message gates and readers; (b) twin runs on the fine-tuned model, for the class "chaotic" and
   to see whether nearby runs still jump apart; (c) what starts a twin's separation in the shipped model, by
   recording the experts in both runs.

*A check from data in hand.* The two control categories (shuffled tokens, one token repeated) were left out of
the fine-tuning data. On them the control arm changes nothing (shuffled tokens, loss with 3 passes: shipped
6.220, `ft3` 6.222), so there is no gain from having seen prompts of the kind. From the 33-pass captures, loss
with 1 to 6 passes on the 990 positions of the shuffled-token prompts:

| | 1 | 2 | 3 | 4 | 5 | 6 | 4 minus 3 | 6 minus 5 |
|---|---|---|---|---|---|---|---|---|
| shipped | 6.925 | 6.755 | 6.220 | 6.416 | 6.552 | 6.296 | +0.196 | -0.256 |
| `ft3`, the control | 6.908 | 6.775 | 6.222 | 6.478 | 6.421 | 6.233 | +0.256 | -0.189 |
| `ft16` | 6.328 | 6.266 | 6.297 | 6.324 | 6.355 | 6.390 | +0.027 | +0.035 |
| `ft112` | 6.317 | 6.263 | 6.284 | 6.323 | 6.351 | 6.362 | +0.039 | +0.012 |

So the round disappears on a kind of prompt the fine-tune never saw, and there its price shows without the
confound: 0.077 nats at 3 passes (0.064 for the wider range), for 0.60 at 1 pass and 0.49 at 2. This answers
the first limit I had listed for D107: the effect is not a matter of having learned the prompts.

**D111. Two side quests: which part of the fine-tune does the work, and twin runs on the fine-tuned model;
predictions (mine).** 2026-12-03, 23:50. About $6.50 together. INDUCED results.

(a) `ft16` trained two things at once: adapters on the core layers' attention (3.3 million parameters) and the
message readers and gates (28.4 million), which are the only path from one pass to the next. Two arms with the
same data, steps, seed and range of counts (1 to 6), each training one of them
(`configs/phase5_inkling_ft16_gates.yaml`, `configs/phase5_inkling_ft16_lora.yaml`). If the cross-pass path alone
is enough, the fix lives where the counter is read.

(b) The twin runner on the model fine-tuned with 1 to 6 passes (`configs/phase5_inkling_ft16_twin33.yaml`): the
140 prompts twice from states 1e-4 apart, the frozen classifier with the twin. On the shipped model 74 of 140
prompts kept their two runs together and 39.5% of positions were chaotic by the frozen rule (D98).

| | Prediction | My probability |
|---|---|---|
| G1 | the readers and gates alone remove the round: loss with 4, 5 and 6 passes each within 0.05 nats of the loss with 3 | 65% |
| G2 | the attention adapters alone do too | 50% |
| G3 | each alone ends with a higher loss with 3 passes than both together (`ft16`: 2.485) | 70% |
| B1 | more prompts keep their twin runs together than in the shipped model: more than 74 of 140 | 60% |
| B2 | fewer positions are chaotic at 32 passes than the shipped 39.5% | 65% |
| B3 | at the median position the two runs come together: the distance after pass 33 is below the starting 1e-4 | 85% |

*[Pointer added 2026-12-05: the time of day given in D111 is wrong by half an hour (D113).]*

**D112. The register hook and the explicit carry on Inkling: design and predictions (mine).** 2026-12-04,
00:20. Items 1, 3 and 4 of the brief's Phase 5, approved in D110. About $17 for five arms. INDUCED results.

*How.* Both are changes to how the loop is run, so they are made on the step-by-step driver
(`loopmem.hooks.inkling_induce`), in training and in evaluation; trained through the driver, the plain model
gets the library's gradients (checked on the small model). The register is the last r of the 2,304 hidden
coordinates: zeroed in what the core reads from the input layers (the embedding and the prelude's block sum)
and in what the output layers read of the last state. The carry is the toy's gate on the state `[b2; b3]`
(rank 64, starting at 0.12). Everything else as in `ft16`: the same adapters, gates, data, 250 steps, seed.

*Arms.* `ft16_reg16`, `ft16_reg32`, `ft16_reg64` (the brief's r = 16, 32, 64, with the count drawn from 1 to
6), `ft3_reg32` (at 3 passes only, the brief's "accuracy at fixed loop count"), `ft16_carry`. Each register
arm ends with the brief's three questions on 35 evaluation prompts at 3 passes: the register's share of the
state's variance, the effect of clearing it between passes next to 20 random subspaces matched in dimension and
in variance within the pass, and the leading eigenvalue of the pass map's Jacobian inside it. It also
evaluates the shipped weights with the register emptied and nothing trained.

*What the toys said* (D102): added to a trained toy by fine-tuning its loop, neither is taken up.

| | Prediction | My probability |
|---|---|---|
| I1 | the register is not taken up: in each of the three randomised-count arms, clearing it in the state the last pass reads changes the output no more than the worst of its 20 controls | 65% |
| I2 | emptying it costs something that training does not win back: each of those arms has a higher loss with 3 passes than `ft16` (2.485) | 75% |
| I3 | and more with a larger register: the loss with 3 passes rises from r = 16 to r = 64 | 60% |
| I4 | the round stays away: in all three, loss with 4, 5 and 6 passes within 0.05 of the loss with 3 | 80% |
| I5 | no eigenvalue near 1 inside it: for r = 32 the leading modulus of the register's block is not within 0.2 of 1 at either point | 75% |
| I6 | at the fixed count the register changes nothing about the round: `ft3_reg32`'s loss with 4 passes is at least 0.15 above its loss with 3 | 85% |
| K1 | the carry is not taken up: the gate's mean stays below 0.3 at every pass | 60% |
| K2 | and the curve is `ft16`'s: within 0.03 nats at every count from 1 to 24 | 55% |

*[Pointer added 2026-12-05: the time of day given in D112 is wrong by half an hour (D113).]*

**D113. A side quest: do flipped expert choices make nearby runs jump apart? Design and predictions (mine).**
2026-12-04, 00:15. About $1.20, on the shipped model (`configs/phase4_inkling_twin_routing.yaml`,
`loopmem.runs.inkling_twin_routing`, tested on the small model). EXTRAPOLATION past 3 passes. D98 left this as a
guess marked `[inferred]`. The run looks (are there different expert choices where and when a position
separates?) and it intervenes (a twin forced to use the unperturbed run's experts in every core layer of every
pass: does it stay with the unperturbed run?). 12 passes, the 140 prompts and the perturbations of D96.
(Times of day in D111 and D112 are wrong by half an hour: they were written at about 23:42 and 23:48 on
2026-12-03.)

| | Prediction | My probability |
|---|---|---|
| X1 | with the unperturbed run's experts forced, fewer than 1% of positions are more than 1% of the state apart after pass 12 (the free twin: about 35%) | 70% |
| X2 | in the free twin, at least 90% of the positions that separate do so in a pass in which a core layer chose different experts at that position or an earlier one of the prompt | 80% |
| X3 | at positions that stay together, fewer than 1% of (pass, position) cells have a different expert choice | 55% |

**D114. The three side quests, scored (mine).** 2026-12-04, 00:20. Eight of the nine predictions of D111 and
D113 held.

*(c) What makes two nearby runs jump apart: the experts they choose. Shown, not guessed.* Shipped model,
EXTRAPOLATION past 3 passes. Job `6b1274499a452457e18715f0`, 10 minutes, about $0.81;
`results/phase4/inkling_twin_routing_v1/tables.md`. 140 prompts, 5,025 positions, 12 passes.

| | free twin | twin made to use the unperturbed run's experts |
|---|---|---|
| positions more than 1% of the state apart after pass 12 | 35.6% | 0.00% |
| prompts with a position apart | 64 of 140 | 0 |
| largest distance from the unperturbed run after pass 12 | | 0.001 of the state |
| median distance after pass 12 | 9.6e-6 | 4.7e-6 |

Of the 1,812 positions of the free twin that separate, 73.6% do so in a pass in which a core layer chose
different experts at that very position, 99.9% in a pass with such a difference at that position or an earlier
one of the prompt, and all of them counting earlier passes. At positions that stay together 0.009% of
(pass, position) cells have a different choice. X1 (70%), X2 (80%) and X3 (55%) held.

- With the experts held, a pass of Inkling 2 Mini brings two nearby runs together at every position of every
  prompt. Every separation of D98 is a flipped expert choice and what follows from it down the sequence. The
  class "chaotic" of the frozen classifier, on this model, is the hard top-k of the routers and nothing else.
  This replaces the `[inferred]` of D98 and of the Phase 4 note with `[measured]`.

*(b) Twin runs on the fine-tuned model* (INDUCED). Job `6b126f389a452457e1870817`, 13 minutes, about $1.09;
`results/phase5/inkling_ft16_twin33_v1/tables.md`.

| At 32 passes, with a twin | converged | cyclic | chaotic | unclassified | prompts whose two runs stay together |
|---|---|---|---|---|---|
| shipped (D98) | 0.0% | 3.5% | 39.5% | 57.0% | 74 of 140 |
| `ft16` | 1.2% | 3.5% | 20.7% | 74.6% | 92 of 140 |
| research model (D98) | 4.3% | 12.6% | 15.5% | 67.6% | 101 of 140 |

B1 (60%), B2 (65%) and B3 (85%) held: the fine-tuned model's nearby runs stay together more often than the
shipped model's, and its classes lie between the shipped model's and the research model's. Its two outputs at
33 passes differ by 0.002 nats (shipped 0.007, research model 0.0003).

*(a) Which part of the fine-tune does the work* (INDUCED). Jobs `6b126f36eac0109646ad9993` (readers and gates
only) and `6b126f37eac0109646ad9998` (adapters only), 32 minutes each, about $2.63 and $2.64.

| Loss with n passes | 1 | 2 | 3 | 4 | 5 | 6 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| both (`ft16`) | 2.592 | 2.496 | 2.485 | 2.497 | 2.506 | 2.521 | 2.562 | 2.592 |
| readers and gates only (28.4 million) | 3.459 | 2.659 | 2.573 | 2.572 | 2.593 | 2.603 | 2.654 | 2.686 |
| attention adapters only (3.3 million) | 2.617 | 2.515 | 2.495 | 2.529 | 2.537 | 2.555 | 2.605 | 2.631 |

G1 (65%) held: the readers and gates alone remove the round (4 passes 0.001 below 3; 6 passes 0.031 above).
G2 (50%) missed by a hair: with the adapters alone the loss with 6 passes is 0.060 above the loss with 3,
where I had set 0.05; the sawtooth is gone there too. G3 (70%) held: each alone ends higher at 3 passes.

- **Either part is enough to remove the round.** The cross-pass path alone does it most cleanly (no step at
  all from 3 to 4 passes) and cannot touch the first pass, which reads no message: its loss with 1 pass is the
  shipped 3.459 to the last digit. The adapters alone do most of the adapting to the prompts and most of what
  one pass gains.

Spent of the $100: about $22.81, with five arms running.

**D115. The routing test on the research model: predictions (mine).** 2026-12-04, 00:30. About $0.80
(`configs/phase4_research_twin_routing.yaml`; the runner of D113). The research model's nearby runs separate on
39 of 140 prompts (D98). If its separations are flipped expert choices too, the finding of D114 is about the
architecture's routers and not about one checkpoint. (The run id of the Inkling routing run says `phase5`
while its folder is under `results/phase4`: my slip when I wrote the config; left as it is so that the stored
outputs match their manifest.)

| | Prediction | My probability |
|---|---|---|
| R1 | with the unperturbed run's experts forced, no position of the research model is more than 1% of the state apart after pass 12 | 80% |
| R2 | at least 95% of the positions that separate in the free twin do so in a pass with a different expert choice at that position or an earlier one | 80% |

**D116. A side quest: is the round of three exact once the expert choices repeat? Predictions (mine).**
2026-12-04, 00:22. About $1.50, shipped model (`configs/phase4_inkling_periodic_routing.yaml`,
`loopmem.runs.inkling_periodic_routing`, tested on the small model). EXTRAPOLATION. The brief's Phase 4
question was answered "one phase of a cycle of period 3", with the reservation that the frozen classifier calls
only 3.5% of positions cyclic, because the state does not return exactly. If the inexact part is the routers
choosing other experts from round to round, then with the choices made periodic the state should close its
round and the classifier should say "cyclic".

| | Prediction | My probability |
|---|---|---|
| Y1 | with periodic routing more than half of the positions are cyclic at 33 passes by the frozen thresholds (free run: 3.5%) | 50% |
| Y2 | the median distance to the state three passes earlier at pass 33 is below 0.02 (free run: 0.12) | 55% |
| Y3 | the output is not hurt by it: the loss with 33 passes is within 0.03 nats of the free run's | 65% |
| Y4 | in the free run, at pass 33, more than half of the positions have at least one core layer whose experts differ from three passes before | 70% |

**D117. Two more side quests and the carry arm, scored: the round is an exact cycle once the routing repeats;
the research model's separations are flips too; a carry added by fine-tuning is not taken up (mine).**
2026-12-04, 00:42. All eight predictions (K1, K2 of D112; R1, R2 of D115; Y1 to Y4 of D116) held.

*Periodic routing* (shipped model, EXTRAPOLATION). Job `6b127824eac0109646adb174`, 16 minutes, about $1.35;
`results/phase4/inkling_periodic_routing_v1/tables.md`. 140 prompts, 5,025 positions, 33 passes; from pass 7
on every core layer uses the experts of the pass three before it.

| At pass 33 | free run | periodic routing |
|---|---|---|
| median distance to the state three passes before | 0.124 of the state | 0.0003 |
| positions that return within 1% | 2.4% | 85.3% |
| cyclic by the frozen thresholds | 3.6% | 86.0% |
| unclassified | 96.4% | 14.0% |
| steps into passes 31, 32, 33 | 0.75, 0.50, 0.70 | 0.76, 0.51, 0.72 |
| loss with 31, 32, 33 passes | 3.184, 3.104, 3.004 | 3.167, 3.095, 2.978 |

In the free run 95% of positions have, at pass 33, a core layer whose experts differ from those three passes
before. Y1 (50%), Y2 (55%), Y3 (65%) and Y4 (70%) held.

- **Inkling 2 Mini's round of three is a cycle in the classifier's sense as soon as the routers stop changing
  their minds.** The steps stay as large as before and the state then returns to within 0.03% every three
  passes. The 12% by which the free run misses its return is the hard top-k choosing other experts from one
  round to the next. This lifts the reservation on Phase 4's answer ("one phase of a cycle of period 3, though
  the classifier calls 3.5% cyclic"): with the routing periodic it calls 86% cyclic.
- The output is slightly better for it (0.026 nats at 33 passes).

*The routing test on the research model.* Job `6b1277949a452457e1871d63`, 9 minutes, about $0.79;
`results/phase4/research_twin_routing_v1/tables.md`. Free twin: 19.2% of positions more than 1% apart after
pass 12, on 38 prompts. Twin with the unperturbed run's experts: none, largest distance 0.0004 of the state.
All 1,042 separations happen in a pass with a different expert choice at that position or an earlier one
(80.9% at that very position). R1 (80%) and R2 (80%) held: the finding of D114 is about the architecture's
routers, not about one checkpoint.

*The carry on Inkling* (INDUCED). Job `6b1270699a452457e1870ae1`, 32 minutes, about $2.64;
`results/phase5/inkling_ft16_carry_v1`. The gate (0.9 million parameters) keeps 0.137 to 0.140 of the previous
state at every pass (it starts at 0.119) and holds no coordinate above 0.9. The loss with 1 to 24 passes is
within 0.025 nats of `ft16`'s everywhere (2.476 with 3 passes, 2.610 with 24, against 2.485 and 2.592). K1
(60%) and K2 (55%) held: added to a trained model by fine-tuning its loop, the carry is not taken up, as in the
toy.

Spent of the $100: about $27.59, with four register arms running.

**D118. A side quest: the untested prediction of 2026-11-25 about the marker and the output layers; my
probabilities (mine).** 2026-12-04, 00:50. About $1 (`configs/phase4_inkling_coda_marker.yaml`,
`loopmem.runs.inkling_coda_marker`, tested on the small model). Shipped model; one and two passes are
EXTRAPOLATION. The prediction (plan revision, 4a.2) had no probability when it was written. Since then the hold
test found the marker coordinate to be a small part of what tells a pass which pass it is (D94). Two kinds of
control, 20 random coordinates each: the same edit elsewhere (a coordinate given its own pass-3 value), and an
edit of the marker's size elsewhere.

| | Prediction | My probability |
|---|---|---|
| Z1 | at 2 passes, giving the marker its pass-3 value moves the output towards the three-pass output by more than every random coordinate given its own pass-3 value (the prediction as written) | 60% |
| Z2 | and by more than every random coordinate moved as far as the marker | 40% |
| Z3 | it removes less than a fifth of the KL between the two-pass and the three-pass output: the marker is a small part of what the output layers read | 75% |

**D119. The register arms on Inkling and the marker side quest, scored: a register added by fine-tuning is
not taken up; the output layers read the marker, a little (mine).** 2026-12-04, 01:05. All six register
predictions of D112 and all three of D118 held.

*The register hook* (INDUCED). Jobs `6b127375eac0109646ada5c9` (r = 16), `6b1270689a452457e1870add` (r = 32),
`6b127377eac0109646ada5cb` (r = 64), `6b127378eac0109646ada5cd` (r = 32 at 3 passes only); 44, 46, 56 and 47
minutes, about $3.64, $3.86, $4.69 and $3.93. `results/phase5/inkling_ft16_reg16_v1`, `_reg32_v1`, `_reg64_v1`,
`inkling_ft3_reg32_v1` (`summary.json`, `register.json`). The brief's three questions, on 35 evaluation
prompts (1,180 positions) at 3 passes, 20 controls matched in dimension and in variance within the pass:

| | r = 16 | r = 32 | r = 64 | r = 32, fixed count |
|---|---|---|---|---|
| loss with 3 passes: shipped weights, register only emptied | 2.890 | 2.895 | 2.900 | 2.895 |
| loss with 3 passes after fine-tuning (no register: 2.485; fixed count: 2.393) | 2.489 | 2.489 | 2.507 | 2.393 |
| loss with 4 passes minus loss with 3 | 0.015 | 0.013 | 0.015 | 0.391 |
| register's share of the state's variance (an equal share) | 0.0071 (0.0069) | 0.0137 (0.0139) | 0.026 (0.028) | 0.014 (0.014) |
| clearing it in the state the last pass reads: KL, register against its controls | 0.0017; 0.0014 to 0.0018 | 0.0025; 0.0021 to 0.0029 | 0.0037; 0.0032 to 0.0039 | 0.0033; 0.0036 to 0.0044 |
| clearing it after the last pass | 0 | 0 | 0 | 0 |
| leading eigenvalue of the Jacobian inside it, two points (controls) | 0.04, 0.07 (0.04 to 0.05) | 0.07, 0.08 (0.05 to 0.07) | 0.08, 0.10 (0.06 to 0.09) | 0.08, 0.11 (0.07 to 0.11) |

| | Predicted | Found | |
|---|---|---|---|
| I1 (65%) | in each randomised-count arm, clearing the register in the state the last pass reads changes the output no more than its worst control | 0.0017, 0.0025, 0.0037 against 0.0018, 0.0029, 0.0039 | held |
| I2 (75%) | each has a higher loss with 3 passes than `ft16` | by 0.004, 0.004, 0.022 | held |
| I3 (60%) | and more with a larger register | 2.4891, 2.4888, 2.5075: higher at 64 than at 16; 16 and 32 are the same to three decimals | held as worded (16 against 64), not as a steady rise |
| I4 (80%) | the round stays away in all three | 4, 5, 6 passes at most 0.041 above 3 | held |
| I5 (75%) | no eigenvalue near 1 inside it, r = 32 | 0.07, 0.08 | held |
| I6 (85%) | at the fixed count the register changes nothing about the round | 0.391 above at 4 passes | held |

- **The loop writes the register as it writes any other coordinates and depends on it no more.** Its share of
  the state's variance is the equal share to the second digit in every arm, and clearing it between passes
  moves the output by as much as clearing a matched random subspace. With r = 64 it is above its 20 controls
  in one of the two states (0.0040 against at most 0.0040 in the state pass 2 reads) and inside them in the
  other. Nothing here is a register in the brief's sense.
- **Emptying it is nearly free and training does not turn it into anything:** the shipped model loses 0.003
  to 0.008 nats at 3 passes when 16 to 64 of its 2,304 coordinates are closed to the input and the output, and
  the fine-tuned arms end 0.004 to 0.022 above the arm without a register.
- **Accuracy at the fixed count does not improve** (2.393 with and without), and the eigenvalues inside the
  register are small (0.04 to 0.11), as inside its controls.
- This is what the toys said (D102): a register is taken up when it is there from the start of training with a
  randomised count, and not when it is added to a trained model. For Inkling, 250 steps of loop-only
  fine-tuning is the case tested; training from scratch is out of reach here.

*The marker and the output layers* (shipped model; one and two passes are EXTRAPOLATION). Job
`6b127cffeac0109646adbecc`, 8 minutes, about $0.66; `results/phase4/inkling_coda_marker_v1/tables.md`. In the
raw state the marker coordinate of block 3 is +145 after pass 1, +132 after pass 2 and -15 after pass 3.

| Passes | KL from the three-pass output | share of it removed by giving the marker its pass-3 value | 20 other coordinates given their own pass-3 value | 20 other coordinates moved as far as the marker |
|---|---|---|---|---|
| 1 | 0.678 nats | 4.2% | -2.3% to +0.5% | -178% to -38% |
| 2 | 0.437 nats | 1.5% | -2.1% to +0.6% | -263% to -56% |

Z1 (60%), Z2 (40%) and Z3 (75%) held. The prediction of 2026-11-25 holds as written: the edit moves the output
towards the three-pass output by more than the same edit on any other coordinate, and an edit of that size on
another coordinate wrecks the output. But it closes 1.5% of the gap at two passes. The output layers do read
the marker; it is not what makes a two-pass output a two-pass output.

Spent of the $100: about $44.37. Nothing is running.

**D120. Where the night's work is written up (mine).** 2026-12-04, 01:20. `results/phase5/SUMMARY.md` has
the register, the carry, the ablation and the twins on the fine-tuned model; `results/phase4/SUMMARY.md` has
the forced and the periodic routing; the README has both. The draft note `report/note.md` got two sentences on
the routing and two on the rest, and is now about 1,700 words with its tables: well over the two pages the
brief asks for, and what to cut is Brian's choice. The phone pages are republished. Nothing is running. Spent
of the $100 of D105: about $44.37 (`NOTES/compute.md`). Not done and not started: prediction 3 (a repaired
answer measure and the transplant at scale); a longer or differently fed fine-tune; anything on Huginn in
Phase 5.

Predictions written before the runs of 2026-12-03 and 04, by where they were run: Phase 4 on the shipped
models 52 (42 held); the toys of Phase 5, 12 (9 held); the fine-tunes of Inkling 30 (25 held); the side quests
on the shipped models 12 (12 held). 106 in all, 88 held.

**D121. Three checks from data in hand, before drafting questions for the lab (mine).** 2026-12-04. Brian
asked what could be answered cheaply or for nothing before a note with findings and questions is drafted. No
model was run.

1. *How easily a specialist choice flips inside the trained passes* (`inkling_twin_routing_v1`,
   `research_twin_routing_v1`; a difference of 1e-4 of the state after pass 1). Inkling 2 Mini: a core layer
   chooses differently at 1.4% of positions in pass 2 and at 5.8% in pass 3; 6.8% of positions are more than 1%
   of the state apart after pass 3. Research model: 1.1%, 4.3%, 5.1%. So a numeric difference of that size
   between two runtimes would change specialist choices at about one position in twenty within the shipped
   three passes. The output barely moves (D98: the same top token at 99.9% of positions).
2. *Shipped against the lab's flexible model at 3 passes, by category* (the 220-prompt captures of D91, D92).
   Shipped minus research, in nats: arithmetic +0.131, pointer +0.083, shuffled tokens +0.079, prose +0.042,
   repeated token (long) +0.028, shuffled (long) +0.017; code (long) -0.015, prose (long) -0.016, code -0.035,
   two-hop -0.046, repeated token -0.071. No kind of prompt on which the specialised model is clearly ahead at
   its own count; the lab's caution about comparing the two stands.
3. *The price of flexibility by category* (`ft16` minus the control `ft3` at 3 passes, 33-pass captures):
   pointer +0.039, prose +0.041, repeated token +0.046, code +0.051, shuffled tokens +0.075, arithmetic +0.160
   (100 positions), two-hop +0.958 (203 positions). On six of seven kinds it is 0.04 to 0.16; the two-hop
   prompts are apart, and they are where the control learned the most from fine-tuning (2.514 shipped, 0.901
   control, 1.858 `ft16`). The control spent all 250 steps at 3 passes and `ft16` a sixth of them, so on
   content that can be learned from the training prompts the comparison also measures that. This is why the
   figure from the prompts never trained on (0.077, D110) is the cleaner one, and the 0.09 of D107 is partly
   the two-hop prompts (they add about 0.04 to the average).
   On the two-hop prompts `ft16` is also better with 1 pass (1.529) than with 3 (1.858): not understood, 20
   prompts, noted.

The lab's own text gives no stated reason for three (`NOTES/research_notes/inkling_post_release_survey.md`:
"no standalone rationale"; the evidence it shows is that gains without chain-of-thought flatten beyond three
passes). A web search on 2026-12-04 found no public copy of the lab's N-Hop Lookup test and nothing published
on cycles or fixed points of the state; I did not reopen the model card.

**D122. Three things before a note with findings and questions for the lab: Brian's go, what the lab's page
says, and predictions for two runs (his decision; the designs are mine).** 2026-12-04. Brian: "Yes. Lets go
ahead with 1, 2, and 4. I do want to do the retraining at three times as many steps eventually though". So: a
bfloat16 against float32 comparison (about $1), answers scored at 1 to 12 passes on five models (about $2.50),
and the free rereading of the lab's page. The retraining for three times as many steps (about $7) is wanted
later and is not started. Out of the $100 of D105; about $44.37 was spent before this.

*The lab's announcement, reread* (thinkingmachines.ai/news/inkling-2-mini, read by a subagent on 2026-12-04;
its quotes are short and I have not reopened the page myself):

- No reason is given for three passes, and no comparison of models trained at other fixed counts. The only
  sentence on the point: Inkling 2 Mini "only supports a fixed number of looping passes".
- The research model "was primarily trained for 3 passes of looping, with lower exposure to 1, 2, 4, and 5
  passes", its RL "was done with 3 passes", and "A cleaner comparison would include every pass count in RL,
  which we leave to future work."
- N-Hop Lookup has no source, link or citation: lookup tables with fictional entries, a chain of lookups
  without writing anything down, five answer options. The time-horizon test is Think Fast, arXiv 2606.07157,
  which is public.
- One figure shows no-CoT time horizons "for Inkling 2 Mini and TML-d24-varloop-research at 1, 2, 3, 5, and 10
  passes". Its text labels are "(3 passes)" twice and the values 41 s, 16 s, 26 s, 37 s, 42 s, 40 s. Six values
  for one point and five: I read it as Inkling 2 Mini at 3 passes 41 s, and the research model 16, 26, 37, 42,
  40 s at 1, 2, 3, 5, 10 passes (the prose gives 16 s and 37 s for the research model). `[inferred]` from the
  order of the labels. If so, on the lab's own test the specialised model is ahead at three passes by 41 s to
  37 s, and nothing is published for it at any other count.
- Nothing on what the state does across passes, and nothing on Inkling 2 Mini past three passes.

*Run 1: precision* (`configs/phase4_inkling_precision.yaml`, `loopmem.runs.inkling_precision`). The shipped
checkpoint loaded by the library in bfloat16 and in float32, the 140 prompts of the sweep, 6 passes. The one
run of this project in bfloat16: it is the thing compared. It says how sensitive the choices are to arithmetic,
not how the lab's own runtime behaves.

*Run 2: answers* (`configs/phase5_answers_*.yaml`, `loopmem.runs.inkling_answers`). 158 prompts with a known
answer that no fine-tune saw (52 sums, 58 two-hop, 48 pointer). The model writes 8 tokens after the prompt and
the text is checked against the answer; also the log-probability of the whole answer. This replaces the answer
measure of Phase 3, which scored a first token that is often a space. Five models: shipped, the control `ft3`,
`ft16`, `ft112`, and the lab's research model.

| | Prediction | My probability |
|---|---|---|
| P1 | between bfloat16 and float32, more than 10% of positions have a different expert choice somewhere within the shipped three passes | 75% |
| P2 | the two outputs have the same top token at 97% of positions or more | 65% |
| P3 | their next-token losses with three passes differ by less than 0.01 nats | 80% |
| A1 | shipped model: answers are right more often with 3 passes than with 4 and than with 5 (all 158 prompts) | 85% |
| A2 | `ft16`: the share right with 4, 5 and 6 passes is each within 5 points of the share with 3 | 70% |
| A3 | flexibility costs answers at the shipped count: `ft16` with 3 passes is more than 5 points below the control with 3 | 55% |
| A4 | several steps need passes even in a flexible model: on the pointer prompts `ft16` with 1 pass is more than 10 points below `ft16` with 3 | 65% |
| A5 | the research model: the share right with 4, 5 and 6 passes is each within 5 points of the share with 3 | 80% |

**D123. The precision and answer runs scored; a correction about the counter and the scratch test; two more
checks, their designs and predictions (Brian's decision to run them; the designs are mine).** 2026-12-04, 21:45.

*Scores for D122.* 3 of 8 predictions held.

Precision (`results/phase4/inkling_precision_v1`; the shipped checkpoint as the library loads it in bfloat16 and
in float32, 140 prompts, 5,025 positions; passes 4 to 6 are EXTRAPOLATION):

| Pass | Positions where some core layer chose other experts, % | In this pass or an earlier one, % | Positions more than 1% apart after it, % | Median distance between the two states |
|---|---|---|---|---|
| 1 | 65.0 | 65.0 | 90.4 | 0.029 |
| 2 | 85.9 | 91.2 | 96.9 | 0.052 |
| 3 | 91.0 | 97.0 | 97.3 | 0.066 |
| 6 | 96.1 | 99.5 | 98.9 | 0.10 |

With three passes the two outputs have the same top token at 96.54% of positions, KL 0.0031 nats, next-token
loss 2.8925 (float32) and 2.8918 (bfloat16). All 140 prompts have a different expert choice somewhere within
the three passes. `[measured]` The driver reproduces the library's forward exactly at both precisions.

| | Prediction | Result | |
|---|---|---|---|
| P1 | more than 10% of positions with a different expert choice within three passes | 97.0% | held |
| P2 | same top token at 97% of positions or more | 96.54% | **failed**, narrowly |
| P3 | next-token losses within 0.01 nats | 0.0007 apart | held |

What is compared, exactly: in bfloat16 the library also rounds the de-quantised expert weights to bfloat16,
which does not hold them exactly (`NOTES/architecture_inkling.md`), and keeps routers, normalisations and
readers in float32. So the two runs differ in weights by rounding and in the arithmetic of the activations. It
says nothing about the lab's own kernels. What it does say: **every result of this project on which experts a
position uses is a result about the float32 run.** In bfloat16, the precision such a model is normally served
in, the same weights choose other experts in some core layer at nearly every position, and the output is
almost the same. `[measured]` The rate per layer was not stored; 65% of positions with a difference in some one
of 12 layers would be about 8% per layer if layers were independent. `[inferred]`

Answers (`results/phase5/answers_*_v1`; 158 prompts with a known answer that no fine-tune saw; the model writes
8 tokens after the prompt; right by the registered rule: the text starts with the answer). Share right, %, all
158 prompts; every count the model was not trained with is EXTRAPOLATION, and the three fine-tuned models are
INDUCED, not the shipped model:

| Passes | 1 | 2 | 3 | 4 | 5 | 6 | 9 | 12 |
|---|---|---|---|---|---|---|---|---|
| shipped | 14.6 | 24.1 | 17.1 | 13.3 | 17.7 | 8.9 | 12.7 | 12.0 |
| fine-tuned at 3 only (control) | 18.4 | 29.1 | 29.7 | 12.7 | 26.6 | 32.9 | 29.1 | 30.4 |
| fine-tuned with 1 to 6 | 20.9 | 19.6 | 28.5 | 34.8 | 32.9 | 28.5 | 33.5 | 31.0 |
| fine-tuned with 1 to 12 | 19.6 | 32.3 | 28.5 | 26.6 | 24.7 | 24.7 | 24.7 | 22.8 |
| research model | 17.7 | 18.4 | 22.2 | 23.4 | 25.9 | 23.4 | 23.4 | 24.7 |

| | Prediction | Result | |
|---|---|---|---|
| A1 | shipped: more right with 3 than with 4 and than with 5 | 17.1 against 13.3 and 17.7 | **failed** |
| A2 | `ft16`: 4, 5 and 6 each within 5 points of 3 | 28.5; then 34.8, 32.9, 28.5 | **failed** (4 passes is 6.3 points higher) |
| A3 | `ft16` with 3 more than 5 points below the control with 3 | 28.5 against 29.7 | **failed** |
| A4 | pointer prompts: `ft16` with 1 more than 10 points below `ft16` with 3 | 0.0 and 0.0 | **failed** |
| A5 | research model: 4, 5 and 6 each within 5 points of 3 | 22.2; then 23.4, 25.9, 23.4 | held |

What the answers say, with the limits first. The test is rough: text continued after a bare prompt, no chat
format, so the models often write a quiz layout or a colon before the answer; 158 prompts, so a cell is good
to about 3.5 points; and the pointer task is at chance for every model (8 nodes, 12.5%), which leaves 110
prompts that say something. `[measured]`

- **At three passes the flexible fine-tunes are right as often as the control**: 28.5% and 28.5% against 29.7%.
  Prompt by prompt, 15 are right in the control only and 13 in `ft16` only. The 0.08 nats of next-token loss
  does not show as fewer right answers at this size. `[measured]`
- **Past three, the round of three shows in the control's answers and not in the flexible models'**: the
  control falls from 29.7% to 12.7% at 4 passes (36 prompts lost, 9 gained) and is back at 32.9% at 6; `ft16`
  stays between 28.5% and 34.8% from 3 to 12 passes. `[measured]`
- **One pass gives fewer right answers than three in all three flexible models**: 20.9 against 28.5 (`ft16`; 20
  prompts right at 3 only, 8 at 1 only), 19.6 against 28.5 (`ft112`; 22 and 8), 17.7 against 22.2 (research
  model; 13 and 6). Two passes: lower in `ft16` (19.6) and the research model (18.4), higher in `ft112` (32.3).
  `[measured]`
- **The shipped model is not more often right with three passes than with two** on these prompts (17.1 against
  24.1). Part of that is the rule: with three passes it tends to write a colon first. With leading punctuation
  skipped (a second rule, written after seeing the outputs, so not a registered measure) it is 24.1 against
  25.9; the other models change by 3 points at most under that rule. `[measured]`

Cost of the six jobs: about $3.61. Spent of the $100: about $47.98.

*A correction.* On 2026-12-04 I told Brian that the four-condition test had never been run on the pass
counter. That was wrong as stated. The CPU pilot of Phase 3 ran it on the counter's subspaces: three held-out
prompts, controls matched in variance only, and the replacement the test prescribes (the mean of the same
pass), which leaves a pass count where it was; `results/phase3/SUMMARY.md` says so. What is true: the GPU run
left the counter out, and no version of the test has used a replacement that changes the count. The hold test
(D94) measured one half already: pass 3 reading the state of pass 2 with the counter content of the state of
pass 1 moves the output by 0.124 nats, against 0.0002 to 0.0003 for 20 controls of matched variance (35
held-out prompts, in distribution).

*Brian, 2026-12-04:* "Yes lets add those to the checks and run it but... tell me more about training the models
with variable repetition counts?" The two checks I had priced at about $3 together:

1. **The counter against the four conditions** (`loopmem.runs.inkling_counter_readout`,
   `configs/phase3_inkling_counter_readout.yaml`). The candidates and controls of the hold test, its 35 held-out
   prompts, at the shipped three passes. Two replacements side by side: a swap (the content of another pass's
   state of the same prompt, which changes the count) and the mean of the same pass (the frozen test). Controls
   as they are and with their edit rescaled to the candidate's size. New measurement: what the output layers do
   when they read the last state with the counter content of an earlier state. The verdict is the frozen rule
   (`scratch_verdict`, ratio 0.05) for each replacement and each kind of control: both versions are reported.
2. **The bridge transplant, repaired** (`loopmem.runs.inkling_bridge`, `configs/phase3_inkling_bridge.yaml`).
   Prediction 3 of the brief. Receiver and donor two-hop prompts on held-out cities, same relation, different
   country and answer, same number of tokens. A pass of the receiver is handed the donor's state at: everything
   from the city on; the city's tokens; the positions between; the last position; and at the last position the
   bridge-country subspace next to 20 matched controls. One reference of the other kind: the pass keeps its
   message and starts from the donor's prelude output. Measure: log-probability of the donor's whole answer
   minus that of the receiver's own, teacher forced, so that a leading space or colon cancels.

Both are in distribution. Predictions, written before the fits and the runs:

| | Prediction | My probability |
|---|---|---|
| C1 | class-mean directions, swap from the pass before: the effect on the output layers is below 0.05 of the effect on the next pass | 45% |
| C2 | that effect is below the median of its 20 controls of matched size | 50% |
| C3 | the class-mean directions meet all four conditions with the swap from the pass before and controls of matched size | 20% |
| C4 | condition 1 holds for them: the prelude output varies less inside them than inside every control | 50% |
| C5 | with the frozen mean replacement they do not qualify, with either kind of control | 85% |
| B1 | pass 3 handed the donor's whole message from the city on: the preference moves more than half of the way to the donor's | 55% |
| B2 | the last position alone (whole view, pass 3) moves it less than a quarter of the way | 75% |
| B3 | the bridge subspace at the last position (pass 3) moves it further than every one of its 20 controls | 65% |
| B4 | and by less than a tenth of the way | 80% |
| B5 | the city's tokens alone (pass 3) move it further than the last position alone | 60% |
| B6 | the donor's prelude output for pass 3 (own message) moves it less than the donor's whole message does | 50% |

*[Pointer added 2026-12-05: D124 corrects one sentence of D123: under the second answer rule the largest change of another cell is 5.7 points, not 3.]*

**D124. The counter and the bridge runs scored: the counter is not a scratch register, and what pass 2 hands
pass 3 decides a good part of a two-hop answer (the readings are mine).** 2026-12-04, 22:05. 7 of 11 predictions
held. Both runs are in distribution (the shipped three passes).

*The counter against the four conditions* (`results/phase3/counter_readout_v1`; 35 held-out prompts, 1,293
positions; effects are KL from the unedited output, nats):

| | Counter directions (2) | 20 controls, matched variance | 20 controls, edit of the same size |
|---|---|---|---|
| Swap: pass 3 reads the state of pass 2 with the content of pass 1's | 0.111 | 0.0002 to 0.0003 | 0.008 to 0.011 |
| Swap: the output layers read the state of pass 3 with the content of pass 2's | 0.085 | 0.0007 to 0.0010 | 0.197 to 0.334 |
| Mean of the same pass, read by pass 3 | 0.0011 | 0.0005 to 0.0007 | 0.0006 to 0.0007 |
| Mean of the same pass, read by the output layers | 0.0013 | 0.0013 to 0.0018 | 0.0032 to 0.0045 |

Variance of the prelude output inside the counter's directions: 8.5, against 1.0 to 1.4 inside the controls;
of the state after passes 1, 2, 3: 2.9, 3.9, 28.7. Verdict of the frozen rule for every replacement and kind
of control: conditions 1, 2 and 4 fail, 3 holds.

| | Prediction | Result | |
|---|---|---|---|
| C1 | effect on the output layers below 0.05 of the effect on the next pass | 0.76 of it | **failed** |
| C2 | that effect below the median of its 20 controls of matched size | 0.085 against a median of 0.229, below all 20 | held |
| C3 | all four conditions met with the swap and controls of matched size | 1, 2 and 4 fail | **failed** |
| C4 | condition 1 holds | 8.5 against 1.0 to 1.4 | **failed** |
| C5 | no qualification with the frozen mean replacement | none | held |

Reading. The pass count is memory the loop makes and reads: the next pass answers to a swap of it 12.7 times
as much as to a random direction moved as far. It is not held in a place of its own: the input layers write
the same directions, and the output layers answer to the swap three quarters as much as the next pass does,
though less than to random directions moved as far (0.37 times). What I told Brian before the run, that it
would pass the first three conditions, was wrong for the first two. `[measured]` for the numbers, `[inferred]`
for the reading.

*The bridge transplant* (`results/phase3/bridge_v1`; 228 pairs on held-out cities; preference: log-probability
of the donor's whole answer minus that of the receiver's own; -8.15 unedited, +8.02 on the donor's prompt):

| Handed from the donor | Pass 2 reads it: share of the way | Pass 3 reads it | Donor's answer the likelier one (pass 3), % |
|---|---|---|---|
| The whole message, from the city on | 0.060 | 0.386 | 32.0 |
| The message at the city's tokens | 0.041 | 0.085 | 5.7 |
| Between the city and the last position | 0.004 | 0.088 | 4.4 |
| The last position | 0.001 | 0.020 | 2.6 |
| The bridge-country subspace at the last position | 0.0005 | 0.013 | 2.2 |
| Its 20 controls | -0.0007 to 0.0007 | -0.0001 to 0.0015 | |
| The donor's prelude output instead, own message | 0.056 | 0.172 | 11.8 |

| | Prediction | Result | |
|---|---|---|---|
| B1 | the whole message handed to pass 3 moves the preference more than half of the way | 0.386 | **failed** |
| B2 | the last position alone moves it less than a quarter of the way | 0.020 | held |
| B3 | the bridge subspace at the last position moves it further than every control | 0.013 against at most 0.0015 | held |
| B4 | and by less than a tenth of the way | 0.013 | held |
| B5 | the city's tokens alone move it further than the last position alone | 0.085 against 0.020 | held |
| B6 | the donor's prelude output moves it less than the donor's whole message | 0.172 against 0.386 | held |

Reading. Prediction 3 of the brief moves from inconclusive to partly supported: what pass 2 hands pass 3 is
used for the answer, more than the pass's depth-wise input is, and it is spread over the positions from the
city on. The part that can be named as the bridge country, its subspace at the answer position, is real and
small (1.3% of the way). The transplant of a whole message does not tell the country from anything else pass
2 made of the city. `[measured]` for the numbers, `[inferred]` for the reading.

*A correction to D123.* It said that under the second answer rule "the other models change by 3 points at
most". The largest change of another cell is 5.7 points (`ft16` at 2 passes, 19.6 to 25.3). The three
statements made there from the table hold under the second rule too.

*The bridge fit.* Its first version read the full capture, which stored the last position of only 30 two-hop
prompts (20 countries). It was replaced before any run by a fit on the content capture, which stored all 342
(57 countries, 228 fit prompts, 114 held out). No model run used the first.

Cost of the two jobs: about $1.60 (quoted to Brian as about $3). Spent of the $100: about $49.58. Wanted by
Brian for later and not started: the fine-tune again with three times as many steps (about $7).

**D125. Brian's go for two more runs and for following what turns up; the longer fine-tune, its control, and
predictions (his decision; the design and the control are mine).** 2026-12-04, 22:15. Brian: "Go ahead and run
both tests. I am going to bed. If something interesting pops up follow it as long as you feel comfortable." The
two tests are the ones I had priced for him: an answer test in the model's chat format (about $3) and the
fine-tune again with three times as many steps (about $7). Spent of the $100 so far: about $49.58; I keep $10 of
it unspent, as in D105.

*The longer fine-tune needs its control, which my price left out.* What a randomised count costs at three passes
is the difference between the arm with a randomised count and the arm fine-tuned at 3 passes only. Both get
better with more steps, so one arm at 750 steps would say nothing about the difference. Two arms of 750 steps
are about $10 to $11 together, not $7. I run both, on his word to follow things as far as I am comfortable, and
say so in the report.

- `configs/phase5_inkling_ft16_s750.yaml` and `configs/phase5_inkling_ft3_s750.yaml`: the arms `ft16` and `ft3`
  of D106 with 750 steps in place of 250 (the same seed, data, adapters, learning rate and warm-up; the cosine
  decay is over the 750 steps). The evaluation curve is taken on 35 prompts after 0, 125, 250, 375, 500 and 625
  steps; the 140 prompts of the sweep after the last.
- A limit known in advance: the training prompts are the same 1,681, so 750 steps go over them about 6 times
  (250 steps: about twice). Whatever the longer arms gain may be memory of those prompts. The evaluation prompts
  are others, and two of their categories (shuffled tokens) are of kinds the fine-tune never sees.

| | Prediction | My probability |
|---|---|---|
| F1 | `ft16` with 750 steps: loss with 3 passes on the 140 prompts below the 2.485 of 250 steps | 80% |
| F2 | the difference to the control with 3 passes is below the 0.092 of the 250-step arms | 55% |
| F3 | the round of three stays gone: loss with 4, 5 and 6 passes each within 0.05 of the loss with 3 | 90% |
| F4 | the control keeps the round: loss with 4 passes more than 0.2 above its loss with 3 | 90% |
| F5 | no overfitting in the control: its loss with 3 passes on the 35 curve prompts is lower after 625 steps than after 250 | 65% |
| F6 | on the shuffled-token prompts the difference with 3 passes is below the 0.077 of the 250-step arms | 50% |

*[Pointer added 2026-12-05: the time of day given in D125 is wrong (D127).]*

**D126. The answer test in the chat format: what the template does, the questions, the rule, and predictions
(the design is mine; Brian's go is in D125).** 2026-12-04, 23:10.

*The chat template was read before use* (`chat_template.jinja` of both checkpoints, 6.9 kB; the two differ only
in how a tool call is headed). It is a Jinja template rendered by the library's sandbox, not model code. It
writes an optional tool declaration, then one system message "Thinking effort level: x" (0.9 unless
`reasoning_effort` is given; "none" gives 0), then each message as a role token, a content-type token, the text
and `<|end_message|>`. It has no generation prompt: the model writes `<|message_model|>` and a content type
itself. Nothing in it reads files or the network.

*The test.* `loopmem.runs.inkling_answers` with `format: chat`. A question is one user message, thinking effort
none, and the reply is started for the model with `<|message_model|><|content_text|>`, so that it answers at
once at every pass count (left to itself it could open a thinking message). 5 tokens are written greedily; the
reply is the text before the first special token.

*The questions* (`data/phase5_chat_questions.jsonl`, built by `loopmem.data.chat_questions`): 100 new sums and
200 new pointer chains (50 each of 1, 2, 3 and 4 hops) from the generators of the fixed set with seeds of their
own, none of them in the fixed set, and the 58 two-hop facts no fine-tune saw. Each asks for the answer alone.
31 to 69 tokens with the template.

*The rule, fixed before any run:* right if the reply contains the answer as a whole word (case, accents and the
commas inside numbers ignored); for a pointer chain, if the first letter A to H standing alone in the reply is
the answer. Also reported: the share of replies that are the answer and nothing else, and the log-probability
of the whole answer.

*Models:* shipped, the control `ft3`, `ft16`, the research model; then the two 750-step arms of D125 when they
exist. Passes 1, 2, 3, 4, 6, 10. `ft112` is left out to keep the cost near what I quoted. The fine-tunes were
made on bare text and never saw the chat format. One limit to keep in mind: with 50 chains per number of hops,
a cell of that table is good to about 7 points.

The shipped model runs first, alone, as the check that the format gives direct answers.

| | Prediction | My probability |
|---|---|---|
| Q1 | shipped, 3 passes: more than half of the 358 questions right | 65% |
| Q2 | shipped: more right with 3 passes than with each of 1, 2 and 4 | 80% |
| Q3 | shipped: the share with 6 passes is within 10 points of the share with 3 | 40% |
| Q4 | `ft16` with 3 passes is within 5 points of the control with 3 | 60% |
| Q5 | the control with 3 passes is no more than 10 points below the shipped model with 3 (a bare-text fine-tune does not break the chat format) | 60% |
| Q6 | `ft16`: 1 pass is more than 10 points below 3 passes | 60% |
| Q7 | research model, pointer chains of 2 or more hops: more right with 6 passes than with 2 | 65% |
| Q8 | research model: the share with 10 passes is within 5 points of the share with 6 | 75% |

*[Pointer added 2026-12-05: the time of day given in D126 is wrong (D127).]*

**D127. The chat-format answers scored: only the model fine-tuned with a randomised count answers at once at
other pass counts; then the same test with room to write, and its predictions (the readings and the second
design are mine).** 2026-12-04, 23:15. (The times given in D125 and D126 were wrong: they were written at
about 22:40 and 22:49.)

Share right at once, % of 358 questions, chat format, 5 tokens written (`results/phase5/chat_answers_*_v1`).
The two fine-tuned models are INDUCED and were fine-tuned on bare text only; every count a model was not
trained with is EXTRAPOLATION:

| Passes | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|
| shipped | 7.5 | 0.0 | 53.9 | 16.5 | 11.5 | 4.7 |
| fine-tuned at 3 only (control, 250 steps) | 4.2 | 20.7 | 57.3 | 16.5 | 34.6 | 10.6 |
| fine-tuned with 1 to 6 (250 steps) | 10.6 | 47.5 | 59.2 | 50.8 | 45.3 | 41.3 |
| research model | 4.7 | 9.5 | 15.4 | 14.5 | 15.9 | 16.5 |

By kind with 3 passes (shipped, control, `ft16`, research): sums 85, 83, 81, 14; pointer chains of 1 hop 90,
100, 96, 4; of 2 to 4 hops 18, 15, 24, 0 (chance is 12 to 17); two-hop facts 62, 86, 81, 67. `[measured]`

| | Prediction | Result | |
|---|---|---|---|
| Q1 | shipped, 3 passes: more than half right | 53.9% | held |
| Q2 | shipped: more right with 3 than with each of 1, 2 and 4 | 53.9 against 7.5, 0.0, 16.5 | held |
| Q3 | shipped: 6 passes within 10 points of 3 | 11.5 against 53.9 | **failed** |
| Q4 | `ft16` with 3 within 5 points of the control with 3 | 59.2 against 57.3 | held |
| Q5 | the control with 3 no more than 10 points below the shipped model | 57.3 against 53.9 | held |
| Q6 | `ft16`: 1 pass more than 10 points below 3 | 10.6 against 59.2 | held |
| Q7 | research model, chains of 2 or more hops: more right with 6 passes than with 2 | 0.0 and 0.0 | **failed** |
| Q8 | research model: 10 passes within 5 points of 6 | 16.5 against 15.9 | held |

What it says, and what it cannot say.

- **In its own chat format the shipped model answers at once only with its three passes.** With any other count
  it does not give a wrong answer so much as stop following "answer only": it restates the sum, or writes the
  first step ("Munich is located in Germany"), or text of the kind a thinking message holds ("The user asks:
  What"). Five tokens end before it gets anywhere. So this table is the share of direct answers, not of
  questions the model can answer. `[measured]`
- **Six passes do not bring the direct answer back** (11.5%), though the next-token loss on bare text is nearly
  as low with 6 as with 3. The control fine-tuned at 3 passes does come back part of the way (34.6%).
  `[measured]`
- **The model fine-tuned with a randomised count answers at once with 2, 4, 6 and 10 passes** (41% to 51%, 59%
  with 3), and it was fine-tuned on bare text for 250 steps, never on a chat. With 3 passes it is right as
  often as the control and the shipped model. With 1 pass it is not (10.6%). `[measured]`
- **The research model does not answer at once in this set-up at any count:** it opens with "We need answer
  number only" and the like, so 5 tokens say little about it. `[measured]`
- No model here follows a pointer chain of two or more hops without writing. `[measured]`

*The same test with room to write* (`configs/phase5_chat_room_*.yaml`; `answers.cache`, `first_tokens`). 40
tokens instead of 5, decoded with the library's key-value cache in batches of prompts of one length; on the
tiny model the cached decoder writes the same tokens as the uncached one at 1, 2, 3 and 5 passes. `right` and
`exact` stay judged on the first 5 tokens. Added: whether the whole reply contains the answer (sums and
two-hop facts; a pointer reply that traces arrows names many letters, so chains are left out of that measure),
whether a two-hop reply names the bridge country, which the question does not, and the length of the reply.
Models: shipped, `ft16`, the research model; the 750-step arms when they exist.

| | Prediction | My probability |
|---|---|---|
| R1 | shipped, two-hop facts, 2 passes: the whole reply contains the answer for more than half | 60% |
| R2 | shipped, two-hop facts: the reply names the bridge country more often with 1 and with 2 passes than with 3 | 75% |
| R3 | shipped: the mean reply is shortest with 3 passes | 85% |
| R4 | shipped, sums, 2 passes: fewer than 20% of replies contain the right sum | 60% |
| R5 | research model, sums, 3 passes: more than half of the replies contain the right sum | 55% |
| R6 | `ft16`, sums and two-hop facts: the share with the answer in the reply at 2, 4 and 6 passes is each within 10 points of the share at 3 | 70% |
| R7 | shipped: the first five tokens of the cached decoder give the same reply as the uncached run for at least 95% of question and pass-count pairs | 80% |

**D128. Following the chat result: a second seed, the arm with 1 to 12 passes, and the two partial fine-tunes,
in the same test (mine, on Brian's word in D125 to follow what turns up).** 2026-12-04, 23:25. The result of
D127 that matters most is that `ft16` answers at once at pass counts where the shipped model does not. It
rests on one fine-tune. Four adapters that already exist go through the 5-token test of D126, about $0.73
each: `ft16` with seed 1 (is it the seed?), `ft112` (does a wider range hold 10 passes better?), and the two
arms that trained one part only, the message readers and gates or the attention adapters (which part does
it?). INDUCED, all four.

| | Prediction | My probability |
|---|---|---|
| S1 | seed 1: right at once with 2, 4 and 6 passes, each above 35% | 80% |
| S2 | seed 1 with 3 passes within 5 points of the first seed's 59.2% | 75% |
| S3 | `ft112` with 10 passes above `ft16`'s 41.3% | 60% |
| S4 | readers and gates only: with 2 and with 4 passes each above 30% | 55% |
| S5 | attention adapters only: with 2 and with 4 passes each above 30% | 55% |
| S6 | both partial arms with 3 passes within 10 points of the shipped model's 53.9% | 75% |

**D129. Does the pass counter decide whether the model answers at once? A hold test in the chat format (mine,
on Brian's word in D125).** 2026-12-04, 23:30. In the chat format the shipped model answers at once with three
passes and writes a first step or a restatement with any other count (D127). The hold test of D94 showed on
bare text that pass 4, handed the counter content of the second state, acts as a last pass. If the counter is
what tells the model the answer is due, that edit should bring the direct answer back at four passes. And a
second pass told it is the last would show what two passes of work can answer.

`loopmem.runs.inkling_chat_hold`, `configs/phase4_inkling_chat_hold.yaml`. The 208 questions of the kinds the
shipped model answers at once with three passes (100 sums, 50 chains of one hop, 58 two-hop facts); 5 tokens
written with the step-by-step driver, the edit made anew at every token. Conditions: 2, 3 and 4 passes
unedited; 4 passes with pass 4 reading the third state with the content of the counter's two directions taken
from the prompt's own second state, and from the mean second state of the fit prompts; 2 passes with pass 2
reading the first state with the mean counter content of a second state. Each edit next to the same edit in 3
of the matched random subspaces of the hold test. EXTRAPOLATION at 2 and 4 passes; an edited run is not the
shipped model's forward. On these 208 the unedited shares are about 0% (2 passes), 80% (3) and 19% (4).

| | Prediction | My probability |
|---|---|---|
| H1 | 4 passes, pass 4 handed its own second state's counter content: right at once on more than 35% | 65% |
| H2 | and within 15 points of the share with 3 passes | 30% |
| H3 | its three controls each within 5 points of the unedited share with 4 passes | 85% |
| H4 | the mean-content version within 10 points of the own-state version | 70% |
| H5 | 2 passes, pass 2 handed the mean counter content of a second state: right at once on more than 20% | 40% |

**D130. Room to write, four more adapters and the hold test in the chat format, scored; and the converse test
(the readings are mine).** 2026-12-04, 23:40. 16 of 18 predictions held (R 7 of 7, S 5 of 6, H 4 of 5).

*Room to write* (`results/phase5/chat_room_*_v1`; 40 tokens; sums and two-hop facts, 158 questions; pass counts
a model was not trained with are EXTRAPOLATION, `ft16` is INDUCED):

| | Passes | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|---|
| shipped | the reply contains the answer, % | 28.5 | 31.0 | 91.1 | 35.4 | 76.6 | |
| | sums | 0 | 0 | 90 | 5 | 82 | |
| | two-hop facts | 77.6 | 84.5 | 93.1 | 87.9 | 67.2 | |
| | two-hop replies that name the bridge country, % | 91.4 | 89.7 | 8.6 | 69.0 | 56.9 | |
| | mean tokens in a reply (all 358; capped at 40) | 37.0 | 27.1 | 3.1 | 17.7 | 9.1 | |
| `ft16` | the reply contains the answer, % | 80.4 | 77.8 | 86.7 | 82.9 | 79.7 | |
| | two-hop replies that name the bridge country, % | 55.2 | 43.1 | 12.1 | 10.3 | 20.7 | |
| | mean tokens in a reply | 6.7 | 4.1 | 4.6 | 4.1 | 2.7 | |
| research model | the reply contains the answer, % | 89.9 | 70.3 | 70.9 | 68.4 | 71.5 | 75.9 |
| | two-hop replies that name the bridge country, % | 44.8 | 32.8 | 19.0 | 34.5 | 32.8 | 24.1 |
| | mean tokens in a reply | 13.6 | 12.5 | 18.9 | 10.6 | 11.9 | 10.0 |

| | Prediction | Result | |
|---|---|---|---|
| R1 | shipped, two-hop, 2 passes: the answer in more than half of the replies | 84.5% | held |
| R2 | shipped, two-hop: the bridge country named more often with 1 and 2 passes than with 3 | 91.4, 89.7 against 8.6 | held |
| R3 | shipped: the reply is shortest with 3 passes | 3.1 tokens against 9.1 to 37.0 | held |
| R4 | shipped, sums, 2 passes: under 20% contain the right sum | 0% | held |
| R5 | research model, sums, 3 passes: over half contain the right sum | 58% | held |
| R6 | `ft16`: 2, 4 and 6 passes each within 10 points of 3 | 77.8, 82.9, 79.7 against 86.7 | held |
| R7 | cached and uncached decoding agree on at least 95% of pairs | same verdicts on 99.94% | held |

- **With three passes the shipped model does the middle step of a two-hop question without writing it; with
  one or two it writes it.** "Euro" with three passes; "Munich is located in Germany, which uses the euro."
  with one. The bridge country is named in 9% of replies with three passes and in 90% with one or two, and the
  answer is still in 78% and 85% of those replies. `[measured]`
- **Fewer passes do not make the shipped model cheaper:** the reply grows from 3 tokens to 27 (two passes) and
  37 (one pass, where only 13% of replies end within 40 tokens). Sums fail outright with 1, 2 and 4 passes
  (0%, 0%, 5%) and come back with 6 (82%, with the sum restated first). `[measured]`
- **The model fine-tuned with a randomised count keeps its answers and their length at every count from 1 to
  6:** 78% to 87% with the answer, 3 to 7 tokens. With one pass it too writes the middle step more often (55%).
  `[measured]`
- The research model, given room, has the answer in about 70% of replies from 2 to 10 passes and in 90% with
  one pass, where it writes sums out. `[measured]`

*Four more adapters* (`chat_answers_*`, right at once, % of 358; INDUCED):

| Passes | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|
| `ft16` (D127) | 10.6 | 47.5 | 59.2 | 50.8 | 45.3 | 41.3 |
| `ft16`, seed 1 | 10.3 | 39.1 | 54.7 | 54.2 | 47.8 | 46.4 |
| `ft112` | 10.1 | 51.4 | 65.9 | 52.8 | 53.1 | 47.2 |
| message readers and gates only | 7.5 | 14.2 | 55.0 | 58.1 | 42.7 | 41.3 |
| attention adapters only | 11.7 | 48.9 | 61.2 | 57.3 | 45.3 | 45.3 |

| | Prediction | Result | |
|---|---|---|---|
| S1 | seed 1: 2, 4 and 6 passes each above 35% | 39.1, 54.2, 47.8 | held |
| S2 | seed 1 with 3 passes within 5 points of 59.2 | 54.7 | held |
| S3 | `ft112` with 10 passes above 41.3 | 47.2 | held |
| S4 | readers and gates only: 2 and 4 passes each above 30% | 14.2 and 58.1 | **failed** |
| S5 | attention adapters only: the same | 48.9 and 57.3 | held |
| S6 | both partial arms with 3 passes within 10 points of 53.9 | 55.0 and 61.2 | held |

The direct answer at other counts is not a matter of the seed. Either part of the fine-tune gives it beyond
three passes; with two passes the attention adapters do and the path between passes alone does not.
`[measured]`

*The hold test in the chat format* (`results/phase4/inkling_chat_hold_v1`; shipped model, 208 questions, right
at once, %; EXTRAPOLATION at 2 and 4 passes, and an edited run is not the shipped model's forward):

| Condition | Right at once | Its 3 controls | Sums | Chains of one hop | Capital | Currency |
|---|---|---|---|---|---|---|
| 3 passes | 79.8 | | 85 | 90 | 77 | 46 |
| 4 passes | 18.8 | | 4 | 28 | 50 | 21 |
| 4 passes, pass 4 handed the counter content of the prompt's own second state | 56.2 | 14.9 to 18.8 | 53 | 58 | 80 | 39 |
| 4 passes, pass 4 handed the mean counter content of a second state | 55.8 | 15.4 to 19.2 | 52 | 60 | 73 | 43 |
| 2 passes | 0.0 | | 0 | 0 | 0 | 0 |
| 2 passes, pass 2 handed the mean counter content of a second state | 26.9 | 0.0 to 0.0 | 37 | 34 | 7 | 0 |

| | Prediction | Result | |
|---|---|---|---|
| H1 | 4 passes with the edit: more than 35% | 56.2% | held |
| H2 | and within 15 points of the share with 3 passes | 23.6 points below | **failed** |
| H3 | the controls within 5 points of the unedited 4 passes | 14.9 to 18.8 against 18.8 | held |
| H4 | the mean-content version within 10 points of the own-state version | 55.8 against 56.2 | held |
| H5 | 2 passes with the edit: more than 20% | 26.9% | held |

- **The counter decides whether the model answers at once.** Two directions of the state, set at every
  position to what a second state holds, take the share of direct right answers with four passes from 19% to
  56%; the same edit in matched random directions changes nothing. The mean content of any second state does
  as well as the prompt's own, so the edit needs no knowledge of the prompt. `[measured]`
- **A second pass told it is the last answers sums and one-hop chains at once (37%, 34%) and two-hop facts
  not at all (7%, 0%).** Unedited, two passes give no direct answer to anything. Read with D124: the hop is
  made in the pass before the last, so a model with one pass before the last has not made it. `[inferred]`

*The converse, and six passes* (`configs/phase4_inkling_chat_hold_b.yaml`). If the counter decides it, then
pass 3 handed the counter content of a first state should act as a middle pass, and the direct answer with
three passes should go. And six passes, which on bare text are nearly as good as three, give a direct answer
to few questions (D127): does a last-pass counter at pass 6 bring it back?

| | Prediction | My probability |
|---|---|---|
| N1 | 3 passes, pass 3 handed its own first state's counter content: right at once falls below 20% (from 79.8%) | 75% |
| N2 | its three controls stay within 5 points of 79.8% | 85% |
| N3 | 6 passes, pass 6 handed the mean counter content of a second state: right at once more than 15 points above the unedited 6 passes | 45% |

Spent of the $100 so far: about $60.7, with the two long fine-tunes still running (about $10.8 more).

**D131. The 750-step arms scored: the control overfits and the arm with a randomised count does not; a capture
of each for the loss by kind of prompt (the reading is mine).** 2026-12-04, 23:50. INDUCED results.

Next-token loss on the 140 sweep prompts:

| Passes | 1 | 2 | 3 | 4 | 5 | 6 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| control, 250 steps | 3.255 | 2.896 | 2.393 | 2.778 | 2.682 | 2.441 | 2.546 | 2.580 |
| control, 750 steps | 3.260 | 2.878 | 2.752 | 3.123 | 2.822 | 2.708 | 2.822 | 2.836 |
| 1 to 6 passes, 250 steps | 2.592 | 2.496 | 2.485 | 2.497 | 2.506 | 2.521 | 2.562 | 2.592 |
| 1 to 6 passes, 750 steps | 2.564 | 2.501 | 2.502 | 2.520 | 2.546 | 2.558 | 2.584 | 2.587 |

On the 35 curve prompts, loss with 3 passes after 125, 250, 375, 500, 625 steps: control 2.608, 2.648, 2.675,
2.747, 2.869; randomised count 2.699, 2.680, 2.620, 2.650, 2.643. Mean training loss over the last 125 steps:
control 0.87, randomised count 1.31 (first 125 steps: 1.74 and 1.91). `[measured]`

| | Prediction | Result | |
|---|---|---|---|
| F1 | `ft16`, 750 steps: loss with 3 passes below 2.485 | 2.502 | **failed** |
| F2 | difference to the control with 3 passes below 0.092 | -0.250 | held, for a reason I had not foreseen |
| F3 | loss with 4, 5 and 6 passes each within 0.05 of the loss with 3 | 0.018, 0.044, 0.056 above | **failed**, by 0.006 at 6 passes |
| F4 | the control keeps the round: 4 passes more than 0.2 above 3 | 0.371 | held |
| F5 | no overfitting in the control (curve, 625 steps against 250) | 2.869 against 2.648 | **failed** |
| F6 | shuffled-token prompts: difference with 3 passes below 0.077 | needs the capture below | open |

Reading. The limit I named in D125 is what happened. 750 steps go over the same 1,681 prompts six times. The
control learns them (training loss 0.87) and gets worse on other prompts from step 125 on: 2.39 after the
250-step run, 2.75 after this one. The arm with a randomised count learns them less (1.31) and holds on other
prompts (2.485, then 2.502). So this run cannot say what a randomised count costs after longer training: the
difference changed sign because the control broke, not because the other arm caught up. What it does say is
that drawing the pass count at random protects this fine-tune against memorising its prompts. `[measured]` for
the numbers; `[inferred]` that the protection is the randomised count as such, with one seed and one data set.
A clean answer to the cost needs more training text, not more steps on this text.

*A capture of each arm to 6 passes* (`configs/phase5_inkling_ft16_s750_pass6.yaml`, `..._ft3_s750_pass6.yaml`,
the 140 prompts of the 33-pass captures): for the loss by kind of prompt, which scores F6 and says whether the
control is worse everywhere or on the kinds it was trained on. One more prediction:

| | Prediction | My probability |
|---|---|---|
| F7 | the control with 750 steps is worse than with 250 steps (3 passes) on the shuffled-token prompts too, by more than 0.1 nats | 55% |

Cost of the two fine-tunes: about $9.49 (58.6 and 55.3 minutes).

**D132. The converse hold test, the 750-step arms by kind of prompt and in the chat format, scored; where the
night stands (the readings are mine).** 2026-12-05, 00:10.

*The converse and six passes* (`results/phase4/inkling_chat_hold_b_v1`; shipped model, 208 questions, right at
once, %; EXTRAPOLATION at 6 passes, and an edited run is not the shipped model's forward):

| Condition | Right at once | Its 3 controls | Sums | Chains of one hop | Capital | Currency |
|---|---|---|---|---|---|---|
| 3 passes | 79.8 | | 85 | 90 | 77 | 46 |
| 3 passes, pass 3 handed the counter content of the prompt's own first state | 28.4 | 77.9 to 79.8 | 0 | 70 | 40 | 43 |
| 3 passes, pass 3 handed the mean counter content of a first state | 26.9 | 77.9 to 79.3 | 0 | 66 | 33 | 46 |
| 6 passes | 13.9 | | 7 | 30 | 20 | 4 |
| 6 passes, pass 6 handed the mean counter content of a second state | 36.5 | 13.5 to 13.9 | 48 | 34 | 33 | 4 |

| | Prediction | Result | |
|---|---|---|---|
| N1 | 3 passes with the edit: right at once below 20% | 28.4% | **failed** |
| N2 | its controls within 5 points of 79.8% | 77.9 to 79.8 | held |
| N3 | 6 passes with the edit: more than 15 points above the unedited 6 passes | 22.6 points above | held |

With D130: the counter is what most of the direct answer hangs on, in both directions. A third pass told it
is the second stops answering sums at once (85% to 0%) and keeps most one-hop chains (70%). `[measured]`

*The 750-step arms by kind of prompt* (6-pass captures; loss with 3 passes; INDUCED; the shipped model for
reference from the sweep of Phase 4):

| Kind | Positions | Shipped | Control, 250 steps | Control, 750 | 1 to 6 passes, 250 | 1 to 6 passes, 750 |
|---|---|---|---|---|---|---|
| prose | 1,003 | 3.010 | 2.759 | 3.437 | 2.801 | 2.951 |
| code | 1,449 | 1.596 | 1.239 | 1.594 | 1.290 | 1.350 |
| shuffled tokens (never trained on) | 990 | 6.220 | 6.222 | 6.810 | 6.297 | 6.452 |
| one token repeated (never trained on) | 391 | 0.315 | 0.261 | 0.413 | 0.307 | 0.332 |
| sums | 100 | 4.399 | 2.523 | 2.307 | 2.683 | 2.309 |
| pointer chains | 749 | 2.091 | 0.577 | 0.547 | 0.617 | 0.552 |
| two-hop facts | 203 | 2.514 | 0.901 | 0.696 | 1.858 | 0.715 |
| all | 4,885 | 2.892 | 2.393 | 2.752 | 2.485 | 2.502 |

| | Prediction | Result | |
|---|---|---|---|
| F6 | shuffled tokens: the difference with 3 passes below 0.077 | -0.358 | held, because the control got worse |
| F7 | the control with 750 steps worse than with 250 on shuffled tokens by more than 0.1 | 0.588 worse | held |

The control with 750 steps is worse than the shipped model on prose and on shuffled tokens and as good as it
on code: it kept improving on the three formulaic kinds and lost on running text, trained on or not. The arm
with a randomised count lost a quarter as much on those (0.15 against 0.68 on prose, 0.16 against 0.59 on
shuffled tokens). `[measured]` F1 to F7: 4 of 7 held.

*The 750-step arms in the chat format* (`chat_room_ft16_s750_v1`, `chat_room_ft3_s750_v1`; 358 questions):

| | Passes | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| control, 750 steps | right at once, % | 6.1 | 14.5 | 58.9 | 24.6 | 37.4 |
| | the reply contains the answer, % (158) | 22.2 | 29.1 | 89.9 | 30.4 | 79.7 |
| | mean tokens in a reply | 29.6 | 25.9 | 17.9 | 17.8 | 26.1 |
| 1 to 6 passes, 750 steps | right at once, % | 10.6 | 39.7 | 52.8 | 53.1 | 42.2 |
| | the reply contains the answer, % (158) | 72.8 | 72.2 | 71.5 | 69.6 | 69.0 |
| | mean tokens in a reply | 6.0 | 3.2 | 3.5 | 3.3 | 7.4 |

No prediction was written for these two. More steps did not help the arm with a randomised count in the chat
format: it is right at once as often as after 250 steps at 4 passes and less often at 2, 3 and 6, and its sums
fell from 81% to 55% with 3 passes. The control with 750 steps writes long replies even with 3 passes (18
tokens; the shipped model: 3). `[measured]`

*Where the night stands.* 36 predictions written and scored since D125 (F 4 of 7, Q 6 of 8, R 7 of 7, S 5 of
6, H 4 of 5, N 2 of 3): 28 held. Since 2026-12-03: 161 predictions, 126 held. Spent that night: about $25.24;
of the $100: about $74.82. Nothing is running. What Brian asked for cost about $12.4 against the $10 I had
quoted (the control arm was missing from my price); the other $12.9 I chose to spend on what the chat test
turned up, on his word to follow it.

What I take from the night, in order of how much it changes the picture:

1. In its chat format the shipped model answers at once only with three passes; elsewhere it writes its
   working, and the reply grows from 3 tokens to 27 and more. The pass count is not a dial on this model.
2. The counter is what that hangs on: two directions of the state switch the direct answer on with four or
   six passes and off with three.
3. A fine-tune of 0.1% of the weights on bare text, with the pass count drawn at random, makes it a dial: the
   answer is in 78% to 87% of replies from 1 to 6 passes, in 3 to 7 tokens. Two seeds; either part of the
   fine-tune alone does it beyond three passes.
4. With three passes the model does the middle step of a two-hop question silently, and with one or two it
   writes the step out. With D124 and the two-pass edit: the hop is made before the last pass.
5. More steps on the same text is not the way to measure what a randomised count costs: the control
   memorises. The randomised count protects against that.

**D133. An audit of every document against the run outputs, and a separate document of possible
correspondence (Brian's request; the method and the corrections are mine).** 2026-12-05. Brian: "Will you audit
all the documentation. And create a seperate possible corripsondance document?" and then "Then commit and push.
If you can update the artifacts too that would be fantastic." No model was run and nothing was spent on cloud
compute.

*How.* Seven readers that had not written the notes (subagents on a smaller model, read-only) took one part
each: the notes of Phases 1 and 2 and of first light; Phase 3; Phase 4; Phase 5; the README, the draft note and
the spend log; the brief's rules against every results document; this log and the smaller notes. Each compared
every number with the generated file it comes from and reported mismatches, numbers without a source,
contradictions and sentences a careful reader would misread. They report about 250, 330, 230 and 450 numbers
found right in the phase notes, about 220 claims in the three top-level documents, and every total of this log
from D66 on recounted. I checked each reported mismatch against the run outputs myself before changing
anything, and did the search for secrets, personal details and dead file references with scripts (none found).

*Numbers and statements corrected* (each is marked in its note with this date):

| Where | It said | The run outputs say |
|---|---|---|
| Phase 5, toys, and the README | "No eigenvalue moves towards 1 ... in every arm" | true of the register arms (0.15 to 0.42); in the carry toy trained with a randomised count the same block of the Jacobian has a leading modulus of 1.00 and 0.99, random blocks 0.86 to 0.94 (`analysis/tables.md`) |
| Phase 4, 5, README | the shipped model "answers at once with three passes and with no other count" | 53.9% right at once with 3 passes, 0% to 16.5% elsewhere; in the hold test's 208 questions 18.8% with 4 passes; "right at once" counts any five tokens that contain the answer |
| Phase 4, twins | "every position after it in the prompt is apart too (66 of 66)" | 66 of 66 at 0.1% of the state; 61 of 66 at the 1% the note uses elsewhere (research model: 39 of 39 and 28 of 39) |
| Phase 4, twins | "growing 12-fold in that one pass" | median 12.7 |
| Phase 4, forced routing | "no position ... is more than 0.1% of the state away" | the largest distance is 0.105% |
| Phase 4, sweep | last-round steps and KL listed in another order than the loss, marker and entropy; "creeps up by 0.021 nats" | in the order first, second, third pass of a round: steps 0.75, 0.50, 0.70 and KL 0.25, 0.16, 0.21; 0.020 nats from 3 to 33 passes |
| Phase 4, In brief | the held run's loss "above every phase of the unedited round"; twins "end a tenth of the state apart" | above every phase at 12 passes only (at pass 7 it is below); 12% on Inkling and 5% on the research model |
| Phase 4, the brief's question | the cycle supported by "3.5% of positions are cyclic" | the frozen class calls more of the research model cyclic (12.6%); the answer rests on the loss, the probe and the periodic-routing test, and is now tagged `[inferred]` |
| Phase 5, chat | "41% to 51% ... in two seeds"; "two seeds" on the result with room | the first seed's range; the second is 39% to 54%, and was not run with room |
| Phase 5, chat | the answer "is still in 78% and 85% of those" | 78% and 85% of all two-hop replies; 74% and 87% of those that name the country |
| Phase 5, register | "Emptying 16 to 64 coordinates costs ... 0.003 to 0.008 nats" | -0.002 to +0.007 (2.890, 2.895, 2.900 against 2.892); and it is the construction, not an ablation with a control |
| Phase 5 | "from 0.24 to 0.06"; "31% to 100% ... all but two"; training loss 1.31; "about $41" | 0.23; 25% to 100%, all but three of 16; 1.32 (mean of the last 100 steps); about $67 with the runs since 2026-12-04 |
| Phase 3 | "1.6 to 3.7"; persistence controls "0.08 and 0.11" under a heading that says matched size; "the first 25 ... held" | 1.7 to 3.7; 0.08 and 0.11 are the controls of matched variance, 0.06 and 0.09 those of matched size; 24 held and one held in one half |
| Phase 1, "where found" | clearing the count's direction changes the output "by less than 1e-6 nats" | 3e-9 and 3e-7 at the median; above every control at 34 of 128 points; up to 5.5 nats at single points |
| Phase 2, swaps | the two halves' "numbers are identical" | they mirror each other (41 and 16 against 40 and 17); identical only for the 40 pairs run both ways |
| First light | 2230 not "among the six largest" after pass 3; rates 0.966 to 0.973, cosines -0.79 to -0.86 | it is the sixth; 0.963 to 0.973, -0.79 to -0.96 |
| README | the brief "has not been edited since it was written" | one statement was taken out on 2026-12-01 (D74) |

*A run that was in this log and not in its note.* The marker and the output layers (D118, D119,
`inkling_coda_marker_v1`): the README said it was in the Phase 4 note, and that note still listed the
prediction as not tested. It has its section there now.

*Statements that later runs had overtaken,* now brought up to date: "still at pilot size" for the counter's
replay and the transplant in the Phase 3 note (seven places); "nothing was run on the research model" and "the
only run away from three passes is the one at four"; the README's status heading of 2026-12-03, with the
present state 190 lines down; "prediction 3: open" in the draft note; the limits of the Phase 5 note on longer
fine-tunes; the status of six smaller notes, each of which now opens with a dated line saying what has changed
since it was written. `NOTES/compute.md` has a summary of the three budgets at its top (about $128.25 in all;
every subtotal recomputed and found right).

*Against the brief's rules.*
- Tags: each phase note now says that the numbers in its tables are `[measured]`, and the verdict tables and the
  answer to the brief's question are tagged.
- Extrapolation: the passes figure's title said "beyond 3 passes" and the figure plots one and two passes as
  well; it now reads "all counts but 3" (regenerated from the same numbers). Tables of fine-tuned arms and of
  the chat tests now say which rows are induced and which are unchanged checkpoints at counts they were not
  trained with.
- Controls: the run that holds the counter at every pass now shows its control rows; coordinate 2027 in the
  hold test has its controls beside it. Three places are left with a note that no random control was run: the
  removal of probe directions in the Phase 3 pilot, the 1.63 direction followed at finite size (a check of the
  Jacobian, not a claim about importance), and the register's construction on Inkling.
- Ablation: "clearing" a register is replacement by the mean of the pass, and the notes now say so.
- Failed predictions: every phase note names them near its top. Phase 5 had given only counts.
- Wording: "told it is the last", "tells each pass which step it is", "trust the message", "the model prefers"
  and "does the middle step silently" were rewritten as what is measured.
- Thresholds: `thresholds.yaml` has not changed since it was frozen on 2026-11-30.

*Readers' findings I checked and did not act on.* "At 3%, 2" directions within 5% of the Jacobian (Phase 3): the
table's rounded errors give 3 at "0.050" and the unrounded strict count is 2. The pilot replay's marker and
reader-weight rows: not in `summary.json`, but in the per-prompt files, from which they recompute (+24.8, 0.68).
M4 of D79: the reader is right that the prediction did not say which reading it meant; the row now says so and
the tally is unchanged.

*Not traced to a generated file,* left as written: in the Phase 1 note the swap ranges 0.30 to 0.60 against 0.32
to 0.60 and 0.31 to 0.66 against 0.70 to 0.73, the non-linear probe's 0.61 to 0.76 with its control of 0.09 to
0.11, the eigenvalues 0.46 and 0.66, and "0.09 to 0.60"; how "clearing" replaces content in two of its lines;
in the Phase 2 note the float32 side of the three-prompt check, 0.88 at position 27, 0.13 at position 26, the
return to the orbit "by about recurrence 100 / 24" with its 10.4%, and the split into three jobs; in the Phase 3
note the median 0.81 and the 5% to 9%; in the Phase 5 note the rule that skips leading punctuation. These were
computed from stored arrays when written; the audit did not recompute them.

*The running tally of predictions was mislabelled.* "Since 2026-12-03: 161 predictions, 126 held" (D132; 106 in
D120) counts from D85, the first entry of Phase 4. D81 to D84 carry the date 2026-12-03 and their 19
predictions, 9 held, are not in it. Over the whole project: 258 predictions, 196 held, 59 failed, 3 held in one
half (Phase 2: 22, with 16, 4 and 2; Phase 3: 56, with 45, 10 and 1; the toy checks of D81 to D84: 19, with 9
held; from D85 on: 161, with 126 held). By note: Phase 4, 62 of 75; Phase 5, 57 of 75; the two runs added to
Phase 3 on 2026-12-04, 7 of 11.

*Decisions recorded as Brian's without his words in the entry:* D6, D13, D20 to D24 (his words are quoted in
`plan_revision_proposal.md`: "go with your recommendations on all 5") and D74. Left as recorded.

*The correspondence document.* A private page he can edit from his phone, kept outside this repository (D134):
a short first message, a fuller one with the findings and eight questions, the questions with
why each is asked, what may be new to the lab, a list of things to settle before sending, and the run folder
behind every number. It holds nothing that is not in this repository. Nothing was sent. The draft note
`report/note.md` was brought up to date and not redrafted: it is now about 2,300 words, more than twice the two
pages the brief asks for, and whether to cut it or to redraft it as one page of findings is still his decision.

*What the audit changes in the picture:* one thing. An explicit hold does put a modulus at 1, so "content the
loop carries does not sit at an eigenvalue of 1" (Phase 1, Phase 3) is a statement about content carried through
a loop's ordinary layers. Everything else narrows wording or corrects a digit; no verdict changed.

*What I take from it for how I write the notes.* A sentence of the form "only with three" needs the other cells
of its table beside it. When a later run answers an open item, every place that calls it open has to change,
not only the list of open items. And a result scored in this log is not reported until it is in its note.

**D134. The correspondence drafts taken out of the repository and its history (Brian's decision; the extent is
mine).** 2026-12-05. With D133 I had committed the drafts as a file under `report/`, because Brian had said to
commit, and I told him they would become public when the repository does. Brian: "yes would you take the
correspondence.md out of the repo history please and the repo". Done the same day:

- The two commits that carried the file, the audit commit and a two-line follow-up to the file, both made that
  morning, were replaced by one commit without it, and `main` was pushed over them. No earlier commit changed.
  No run was made at either commit and no manifest, threshold file or note records their hashes.
- The file is gone from the working tree; the reflog entries for the two commits were deleted here and their
  objects pruned. The older unreachable history that this clone still holds was left as it was.
- The drafts are kept on the private page only. D133 and the README say so and name no file.
- What cannot be done from here: GitHub may keep replaced commits fetchable by their full hash until it
  collects garbage. The repository was private throughout. Whether that needs anything more before the
  repository is made public is Brian's decision.

For how I work: drafts of correspondence do not go into this repository.

**D135. A fresh repository, so that the two replaced commits are not on GitHub under this name (Brian's
decision).** 2026-12-05. After D134, GitHub still returned the two replaced commits to a request by their full
hash. I told Brian, with two ways to close it: a fresh repository, as in D75, or a request to GitHub Support.
Brian: "go with option 1, the fresh repo".

- The history as it stands after D134 was pushed to a new private GitHub repository under the old name: the 211
  commits of `main`, and the branch `first-light`. The repository it replaces was renamed and stays private,
  like the one of D75. It had no tags, issues, pull requests, releases, hooks or deploy keys to carry over.
- Checked on the new repository: neither replaced commit is found by its hash, the file is not on `main`, and
  no commit of either branch contains the drafts.
- Nothing in any commit changed. Every hash is what it was after D134.
- What a reader can check: the new repository shows every commit as pushed on this date. GitHub's own record of
  when the pushes from D75 to D134 arrived, which shows that the predictions of those entries were committed
  before their runs, is in the repository renamed today; the record for the commits before D75 is in the one
  renamed on 2026-12-02. Both are kept private. The commit dates in this history are the ones the machine wrote
  when each commit was made, as before.
- Neither renamed repository is to be made public or pushed to.

**D136. The repository is public (Brian's action).** 2026-12-05. Brian made `github.com/bshepp/loop-mem` public
and wrote: "OK ITS PUBLIC NOW". Checked without signing in: the repository and its README open; the file of
D134 and the two commits replaced there return "not found"; the two renamed repositories return "not found".
The draft note said the repository was private at the time of writing; that clause is taken out. A push to
`main` now publishes what it carries: until Brian says otherwise, I ask him before each push.
Asked the same day whether to go on pushing as before or to check with him each time, Brian: "push it and keep
pushing as before". So commits are pushed as before.

## 2026-12-26 — Dependabot alerts

**D137. Ten security alerts on the locked dependencies: two fixed, seven dismissed, one left open (Brian's
instruction; the sorting is mine).** 2026-12-26. Brian turned on Dependabot alerts for the repository and it
raised ten, all against `uv.lock`. I sorted them into what is easy and what needs effort; Brian: "Do the 'Easy
for me' (you claude) ones and setup a task to revisit the other issues". No run was made and no result changed.

| Alert | Package (locked) | Advisory | Severity | Fixed in | State after today |
|---|---|---|---|---|---|
| 5 | setuptools 81.0.0 | GHSA-h35f-9h28-mq5c | medium | 83.0.0 | fixed: 84.2.1 locked |
| 8 | setuptools 81.0.0 | GHSA-xmj3-9gf7-h52w | low | 84.1.0 | fixed: 84.2.1 locked |
| 1 | transformers 4.53.3 | GHSA-69w3-r845-3855 | medium | 5.0.0rc3 | dismissed (tolerable risk) |
| 2 | transformers 4.53.3 | GHSA-29pf-2h5f-8g72 | high | 5.3.0 | dismissed (tolerable risk) |
| 3 | transformers 4.53.3 | GHSA-fgcw-684q-jj6r | high | 5.5.0 | dismissed (tolerable risk) |
| 6 | transformers 4.53.3 | GHSA-xrqw-3rrv-vx5w | high | 5.10.0 | dismissed (tolerable risk) |
| 7 | transformers 4.53.3 | GHSA-x9r9-c232-4q39 | high | none listed (4.49.0 to 5.8.1 affected) | dismissed (tolerable risk) |
| 9 | transformers 4.53.3 and 5.24.1 | GHSA-p9cj-vqc4-6qf6 | high | 5.25.0 | dismissed (tolerable risk) |
| 4 | torch 2.11.0+cu128 | GHSA-rrmf-rvhw-rf47 | low | 2.13.0 | dismissed (tolerable risk) |
| 10 | pillow 13.0.0 | GHSA-rr9w-vmjp-9cg9 | medium | no fixed release yet | open |

What was done:

- **setuptools.** torch 2.11 declares `setuptools<82`, which held the lock at 81.0.0. `pyproject.toml` now
  overrides that (`[tool.uv] override-dependencies = ["setuptools>=84.1.0"]`) and the lock has 84.2.1; nothing
  else in the lock moved. Nothing in `src`, `cloud` or `tests` uses `torch.compile`, `torch.utils.cpp_extension`,
  `pkg_resources` or `distutils`, the places where torch leans on setuptools. Both environments were synced and
  the tests run before and after: `.venv` 288 passed, 24 skipped both times; `.venv-inkling` 374 passed, 4
  skipped after. Before, it was 373 passed and one failure of my own making: I started that run as `pytest`, not
  `python -m pytest`, and `tests/test_inkling_chat_hold.py::test_the_run_from_a_config` imports from the `tests`
  package, which only the second form puts on the path. Run by itself the right way on the old setuptools, it
  passed. Take the override out when a later torch drops the cap.
- **Dismissals.** Alerts 1, 2, 3, 6, 7, 9 and 4 were dismissed on GitHub as tolerable risk, each with a comment
  that points here.
- **Left open.** Alert 10 has nothing to upgrade to. It is left open, not dismissed, so that it stays in view
  and closes by itself when the lock is bumped.

Why the dismissed ones are tolerable here. Every transformers advisory needs one of: a model repository or
checkpoint file made by an attacker, the `transformers serve` command, the `Trainer` class, or the LightGlue
loader. This code loads only the official checkpoints at the pinned revisions of `verification.md`, Huginn's from
a local directory with `local_files_only=True`, and uses none of the three. The Huginn snapshot in the local
cache has neither the `_attn_implementation_internal` field (alert 2) nor a `custom_generate` directory (alert 7).
Alert 1 also needs a torch older than 2.6. The torch advisory is memory corruption in `torch.jit.script` on
crafted input; the only calls are PyTorch's own, inside `torch.func`. Pillow's is a crash in `ImageMath`, which
arrives with matplotlib and is never called.

That argument covers this repository's own use. It does not cover someone who takes the environment and loads
other people's model repositories with it; the README now says so.

What clearing the rest would take (not started; ask Brian before any of it):

- **Pillow (alert 10): small, when a fixed release exists.** `uv lock --upgrade-package pillow`, sync both
  environments, run the tests. No result depends on Pillow.
- **torch (alert 4): real work.** 2.11.0 is the newest torch on the cu128 index. 2.13.0 and later are on cu130
  and cu132 only, so the fix is a different CUDA build under every recorded result: both environments
  reinstalled, a workstation driver and a cloud image that support it, and the reference-logits checks rerun to
  show the numbers did not move (the stock-logits check of D15 is a cloud job, so it costs money).
- **transformers (alerts 1, 2, 3, 6, 7, 9): real work, and all six stay until both halves are done.** Huginn's
  remote code targets transformers 4.44 to 4.53 (`architecture_huginn.md`), so either it is ported to 5.x as a
  reviewed local copy or the `huginn` group leaves the lockfile, which gives up reproducing the Huginn results
  from this repository. And the `inkling` pin moves from 5.24.1 to 5.25.0 or later, with the Inkling loader and
  logits re-verified. Moving the `inkling` pin alone closes nothing, because alert 9 also applies to 4.53.3.

Where the reminder lives: this entry, a comment above the dependency groups in `pyproject.toml`, a section of
the README, and two entries in Brian's task list (ids `7b42`, look 2027-03-26, torch and transformers; `d10e`,
look 2027-01-15, Pillow). Automatic security-fix pull requests are off for the repository and there is no
`dependabot.yml`; leave it so, since a bot's pull request against these pins would be wrong by construction.

## 2026-12-30 — The note cut to two pages

**D138. The draft note cut to two pages (Brian's instruction; what was cut is mine).** 2026-12-30. Brian: "cut
the note to two pages". `report/note.md` went from 2,289 words to 1,036 (`wc -w`, markup included). Nothing was
run and no number is new.

What it keeps: the five items of section 9 of the brief (both figures, the table of the five predictions, the
statement of what is in distribution and what is extrapolation, methods with the Huginn replication), the three
findings of its title, the chat-format answer test, and the fine-tune with a randomised count in one paragraph.

What was cut, all of it still in the phase notes:

- Stability: the table of trajectory classes, the losses with 3 to 6 passes on 220 prompts, the twin runs beyond
  one sentence, the forced and the periodic routing, the comparison of bfloat16 with float32.
- The counter: the run that holds it from pass 4 to 12, the reply lengths, and the edit that takes the direct
  answer away at three passes (80% to 28%).
- Memory: in the table, the bridge entity's subspace (1.3%), the 17% for the depth-wise input and the counter's
  own directions; under it, the evidence that the leading directions carry content (1.2 times what was removed,
  against 0.01) and the effect per unit of change.
- Induced: the table of losses by arm, the arm with 1 to 12 passes, the 750-step arms, the register and the
  carry, the toys, the second seed's answer shares, and the cost on kinds of prompt never trained on.
- Methods and limits: the description of the two answer tests, the number of controls, the count of 42 of 52
  predictions, the perturbation size of the twin runs, the kinds of prompt the fine-tune saw, and that
  statements about expert choices are about the float32 run.

Worded differently from the long draft, and checked against the phase notes: the twin runs ("on some prompts":
the Phase 4 note has them together on 74 of Inkling's 140); the fine-tuned model's direct answers, given for
the first seed and labelled so (the correction of 2026-12-05 in the Phase 5 note); the Huginn rate ("0.08% of
tokens that do not settle (published: 0.05 to 0.14%)").

How "two pages" was checked: the note was rendered to a PDF on US Letter in 10.5pt Times with 1in margins. It
fills two pages with Figure 1 set 3.6in wide beside the text of section 1 and Figure 2 4.4in wide. With both
figures centred in the column it does not: at 10pt with 0.9in margins it runs half an inch onto a third page.
The PDF and the script that made it (python-markdown and headless Edge, outside the locked environment) are
not in the repository.

Also done:

- The README says the note is cut, in both places that gave its length. The longer draft is the version of the
  file at commit `b575ec9`.
- One number corrected in the README, found while checking the note against the Phase 5 table: "0.11 above it
  at 24, in two seeds" holds for the first seed (2.592 against 2.485); the second is 0.10 (2.566 against 2.462).
- The copy for reading on a phone (D100) was rebuilt from the cut note.
- Brian's task-list entry `25c3` now names what is left.

Still Brian's: to edit the note, and to send it or not. Nothing was sent.

## 2027-01-01 — After the brief

**D139. A plan for what follows the brief, approved, with a cap of $58 for its first tranche (Brian's
decisions; the plan is mine).** 2027-01-01. All six phases of the brief are done. Brian, on 2026-12-31: "I am
of a split mind. I want to both continue evaluating this model and not just along these lines and I want to
continue persuing loop models, and loop models developing memory." I asked what the other lines were; he asked
for a plan that covers both. The plan is `NOTES/plan_after_brief_proposal.md`. The brief stays as written and
its ground rules govern the new work.

What is mine in it, and so to check:

- The two wants are run from one measure that both lack: how many steps of a question a model takes at once,
  by pass count (Step 2, a wider answer test).
- The second line of evaluation is what the loop keeps off the page (Line A). Brian had not named one. I chose
  it because the chat-format test already put the two wants in one place (the middle step of a two-hop question
  is written with one or two passes and not with three), and because interventions on the state add something
  there that behavioural tests cannot. The others I considered are listed in the plan.
- Memory (Line B) starts with the research model, which Phase 3 never put through the memory tests, before
  any new fine-tune.
- The order: a prior-art refresh first, at no cost, because the survey is five weeks old and the brief says to
  adjust the plan where someone has already run a step.
- The cost estimates, from the job log: tranche 1 about $55, tranche 2 about $90, tranche 3 $0 to $30.

Brian's answers to the three decisions I put to him: "Yes that sounds right. 2. make the budget $58. Any
objection to the plan goinginto the public repo?"

- Line A is the second line.
- The cap for tranche 1 is $58 on Hugging Face Jobs. It is a new cap: the $25.18 left of the $100 of D105 is
  not added to it. Tranches 2 and 3 are not approved; each needs its own go, and tranche 2 is fine-tuning,
  which the brief makes a separate ASK.
- On publishing the plan I had no objection, and said why: the results it builds on are public already, and a
  plan pushed before its runs is dated ahead of its results. I told him one thing it makes public: that the
  lab's statement on monitorability will be tested, while the note for the lab has not been sent. The plan is
  committed with this entry.

Left out of the file on purpose: anything about the workstation's coming changes, which are Brian's and not
this project's to publish. `machine.md` will be brought up to date when a local run next needs it.

*Not started (added the same evening).* Brian, after the approval: "I dont want you to run any experiments
tonight. When you come to a natural stoppping point lets call it a night". Nothing of tranche 1 has been done:
no search, no question set, no config, no job. Spent of the $58: $0.00. The next session starts at Step 1 of
the plan, the prior-art refresh, then builds the answer test of Step 2, with its predictions written here
before any job is started.

What is open at the end of this session, each with an entry in Brian's task list:

| Entry | Look date | What |
|---|---|---|
| `370b` (waiting) | 2027-01-04 | Brian reads the two-page note, edits it, and sends it or not. Replaces `25c3`, whose text still described the long draft |
| `b39c` (todo) | 2027-01-02 | start tranche 1 |
| `1d6f` (todo) | 2027-01-11 | rebuild the two local environments after the workstation's change of system, before any local run |
| `d10e` (todo) | 2027-01-15 | Pillow, once a patched release exists (D137; none on 2026-12-30: PyPI's newest was still 13.0.0) |
| `7b42` (todo) | 2027-03-26 | torch and transformers off their pins, or not (D137); the plan puts this after its runs |
