# Compute estimate per phase, and the log of what was spent

## Spent to 2026-12-05

| Period | Limit Brian set | Spent |
|---|---|---|
| 2026-11-29 to the night of 2026-12-02 (Phases 0 to 3) | $50 (2026-11-29) | about $42.62 |
| 2026-12-03, daytime (Phase 4) | $32 of credit, until 21:00 | about $10.81 |
| From the evening of 2026-12-03 (Phase 5 on Inkling, side quests, the checks and the chat-format tests) | $100 (2026-12-03) | about $74.82 |
| All | | about $128.25 |
| From 2027-01-01 (tranche 1 of the plan after the brief; `decisions.md`, D139) | $58 (2027-01-01), a new cap: the rest of the $100 is not added to it | $0.00 |

Every job is in the tables further down, with its minutes and cost; the arithmetic was rechecked on 2026-12-05
(`decisions.md`, D133) and every subtotal follows from its rows. Costs are minutes on the job's clock times the
hourly price, so a row can differ by a few cents from its rounded minutes. Nothing is running.

## The estimates of 2026-11-25

Written 2026-11-25 and kept as written: lines about downloads, or that say nothing is launched, describe that
date. **Every number in this part is an estimate from parameter counts and list prices, not a measurement.**
Throughput in particular is a guess until the first timed run; treat costs as right to within a factor of about three.
Prices and quotas are in `machine.md`.

## Sizing facts the estimates rest on

- **Inkling 2 Mini / research model, stock transformers:** about 53 GB in bf16, 106 GB in float32. One forward at three
  passes touches about 5.4B weights per token (≈ 11 GFLOP per token); each extra pass adds about 1.0B (≈ 2 GFLOP).
- **Same, with a lazy packed-expert loader (not built):** about 20 GB resident, exact float32 expert weights, extra
  de-quantisation cost per forward.
- **Huginn:** 14.6 GB float32; about 3.2 GFLOP per token per recurrence. A recurrence is deterministic given the initial
  state, so one 512-step trajectory yields every shorter step count for free; the sweep costs 512 steps, not 1,020.
- **A Jacobian-vector product** through one pass costs roughly three forward passes of that pass. A leading-eigenvalue
  Arnoldi run needs a few hundred of them per operating point.

## Which hardware fits which job

| Job | Minimum that works | Comfortable |
|---|---|---|
| Inkling, stock transformers, bf16 | A100 80 GB (HF `a100-large`, $2.50/h) | RTX PRO 6000 96 GB (HF, $2.75/h) |
| Inkling, float32 Jacobian products, stock | H200 141 GB (HF `h200`, $5.00/h) | same |
| Inkling, lazy loader | L40S 48 GB (HF `l40sx1` $1.80/h; AWS g6e.xlarge $1.86/h, spot ≈ $1.5–1.7) | same |
| Huginn, full sweep and spectra | A10G 24 GB (HF `a10g-small` $1.00/h; AWS g5.2xlarge spot ≈ $0.85–1.00) | L40S |
| Toy model | local GTX 1650 SUPER | any small GPU |

With today's AWS quota (8 G-family vCPUs, no P family) a single L40S is the largest AWS option, which fits Inkling only
with the lazy loader or with a few layers offloaded to CPU. Hugging Face Jobs has single-GPU flavors that fit the stock
bf16 model outright, with no quota request.

## Per phase

| Phase | Work | Where | GPU-hours (est.) | Cost at list price (est.) |
|---|---|---|---|---|
| 0 | Inventory, verification, code reading, hooks | Local | 0 | $0 |
| 0, exit criterion "both models load and generate" | One short Inkling load-and-generate smoke test | Cloud (or local lazy loader) | < 0.5 | about $1–2 |
| 1 | Toy model: 3 tasks × 3 variants × seeds, probes, spectra, thresholds | Local GPU, unattended | 0 cloud; 1–2 days wall-clock locally | $0 (or about $20 on a rented A10G to finish in an afternoon) |
| 2 | Huginn: 512-step trajectories over the prompt set, perturbation ratios, spectra at several depths; optional intermediate checkpoints | A10G-class GPU; small subsets on local CPU | 10–20 (+5 per extra checkpoint) | $10–25 |
| 3 | Inkling as shipped: capture ≥ 200k token positions, probes, routing, Jacobian spectra, subspace interventions with matched controls, positions, content probes, dense baseline | 80–96 GB GPU (stock) or 48 GB (lazy loader) | 20–40 | $40–110; budget twice that for development time with the GPU attached |
| 4 | Pass-count sweep 1–32 on the research model (and Inkling), metrics and classification | Same as Phase 3 | 10–20 | $20–55 |
| 5 | Toy first (local). LoRA on Inkling's core with a register hook | H200-class | 20–40 if it goes ahead | $100–200 — gated by its own ASK |

Through Phase 4: roughly **$70–200 of GPU time at list price if everything ran once**, and realistically **$150–400**
allowing for reruns and interactive development. Storage and transfer are small: checkpoints total about 55 GB; captured
states at 200k positions × 3 passes × 2 block states × 2304 floats in float32 are about 11 GB if every position is kept
in full, which is why the brief's "subsample plus running statistics" approach is the plan.

## Downloads

| Artifact | Size | Status |
|---|---|---|
| Huginn-0125 | 14.6 GB | downloading to the Hugging Face cache on C: (started 2026-11-25) |
| Inkling 2 Mini | 18.8 GiB (≈ 20.2 GB) | not downloaded |
| TML-d24-varloop-research | 18.8 GiB (≈ 20.2 GB) | not downloaded |

No single artifact is over the brief's 30 GB threshold; together they are about 55 GB. Models used on cloud machines are
pulled there directly from the Hub and never pass through the workstation.

## Update 2026-11-25: measured on the workstation

The low-memory loader exists and has been run on the real Inkling 2 Mini (decision D15):

| Quantity | Measured |
|---|---|
| Elements held in memory | 1.61B (instead of 26.4B) |
| Process working set | about 9 GB |
| Load time | 5-6 s (after a one-off 3.2 GB expert-free copy, 6 s to write) |
| One 3-pass forward on CPU | 18-45 s for 5-28 tokens |
| Generation on CPU | about 11 s per token |

What this changes: load-and-generate, hook development and small exact checks no longer need cloud time, and a
24-48 GB GPU becomes sufficient once expert decoding is moved onto the GPU (not done; decoding currently runs on
CPU and dominates the time). What it does not change: Phase 3's 200k-position capture and its intervention sweeps
are thousands of forwards and are not practical at 20-45 s each. Those still want a GPU holding the dense model,
so the recommendation below stands.

## The open question (hardware ASK, part 2)

Which GPU budget should the plan assume? Two concrete options:

1. **Hugging Face Jobs, pay per minute.** No quota work, fits the stock model, results the same day. A cap of about
   **$50** covers the Inkling smoke test, Phase 2 and a first pass over Phase 3's capture, probe and intervention steps;
   about **$250** covers Phases 2–4 with reruns.
2. **AWS within the existing quota** (one L40S). Needs the lazy loader first; cheaper per hour on spot, more engineering
   and more idle risk.

Until a cap is set, nothing is launched.

## Update 2026-11-29: budget set

Brian set a cap of **$50 on Hugging Face Jobs** (`decisions.md`, D22). The research model is being downloaded to the
workstation (D23); Huginn and Inkling 2 Mini are already there.

### Spend log

| Date | Job | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| 2026-11-29 | `6b0cf68854072e8b7171bdb8`: stock transformers, float32, six first-light prompts, for comparison with the low-memory loader (`cloud/inkling_stock_logits.py`) | cpu-performance (32 vCPU, 256 GB), $1.90/h | about 3 (script ran 135 s) | about $0.10 (from job timestamps, not from a bill) | about $0.10 of $50 |
| 2026-11-29 | `6b0cff3b54072e8b7171c98e`: stock transformers, bf16, one GPU, same six prompts, plus forward throughput (`cloud/inkling_stock_logits_gpu.py`) | a100-large (A100 80 GB), $2.50/h | about 4.5 (script ran 235 s) | about $0.19 (from job timestamps) | about $0.29 of $50 |
| 2026-12-01 | `6b0e7c9b6c5d61fff192e6c1`: first attempt at the Huginn short run; failed in under a minute fetching the code archive (Hugging Face client 2.5.0, see below) | a10g-small, $1.00/h | under 1 | about $0.02 | about $0.31 |
| 2026-12-01 | `6b0e7cf954072e8b71745413`, `6b0e7d126c5d61fff192e6d5`: two diagnostic jobs for that failure | cpu-basic, $0.01/h | about 1 each | under $0.01 | about $0.31 |
| 2026-12-01 | `6b0e7d3354072e8b71745424`: Huginn short run, 14 prompts of the pilot, float32 (`configs/phase2_huginn_gpu_smoke.yaml`) | a10g-small, $1.00/h | about 18 (script and set-up ran 1,064 s) | about $0.30 | about $0.61 |
| 2026-12-01 | `6b0e7f6554072e8b7174559e`, `6b0e804854072e8b717455f5`: two attempts at the Inkling pilot that failed at the start (the wrapper called `nvidia-smi` on a CPU machine; the runner's stock loader used a class that does not map the checkpoint's config) | cpu-performance, $1.90/h | about 1.5 each | about $0.05 each | about $0.71 |

Jobs started on 2026-12-01 and not finished when this was written are listed under "Update 2026-12-01" below;
their rows are added here when they end.

### What the first job measured (2026-11-29)

Stock transformers, float32, on `cpu-performance`: snapshot download 17 s, load (de-quantising every expert) 70 s,
peak memory 124 GB, 2-7 s per three-pass forward on 5-28 tokens with 16 threads. So the exact float32 model can be run
for $1.90/h without a GPU; a forward-only capture of 200k token positions would take on the order of 14 hours
(about $26) there, which a GPU should beat. The comparison itself is in `verification.md`.

### What the second job measured (2026-11-29)

Stock transformers in bf16 on one A100: load 147 s (109 s de-quantising on CPU, 38 s moving to the GPU), 52 GB
allocated, 62 GB peak. Forward only, three passes, no cache: 172 tokens/s at batch 1 x 64, 1,231 at 8 x 64, 3,428 at
8 x 256, 4,134 at 32 x 128. A forward-only pass over 200k token positions is therefore about a minute of GPU time;
Phase 3's capture cost will be set by loading, hooks and storage, not by the forward pass.

Against the float32 reference the bf16 run keeps the top-1 token on all six prompts, but individual logits move by up
to 0.6 (standard deviation 0.06-0.15 over the 50 largest) and the ten largest are in a different order on four of six
prompts (`verification.md`). That is far above float32 round-off (8e-6), so bf16 is a different numerical function at
the scale some of this project's measurements work at.

## Update 2026-12-01: runs on Hugging Face Jobs

Brian's answer on 2026-11-30 (`decisions.md`, D58): the rest of Phase 2 and Phase 3 run on Hugging Face Jobs, under
the same $50 cap.

### How a run gets there

A job runs one commit. `cloud/push_code.py` uploads an archive of HEAD to the private dataset repo
`bshepp/loop-mem-runs` (`code/<commit>.tar.gz`); `cloud/job.py` fetches it, checks its hash, installs the locked
environment (`uv sync --frozen`, the versions in `uv.lock`), fetches the model at its pinned revision, copies back
what an earlier job of the same run left, starts the run script, and uploads new and changed output files every
few minutes and at the end (`runs/<run_id>/`). `cloud/pull_run.py` copies a run's outputs into its output directory
here. A job that reaches its time limit is killed; starting the same command again continues it.

Two things learned on the first day:

- Version 2.5.0 of the Hugging Face client cannot download a large file from a private repo from inside a job:
  the redirect it is given there has no `X-Repo-Commit` header and it refuses the answer. Version 1.12.0 works.
  `cloud/job.py` pins it.
- Huginn's float32 weights take 14.1 GB on the GPU (not the 5.7 GB an earlier note of mine assumed), and a prompt
  needs about 0.07 GB per token on top, so prompts longer than about 130 tokens do not fit an A10G (23 GB). The
  full run uses an L40S (48 GB).

### What the Huginn short run measured (A10G, float32)

Set-up: 39 s to install the environment, 97 s to fetch the model (15.6 GB), 19 s to load it. Per prompt of 9 to
48 tokens: 23 to 32 s for two trajectories of 512 recurrences with their statistics, decodes and the perturbation
table; 50 to 160 s more where Jacobian eigenvalues are computed (10 to 13 s per Arnoldi run on one position, 43 to
64 s on the full sequence of a 13-token prompt). The workstation's CPU took 2,429 s for the first prompt; the A10G
161 s. Against the workstation pilot on the same 14 prompts: the same class at every window and position, steps
equal to 0.1% where they are above 1e-3, leading eigenvalues equal to 1e-6
(`results/phase2/gpu_smoke_v1/compare_local_v1.md`).

### Started 2026-12-01, cost limits by time limit

| Job | What | Flavor | Time limit | Most it can cost |
|---|---|---|---|---|
| `6b0e806754072e8b7174560f` | Huginn, full prompt set, float32 (`configs/phase2_huginn_gpu.yaml`) | l40sx1, $1.80/h | 4 h | $7.20 |
| `6b0e821054072e8b71745734` | Huginn, 210 prompts in bf16, trajectories only (`configs/phase2_huginn_gpu_bf16.yaml`) | a10g-small, $1.00/h | 90 min | $1.50 |
| `6b0e80eb54072e8b71745647` | Inkling pilot, float32, stock loader (`configs/phase3_inkling_cloud_cpu.yaml`) | cpu-performance, $1.90/h | 3 h | $5.70 |

If all three ran to their limits the total would be about $15.10 of the $50.

The L40S was not available at once: the full run waited 12 minutes for it (waiting is not billed). The bf16 run
was first queued for an L40S as well (`6b0e811754072e8b71745672`), cancelled after 4 minutes in the queue and
started on an A10G, where the model takes 7.6 GB in bf16. Whether its longest prompts fit there is seen when the
run ends: a prompt that does not is set aside and named in the log.

### Later on 2026-12-01

Finished or stopped (costs from the jobs' own run times, not from a bill):

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b0e821054072e8b71745734` | Huginn in bf16: all 210 prompts, none too long for the GPU | a10g-small, $1.00/h | 36 | about $0.60 | about $1.31 |
| `6b0e80eb54072e8b71745647` | Inkling pilot in float32: all 42 prompts | cpu-performance, $1.90/h | 54 | about $1.70 | about $3.01 |
| `6b0e806754072e8b7174560f` | Huginn full set, first job: cancelled by me at 09:01 UTC with 59 prompts uploaded, to restart with the twin in the same batch (`decisions.md`, D61) | l40sx1, $1.80/h | 42 | about $1.26 | about $4.27 |

Measured on the cloud CPU machine (Inkling, stock loader, float32, 32 threads): load 74 s; the mean messages over
21 prompts 111 s (13 minutes on the workstation); a prompt with the necessity and position tests 150 to 350 s; a
prompt that is only captured 8 to 15 s.

Measured on the L40S (Huginn, float32): 16 to 18 s for a prompt of 13 to 58 tokens with the twin as its own run,
10 to 16 s with the twin in the same batch, 22 to 26 s at 80 to 120 tokens.

Running:

| Job | What | Flavor | Time limit | Most it can cost |
|---|---|---|---|---|
| `6b0e8d046c5d61fff192f0ab` | Huginn full set, restarted (`configs/phase2_huginn_gpu.yaml`) | l40sx1, $1.80/h | 5 h | $9.00 |
| `6b0e8e8d6c5d61fff192f1c5` | Inkling pass-counter pilot (`configs/phase3_counter_cloud_cpu.yaml`) | cpu-performance, $1.90/h | 2 h | $3.80 |
| `6b0e8e8e54072e8b71746220` | Inkling capture for the content probes, 942 prompts (`configs/phase3_inkling_content_cloud_cpu.yaml`) | cpu-performance, $1.90/h | 3 h | $5.70 |

If all three ran to their limits the total would be about $22.80 of the $50.

### 2026-12-01, 09:40 UTC

Finished: `6b0e8e8d6c5d61fff192f1c5`, the Inkling pass-counter pilot (7 prompts replayed), cpu-performance, 23
minutes, about $0.74. Running total about $5.01.

Started, each on cpu-performance at $1.90/h:

| Job | What | Time limit | Most it can cost |
|---|---|---|---|
| `6b0e947b6c5d61fff192f6b6` | Inkling subspace tests, 5 candidates on 3 held-out prompts (`configs/phase3_subspaces_cloud_cpu.yaml`) | 3 h | $5.70 |
| `6b0e954754072e8b71746815` | Inkling Jacobian spectra, 3 prompts of at most 16 tokens (`configs/phase3_jacobian_cloud_cpu.yaml`) | 150 min | $4.75 |

With the Huginn full run ($9.00 at most) and the content capture ($5.70 at most) still going, the total if every
running job reached its limit would be about $30.16 of the $50. The content capture is going at about 7 s a prompt,
which puts it near $3.50.

Finished at 10:23 UTC: `6b0e947b6c5d61fff192f6b6`, the Inkling subspace tests (3 prompts, 5 candidates, 20 controls
each), cpu-performance, 49 minutes, about $1.56. Running total about $6.57.

Finished at 10:56 UTC: `6b0e8e8e54072e8b71746220`, the Inkling capture for the content probes (all 942 prompts),
cpu-performance, 108 minutes, about $3.41. Running total about $9.98. Started at 10:57 UTC:
`6b0ea80f6c5d61fff1930833`, the transplant pilot (`configs/phase3_transplant_cloud_cpu.yaml`), cpu-performance,
limit 2 h ($3.80 at most).

Finished at 11:34 UTC: `6b0ea80f6c5d61fff1930833`, the Inkling transplant pilot (two values, 6 receivers each),
cpu-performance, 37 minutes, about $1.17. Running total about $11.15.

Finished at 11:43 UTC: `6b0e954754072e8b71746815`, the Inkling Jacobian pilot (all 3 prompts: 37, 49 and 37
minutes), cpu-performance, 126 minutes, about $3.98. Running total about $15.13. Only the Huginn full run is still
going ($9.00 at most).

### 2026-12-01, 14:45 UTC

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b0e8d046c5d61fff192f0ab` | Huginn full set, restarted: ended at its 5-hour limit with 1,712 of 1,827 prompts, all uploaded | l40sx1 | 300 | $9.00 | about $24.13 |
| `6b0ed5166c5d61fff1933350` | The same run resumed from its uploaded records: the last 115 prompts, then done | l40sx1 | 19 | about $0.58 | about $24.71 |
| `6b0ed6f86c5d61fff1933695` | Huginn from several initial states (`configs/phase2_huginn_seeds.yaml`): waited 16 minutes for an L40S and was cancelled before it started | l40sx1 | 0 | $0.00 | about $24.71 |

Running: `6b0edabc54072e8b7174b576`, the same run from several initial states on an a10g-small ($1.00/h), limit
150 minutes ($2.50 at most). The runner keeps only the last two states of a run, so the 23 GB of an A10G are
enough. It took 150 s for the prompt with 32 starts and takes 6 to 11 s for a prompt with 4, which puts the 351
prompts near one hour.

Measured on the full run (L40S, float32, twin in the same batch): the two jobs above ran 1,767 prompts in 5.3
hours, about 11 s a prompt including job start-up, the decodes and the extra sections; peak GPU memory 27.7 GB;
no prompt left out for memory. (The other 60 prompts are from the first job, cancelled at 09:01 UTC.)

### 2026-12-01, 16:00 UTC

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b0edabc54072e8b7174b576` | Huginn from several initial states: all 351 prompts (1,432 starts), done | a10g-small | 76 | about $1.27 | about $25.98 |

Nothing is running. Measured: 11 s for a median prompt of 4 starts and 256 recurrences on an A10G in float32; a
prompt with two end states adds one to two minutes for its eigenvalues, line and mixed starts. An L40S waited 12
to 16 minutes in the queue twice today; the A10G for this job had the model loaded three minutes after the job
was created.

### 2026-12-01, 16:25 UTC

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b0ef21f6c5d61fff1936fcb` | Inkling capture, check run: the CPU pilot's 42 prompts in float32 on a GPU (`configs/phase3_inkling_gpu_smoke.yaml`), done | h200 | 6 | about $0.48 | about $26.46 |

Running since 16:23 UTC: `6b0ef46b6c5d61fff193759c`, the full Inkling capture (`configs/phase3_inkling_gpu.yaml`,
2,467 prompts, 347,329 tokens) on one H200 ($5.00/h), limit 100 minutes ($8.33 at most).

Measured on the H200 (stock transformers, float32): the job starts within seconds; environment 39 s, model files
66 s, load and move to the GPU 110 s. The 42 pilot prompts took 147 s against 49 minutes on `cpu-performance`:
0.7 s for a prompt of up to 48 tokens with the capture alone, 3 to 4 s with the necessity, routing and depth
tests, 8 to 15 s with the position tests as well (126 edited runs).

### 2026-12-01, 17:05 UTC

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b0ef57e6c5d61fff193782c` | Inkling Jacobian spectra, 3 prompts, 50 Arnoldi vectors and 12 restarts (`configs/phase3_jacobian_gpu.yaml`): all 12 runs converged | h200 | 34 | about $2.85 | about $29.31 |

Still running: the full capture (`6b0ef46b6c5d61fff193759c`, limit 100 minutes). Started next: the one-position
spectra at every position of one prompt (`configs/phase3_jacobian_positions_gpu.yaml`), limit 40 minutes ($3.33
at most).

Measured: a prompt's four spectra with singular values and the mode-wise check took 9 to 12 minutes on the H200
(37 to 49 minutes on the CPU machine with a sixth of the Arnoldi budget); one Arnoldi run with its singular
values 1.4 to 2.9 minutes.

### 2026-12-01, 17:22 UTC

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b0ef46b6c5d61fff193759c` | Inkling full capture: all 2,467 prompts of prompt set version 2 (347,329 tokens), with the necessity, routing and depth tests on 220 and the position tests on 55; done | h200 | 58 | about $4.85 | about $34.16 |

Running since 17:15 UTC: `6b0f00926c5d61fff1938cf7`, one-position spectra at every position of one prompt
(`configs/phase3_jacobian_positions_gpu.yaml`), h200, limit 40 minutes ($3.33 at most).

Measured: the capture alone takes about 1 s for a short prompt and the whole prompt set under an hour. With
every test, a 436-token prompt took 21 s and a 726-token one 39 s. No prompt ran out of GPU memory.

### 2026-12-01, 17:45 UTC

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b0f00926c5d61fff1938cf7` | Inkling one-position spectra at every position of one prompt (`configs/phase3_jacobian_positions_gpu.yaml`): 14 Arnoldi runs, all converged | h200 | 27 | about $2.22 | about $36.38 |

Nothing is running. About $13.60 of the $50 cap is left. Measured: a one-position Arnoldi run with a cut-down
singular-value step took 1.0 to 1.6 minutes.

The full capture's per-position arrays (2.9 GB) are on the workstation under `results/phase3/gpu_v1/raw/` (not
in git) and in the runs repository. The workstation's F: drive had 37 GB free before they were pulled.

### 2026-12-01, 17:58 UTC

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b0f08c754072e8b71751eb0` | Inkling at four passes (extrapolation), 220 prompts, capture only (`configs/phase3_inkling_gpu_pass4.yaml`), done | h200 | 7 | about $0.56 | about $36.94 |

Nothing is running. About $13.06 of the $50 cap is left.

### 2026-12-03, 00:10 UTC

Brian approved spending the remainder on the subspace tests of the Jacobian directions (`decisions.md`, D76).

| Job | What happened | Flavor | Minutes | Cost | Running total |
|---|---|---|---|---|---|
| `6b10a9fa219d723235d53864` | Inkling whole-sequence spectra with eigenvectors, eight prompts (`configs/phase3_jacobian_whole_gpu.yaml`): 16 Arnoldi runs, all converged | h200 | 35 | about $2.91 | about $39.85 |
| `6b10b2872568543f63de2bfa` | Inkling subspace tests on the GPU (`configs/phase3_subspaces_gpu.yaml`): 86 direction sets where found, 12 candidates on 42 held-out prompts, 20 controls each | h200 | 19 | about $1.56 | about $41.41 |
| `6b10b927219d723235d56012` | The same with every control's edit rescaled to the size of its candidate's (`configs/phase3_subspaces_matched_gpu.yaml`), done | h200 | 15 | about $1.21 | about $42.62 |

Nothing is running. About $7.38 of the $50 cap is left, and it is left unspent: the test Brian approved is done (`decisions.md`, D80).

### 2026-12-03, later

Brian: "the cap is $30". $42.62 was spent by then, so this is a new allowance, read as $30 from here (a total of
$72.62) until he says whether he meant $30 on top of the $50 (`decisions.md`, D81). The three toy checks that
followed ran on the workstation and cost nothing. No job was started.

## After the cap: what costs nothing, and what the rest would cost (2026-12-03)

Brian asked for both lists on 2026-12-02. Nothing below is approved or started. The estimates are mine; none has
been run, and I expect them to be right within a factor of two.

### What costs nothing

From what is already on disk, on the workstation's CPU, no model loaded:

- **Routing at full size.** The experts chosen at every position, layer and pass of all 2,467 prompts are stored.
  Switch rates by layer, by token type and by position in the prompt have only been reported pooled.
- **The pass counter's probe at full size.** The stored states are 2,467 prompts (one position in ten); the
  pilot's probe was fitted on 29. Only the probe: the replay needs the model.
- **Where a fourth pass hurts.** Loss and entropy per position are stored for the four-pass run (220 prompts).
  By category and token type this has not been looked at.
- **A linear map fitted to the stored states** from pass to pass (about 31,000 positions, 4,608 dimensions, so
  with regularisation), and its spectrum next to the local Jacobians: how much of a pass is one linear map for
  all positions. Thin data for that many dimensions; a first look only.
- **Geometry from the checkpoint's small tensors** (reader queries, gate weights), read from the file without
  loading the model: how the reader directions, the gate directions, coordinate 2027 and the principal directions
  of the states lie to each other.
- **Intervals and breakdowns** for numbers the Phase 3 note gives pooled, and the figures of the deliverable.
- **Huginn:** the 1,827 per-prompt records of Phase 2 are on disk and the arrays are in the runs repository.

Toy models (the workstation's 4 GB GPU or its CPU):

- **Done 2026-12-03 (D82).** **The message-passing toys trained at a fixed pass count** (`*-msg-fixed-*`, already trained): one pass more
  than they were trained with, as on Inkling. Does a toy grow a marker of the last pass, and does an extra pass
  undo it? The toys trained with a sampled count are the comparison, as the research model is for Inkling.
- **Done 2026-12-03 (D82).** **The new "where found" test on a toy with a known latch.** What the test returns when a register exists is
  not yet known from ground truth.
- **Phase 5 on toys** (protected register, randomised count, explicit carry). The brief asks for the toys first;
  Phase 5 has its own ASK, but it costs nothing.
- **Done 2026-12-03 (D82): the table stands, and the frozen ratio never depended on the controls.** **The toys' scratch-subspace test again with controls matched within a pass** (added 2026-12-03). The test
  matched its controls on variance pooled over the passes, which on Inkling made the candidates' edits 1.4 to
  3.5 times as large as the controls' (`decisions.md`, D79). Whether the toys' verdicts, and the frozen
  `scratch_much_less_ratio` that was fitted on them, survive controls of the right size is not known.

Real models without spending:

- **Huginn on the workstation's CPU** in float32 fits in memory (14 GB) and is slow. The earlier local run was
  stopped for low memory, so only on Brian's word. On Hugging Face's `cpu-upgrade` machine (8 vCPU, 32 GB) the
  same costs $0.03 an hour: ten hours for $0.30.
- **Inkling on the workstation** through the on-demand loader runs one short prompt at a time and was stopped
  twice for memory. Not recommended.
- **Other small looped models** named in `prior_art.md` (Ouro, HRM, TRM) would be an addition to the brief's
  scope. I have not checked their sizes or licences.

Code and writing:

- The draft of the two-page deliverable from what exists.
- The remaining runners that assume the CPU (pass counter, content, transplant) moved to the GPU and batched as
  the subspace runner now is. Each later job gets cheaper.
- The repaired answer measure, as code. Scoring with it needs the model: only the first answer token's
  probability was stored.

### What the rest would cost

Prices: Hugging Face Jobs, from `hf jobs hardware` on 2026-12-02. One H200 is $5.00 an hour; it is the only
single GPU there that holds Inkling in float32 (106 GB). A job spends 3 to 4 minutes (about $0.30) before the
model is ready. Timings are from this project's own jobs: about 8 ms per layer applied to a prompt of average
length (a three-pass forward is 48 of them); one whole-sequence Arnoldi run 2 to 3 minutes.

| | Item | Basis | Estimate |
|---|---|---|---|
| 1 | **Phase 3 at full size on Inkling** | | **about $13** |
| 1a | pass counter: probe and replay on 220 prompts (pilot: 7) | about 15 minutes | $1.50 |
| 1b | transplant with the repaired answer measure, about 300 pairs, more positions | about 20 minutes | $2 |
| 1c | capture of every position of the 942 probing prompts; the probes are then fitted for nothing | about 10 minutes | $1.20 |
| 1d | plan section 4a, prediction 2: the marker coordinate set in what the output layers read | about 10 minutes | $1 |
| 1e | spectra on 20 more prompts, both operating points | 40 Arnoldi runs | $7.50 |
| 2 | **The research model as trained** (new ASK) | | **about $11, or $23 with the sweep on every prompt** |
| 2a | harness check, then the full capture with the necessity, routing and depth tests | as for Inkling: $0.48 + $4.85 | $5.50 |
| 2b | 1 to 32 passes on 220 prompts: one run to 32 gives every state on the way, read out at 12 counts | 462 layer applications a prompt | $1.50 ($13 on all 2,467 prompts) |
| 2c | spectra at six operating points along the way, 3 prompts | 18 Arnoldi runs | $4 |
| 3 | **Phase 4 on Inkling 2 Mini** (extrapolation; new ASK) | | **about $5.50, or $17** |
| 3a | 1 to 32 passes on 220 prompts | as 2b | $1.50 ($13 on all prompts) |
| 3b | spectra along the way | as 2c | $4 |
| 4 | **Huginn:** spectra at every position of about ten prompts; the optional GSM8k replication | L40S at $1.80 an hour; the full Phase 2 run was 5.3 hours | $8 to $15 |
| 5 | **Phase 5 on the real models** (its own ASK, and fine-tuning is an ASK) | not timed: no backward pass has been run on either model here | Huginn $20 to $90; Inkling with LoRA $75 to $150 or more |

- **Phases 3 and 4 complete, sweeps on 220 prompts:** about $30 more. With a third on top for reruns, a cap of
  about **$90** in all.
- **With the sweeps on every prompt:** about $53 more; a cap of about **$120**.
- **Phase 5 on the real models** is a different size: $100 to $250 more, and the estimate is weak. One timing job
  of ten minutes (about $1) would replace the guess.

Two ways to pay less, neither tried:

- The brief allows the forward pass in bf16 if the states are analysed in float32. In bf16 the model is 53 GB and
  fits an A100 at $2.50 an hour. I do not expect it to hold up: on Huginn the bf16 forward put a floor of 1.3%
  of the state's length under the step sizes (Phase 2), which is the size of the edits and of the linear region
  measured on Inkling. It has not been checked on Inkling (one comparison job, about $1.30), the A100 is
  slower, and the Jacobian products must stay in float32 in any case.
- Other providers list an H200 at about $3.30 to $5.30 an hour (third-party price trackers from October and
  November 2026, which disagree with each other). At most a third off, for a new job wrapper and a new approval.

### 2026-12-03, 17:00 UTC

Brian: "$32 is what's left in credits. That's the limit until about 9PM tonight." (`decisions.md`, D85). From
here the running total is counted against that $32.

| Job | What happened | Flavor | Minutes | Cost | Spent of the $32 |
|---|---|---|---|---|---|
| `6b119cce9a452457e185f180` | Inkling 2 Mini at six passes (extrapolation), 220 prompts, capture only (`configs/phase4_inkling_gpu_pass6.yaml`), done | h200 | 8 | about $0.69 | about $0.69 |
| `6b119e159a452457e185f3be` | The research model at six passes, 220 prompts, capture only (`configs/phase4_research_gpu_pass6.yaml`), done | h200 | 7 | about $0.62 | about $1.31 |
| `6b119ff8eac0109646ac6cda` | Inkling 2 Mini at nine passes (extrapolation), 220 prompts, capture only (`configs/phase4_inkling_gpu_pass9.yaml`), done | h200 | 11 | about $0.90 | about $2.21 |
| `6b11a0baeac0109646ac6e0e` | The research model at nine passes, 220 prompts, capture only (`configs/phase4_research_gpu_pass9.yaml`), done | h200 | 12 | about $0.96 | about $3.17 |
| `6b11a2d2eac0109646ac7026` | The hold test on Inkling 2 Mini: 35 held-out prompts, four edits, 20 controls each (`configs/phase4_reset_gpu.yaml`), done | h200 | 23 | about $1.92 | about $5.09 |
| `6b11a446eac0109646ac7163` | Inkling 2 Mini at 33 passes (extrapolation), 140 prompts, capture only (`configs/phase4_inkling_gpu_pass33.yaml`), done | h200 | 18 | about $1.49 | about $6.58 |
| `6b11a448eac0109646ac7165` | The research model at 33 passes, 140 prompts, capture only (`configs/phase4_research_gpu_pass33.yaml`), done | h200 | 17 | about $1.44 | about $8.02 |
| `6b11ababeac0109646ac7ae2` | Twin runs on Inkling 2 Mini: 140 prompts, 33 passes, twice (`configs/phase4_inkling_gpu_twin33.yaml`), done | h200 | 13 | about $1.12 | about $9.14 |
| `6b11abac9a452457e1860275` | Twin runs on the research model, the same (`configs/phase4_research_gpu_twin33.yaml`), done | h200 | 13 | about $1.05 | about $10.19 |
| `6b11ad69eac0109646ac7c36` | The counter held at every pass from 4 to 12 on Inkling 2 Mini: 35 prompts, 2 candidates, 3 controls each (`configs/phase4_hold_gpu.yaml`), done | h200 | 7.5 | about $0.62 | about $10.81 |

After 21:00 on 2026-12-03 (Brian's "Go ahead." to the timing run, D103; the $32 limit of D85 ended at 21:00):

| Job | What happened | Flavor | Minutes | Cost |
|---|---|---|---|---|
| `6b1254a69a452457e186c7a3` | Timing run for fine-tuning Inkling's loop block, first attempt (`configs/phase5_inkling_ft_timing.yaml` as of `ff76519`): out of GPU memory at the first training step (float32 weights 98 GiB, activations of the backward pass the rest of 140 GiB). The evaluation before training ran. | h200 | 2.5 | about $0.21 |
| `6b12561c9a452457e186cdef` | Timing run, second attempt, with gradient checkpointing (`configs/phase5_inkling_ft_timing.yaml`): 16 steps, 0.75 to 3.3 s a step, peak 106.7 GiB, done | h200 | 3 | about $0.25 |
| `6b1257d4eac0109646ad602f` | Fine-tune `ft16`: Inkling's loop block, 250 steps, passes drawn from 1 to 6 (`configs/phase5_inkling_ft16.yaml`), done | h200 | 30 | about $2.49 |
| `6b1257d5eac0109646ad6031` | Fine-tune `ft3`: the control at 3 passes (`configs/phase5_inkling_ft3.yaml`), done | h200 | 30 | about $2.49 |
| `6b1257d79a452457e186d112` | Fine-tune `ft112`: passes drawn from 1 to 12 (`configs/phase5_inkling_ft112.yaml`), done | h200 | 39 | about $3.23 |
| `6b1262189a452457e186e343` | Fine-tune `ft16`, seed 1 (`configs/phase5_inkling_ft16_seed1.yaml`), done | h200 | 31 | about $2.59 |
| `6b1262149a452457e186e338` | 33-pass capture of the model fine-tuned with 1 to 6 passes (`configs/phase5_inkling_ft16_pass33.yaml`), done | h200 | 17 | about $1.38 |
| `6b1262169a452457e186e33e` | 33-pass capture of the control (`configs/phase5_inkling_ft3_pass33.yaml`), done | h200 | 18 | about $1.49 |
| `6b126217eac0109646ad73ad` | 33-pass capture of the model fine-tuned with 1 to 12 passes (`configs/phase5_inkling_ft112_pass33.yaml`), done | h200 | 18 | about $1.51 |
| `6b126f389a452457e1870817` | Twin runs on the model fine-tuned with 1 to 6 passes (`configs/phase5_inkling_ft16_twin33.yaml`), done | h200 | 13 | about $1.09 |
| `6b126f36eac0109646ad9993` | Fine-tune, readers and gates only (`configs/phase5_inkling_ft16_gates.yaml`), done | h200 | 32 | about $2.63 |
| `6b126f37eac0109646ad9998` | Fine-tune, attention adapters only (`configs/phase5_inkling_ft16_lora.yaml`), done | h200 | 32 | about $2.64 |
| `6b1274499a452457e18715f0` | Twin with the unperturbed run's experts forced, shipped model (`configs/phase4_inkling_twin_routing.yaml`), done | h200 | 10 | about $0.81 |
| `6b1270699a452457e1870ae1` | Fine-tune with an explicit carry, 1 to 6 passes (`configs/phase5_inkling_ft16_carry.yaml`), done | h200 | 32 | about $2.64 |
| `6b1277949a452457e1871d63` | Twin with forced experts, research model (`configs/phase4_research_twin_routing.yaml`), done | h200 | 9 | about $0.79 |
| `6b127824eac0109646adb174` | Periodic routing, shipped model, 33 passes (`configs/phase4_inkling_periodic_routing.yaml`), done | h200 | 16 | about $1.35 |
| `6b127375eac0109646ada5c9` | Fine-tune with a protected register of 16, 1 to 6 passes (`configs/phase5_inkling_ft16_reg16.yaml`), done | h200 | 44 | about $3.64 |
| `6b1270689a452457e1870add` | The same with a register of 32 (`configs/phase5_inkling_ft16_reg32.yaml`), done | h200 | 46 | about $3.86 |
| `6b127377eac0109646ada5cb` | The same with a register of 64 (`configs/phase5_inkling_ft16_reg64.yaml`), done | h200 | 56 | about $4.69 |
| `6b127378eac0109646ada5cd` | Register of 32 at 3 passes only (`configs/phase5_inkling_ft3_reg32.yaml`), done | h200 | 47 | about $3.93 |
| `6b127cffeac0109646adbecc` | The marker edit in the state the output layers read, shipped model (`configs/phase4_inkling_coda_marker.yaml`), done | h200 | 8 | about $0.66 |

Spent of the $100 of D105: about $44.37. Nothing is running (2026-12-04, 01:05).

Evening of 2026-12-04 (Brian's "Yes. Lets go ahead with 1, 2, and 4.", D122). Minutes are from the job's creation to
its last upload:

| Job | What happened | Flavor | Minutes | Cost |
|---|---|---|---|---|
| `6b139ef8dccc34da94511530` | bfloat16 against float32 on the shipped model, 140 prompts, 6 passes (`configs/phase4_inkling_precision.yaml`), done | h200 | 7.9 | about $0.66 |
| `6b139ef95f905d980058ee35` | Answers by pass count, shipped model, 158 prompts (`configs/phase5_answers_shipped.yaml`), done | h200 | 7.1 | about $0.59 |
| `6b139efb5f905d980058ee38` | The same for the control `ft3` (`configs/phase5_answers_ft3.yaml`), done | h200 | 7.5 | about $0.63 |
| `6b139efcdccc34da94511548` | The same for `ft16` (`configs/phase5_answers_ft16.yaml`), done | h200 | 7.3 | about $0.60 |
| `6b139efedccc34da94511551` | The same for `ft112` (`configs/phase5_answers_ft112.yaml`), done | h200 | 6.9 | about $0.57 |
| `6b139effdccc34da9451155c` | The same for the research model (`configs/phase5_answers_research.yaml`), done | h200 | 6.8 | about $0.56 |
| `6b13a53edccc34da94512913` | The pass counter against the four conditions, 35 held-out prompts (`configs/phase3_inkling_counter_readout.yaml`; Brian's go of D123), done | h200 | 6.2 | about $0.51 |
| `6b13a5405f905d98005900d2` | The bridge transplant with the whole answer as the measure, 228 pairs (`configs/phase3_inkling_bridge.yaml`), done | h200 | 13.1 | about $1.09 |

Spent of the $100 of D105: about $49.58. Nothing is running (2026-12-04, 22:05).

Night of 2026-12-04 (Brian's "Go ahead and run both tests ... follow it as long as you feel comfortable", D125):

| Job | What happened | Flavor | Minutes | Cost |
|---|---|---|---|---|
| `6b13b4395f905d9800594bba` | Answers in the chat format, shipped model, 358 questions, 6 pass counts (`configs/phase5_chat_answers_shipped.yaml`), done | h200 | 8.7 | about $0.73 |
| `6b13b65f5f905d9800595aa8` | The same for the control `ft3` (`configs/phase5_chat_answers_ft3.yaml`), done | h200 | 8.7 | about $0.72 |
| `6b13b661dccc34da9451858c` | The same for `ft16` (`configs/phase5_chat_answers_ft16.yaml`), done | h200 | 8.9 | about $0.74 |
| `6b13b6625f905d9800595ab6` | The same for the research model (`configs/phase5_chat_answers_research.yaml`), done | h200 | 8.3 | about $0.69 |
| `6b13b900dccc34da9451956e` | Chat format with room to write (40 tokens, cached), shipped model, 5 pass counts (`configs/phase5_chat_room_shipped.yaml`), done | h200 | 16.0 | about $1.33 |
| `6b13b9025f905d98005969fd` | The same for `ft16` (`configs/phase5_chat_room_ft16.yaml`), done | h200 | 16.7 | about $1.39 |
| `6b13b903dccc34da94519574` | The same for the research model, 6 pass counts (`configs/phase5_chat_room_research.yaml`), done | h200 | 23.6 | about $1.96 |
| `6b13bbee5f905d9800597c58` | Answers in the chat format, `ft16` seed 1 (`configs/phase5_chat_answers_ft16_seed1.yaml`), done | h200 | 8.5 | about $0.71 |
| `6b13bbefdccc34da9451a831` | The same for `ft112` (`configs/phase5_chat_answers_ft112.yaml`), done | h200 | 8.6 | about $0.71 |
| `6b13bbf05f905d9800597c73` | The same for the arm with readers and gates only (`configs/phase5_chat_answers_ft16_gates.yaml`), done | h200 | 8.2 | about $0.68 |
| `6b13bbf1dccc34da9451a852` | The same for the arm with attention adapters only (`configs/phase5_chat_answers_ft16_lora.yaml`), done | h200 | 8.3 | about $0.69 |
| `6b13bcdc5f905d98005982f9` | Hold test in the chat format, shipped model, 208 questions (`configs/phase4_inkling_chat_hold.yaml`), done | h200 | 9.4 | about $0.78 |
| `6b13b31ddccc34da9451718f` | Fine-tune `ft16` again with 750 steps (`configs/phase5_inkling_ft16_s750.yaml`), done | h200 | 58.6 | about $4.88 |
| `6b13b31edccc34da94517198` | The control `ft3` again with 750 steps (`configs/phase5_inkling_ft3_s750.yaml`), done | h200 | 55.3 | about $4.61 |
| `6b13bfb5dccc34da9451bd8d` | The converse hold test in the chat format, and six passes (`configs/phase4_inkling_chat_hold_b.yaml`), done | h200 | 10.2 | about $0.85 |
| `6b13c1715f905d98005997f7` | 6-pass capture of `ft16` with 750 steps (`configs/phase5_inkling_ft16_s750_pass6.yaml`), done | h200 | 6.2 | about $0.52 |
| `6b13c172dccc34da9451c3ec` | 6-pass capture of the control with 750 steps (`configs/phase5_inkling_ft3_s750_pass6.yaml`), done | h200 | 6.1 | about $0.51 |
| `6b13c0fadccc34da9451c242` | Chat format with room to write, `ft16` with 750 steps (`configs/phase5_chat_room_ft16_s750.yaml`), done | h200 | 16.1 | about $1.34 |
| `6b13c0fc5f905d980059967a` | The same for the control with 750 steps (`configs/phase5_chat_room_ft3_s750.yaml`), done | h200 | 16.9 | about $1.40 |

That night: about $25.24. The two tests Brian named came to about $12.4 (the chat-format test $2.88, the two
750-step arms $9.49); the rest, about $12.9, is what I followed from them (D127 to D132).

Spent of the $100 of D105: about $74.82. Nothing is running (2026-12-05, 00:10).
