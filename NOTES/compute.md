# Compute estimate per phase

Written 2026-11-25. **Every number here is an estimate from parameter counts and list prices, not a measurement.**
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
