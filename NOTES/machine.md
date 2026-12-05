# Machines and compute (Phase 0 step 1)

> **Status on 2026-12-05.** Recorded on 2026-11-24 and kept as written; three lines no longer describe the
> present. The lazy loader for Inkling 2 Mini, listed as not built, was built that week (`loopmem.hooks.inkling`,
> D15). AWS is listed with its quotas but was never approved for this project and was not used; every cloud run
> went through Hugging Face Jobs. And the last line, that nothing has been spent, held on that date: about
> $128 has been spent since (`NOTES/compute.md`).

Recorded 2026-11-24. All commands were read-only.

## Local workstation

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26200 |
| CPU | Intel Core i5-13500, 14 cores / 20 threads |
| RAM | 48 GB (2 × 24 GB DDR5); about 21 GB free with the desktop session running |
| GPU | NVIDIA GeForce GTX 1650 SUPER, **4 GB** VRAM (about 1.8 GB in use by the desktop); driver 621.24. Intel UHD 770 integrated. |
| Local disks (free) | C: NVMe 141 GB · F: NVMe 51 GB (project drive) · E: HDD 63 GB · D: HDD 14 GB |
| Network shares | L: `storage01` 746 GB free (network; not suitable for model weights in use) |
| Tooling | git 2.51, gh 2.76 (authenticated), Python 3.13.5 and 3.10, uv 0.10.6, `hf` CLI 1.12 (authenticated), AWS CLI 2.34 (authenticated), CUDA toolkit 12.8, WSL present |

What it can and cannot do:

| Workload | Local? | Why |
|---|---|---|
| Toy looped transformer (Phase 1) | Yes | A few million parameters fits the 4 GB GPU. |
| Huginn-0125 inference and analysis | CPU only, small scale | 14.6 GB float32 fits in RAM but not in VRAM. Fine for harness checks and a handful of prompts; the full sweep needs a GPU. |
| Inkling 2 Mini through stock transformers | **No** | transformers de-quantises the checkpoint to about 53 GB in bf16; RAM is 48 GB. |
| Inkling 2 Mini with a lazy packed-expert loader | Possibly, slowly | About 20 GB packed, memory-mapped, de-quantising selected experts per forward on CPU. Not built; minutes per forward. |

## Cloud access (answer to the hardware ASK, part 1: which machine)

Brian stated on 2026-11-24 that AWS GPU compute and Hugging Face compute are available. What is actually configured:

**AWS** — CLI authenticated, default region `us-east-1`. Current quotas there: 8 vCPUs for on-demand G/VT instances,
8 vCPUs for G/VT spot, **0 for P instances**. Within quota that allows one single-GPU G instance up to `2xlarge`:

| Instance | GPU | VRAM | RAM | On-demand $/h | Spot $/h (2026-11-25) |
|---|---|---|---|---|---|
| g6e.2xlarge | 1 × L40S | 45.8 GiB | 64 GiB | 2.242 | ≈ 2.07 |
| g6e.xlarge | 1 × L40S | 45.8 GiB | 32 GiB | 1.861 | 1.49–1.72 |
| g5.2xlarge | 1 × A10G | 22.9 GiB | 32 GiB | 1.212 | 0.84–1.00 |
| g6.2xlarge | 1 × L4 | 22.9 GiB | 32 GiB | 0.978 | 0.69–0.83 |

Multi-GPU G instances (48 vCPUs) and the single-H100 `p5.4xlarge` (P family) are outside the current quotas and would
need a quota increase.

**Hugging Face Jobs** — CLI authenticated; per-minute billing (`hf jobs hardware`, 2026-11-25):

| Flavor | Accelerator | RAM | $/h |
|---|---|---|---|
| a10g-small | 1 × A10G 24 GB | 15 GB | 1.00 |
| l40sx1 | 1 × L40S 48 GB | 62 GB | 1.80 |
| a100-large | 1 × A100 80 GB | 142 GB | 2.50 |
| rtx-pro-6000 | 1 × RTX PRO 6000 (Blackwell, 96 GB) | 256 GB | 2.75 |
| h200 | 1 × H200 141 GB | 256 GB | 5.00 |

**NDIF** — hosts both looped checkpoints at three passes for remote nnsight experiments. Needs an NDIF API key (none
configured); backward passes and parameter access need a "trusted" key. Not used so far.

No cloud resource has been started and nothing has been spent. See `compute.md` for what each phase needs and the
budget question.
