# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "torch==2.11.0",
#     "transformers==5.24.1",
#     "safetensors>=0.4",
#     "huggingface_hub>=1.0",
#     "numpy>=2.0",
# ]
# ///
"""Last-position logits of Inkling 2 Mini from *stock* transformers in bfloat16 on one GPU, and a throughput figure.

Purpose: the usual way to run this model is bf16 on a GPU (about 53 GB), which rounds every de-quantised expert weight
to 8 significant bits and does the arithmetic in half precision. Before Phase 3 captures activations that way, this
measures how far its outputs sit from the float32 reference (``cloud/inkling_stock_logits.py`` on a CPU machine and
the low-memory loader, which agree with each other to round-off), and how fast a forward pass is.

Standalone on purpose (no ``loopmem`` import): it is uploaded as a single file.

    hf jobs uv run --flavor a100-large --timeout 30m -d cloud/inkling_stock_logits_gpu.py '<json: {prompt_id: [input ids]}>'

Only this file and the token ids on the command line leave the workstation. No model code is fetched from the Hub.
"""

import hashlib
import json
import sys
import time

REPO = "thinkingmachines/Inkling-2-Mini"
REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
WEIGHTS = "model-00001-of-00001.safetensors"
WEIGHTS_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    prompts = json.loads(sys.argv[1])
    started = time.time()

    from huggingface_hub import snapshot_download

    path = snapshot_download(REPO, revision=REVISION, ignore_patterns=["mtp.safetensors"])
    log(f"snapshot at {path} ({time.time() - started:.0f}s)")
    if sha256(f"{path}/{WEIGHTS}") != WEIGHTS_SHA256:
        raise SystemExit("weights hash mismatch")
    log("weights hash verified")

    import torch
    import transformers
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    transformers.logging.set_verbosity_error()
    log(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, device {torch.cuda.get_device_name(0)}")
    t0 = time.time()
    model = Inkling2LoopForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    log(f"loaded on CPU in {time.time() - t0:.0f}s")
    t1 = time.time()
    model = model.to("cuda")
    torch.cuda.synchronize()
    log(f"moved to GPU in {time.time() - t1:.0f}s; allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    out = {
        "repo": REPO,
        "revision": REVISION,
        "loader": "stock transformers, bfloat16, one GPU",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "passes": int(model.config.loop_num_passes),
        "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "load_seconds": round(time.time() - t0, 1),
        "gpu_memory_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "prompts": {},
    }
    for prompt_id, ids in prompts.items():
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1].float().cpu()
        top = torch.topk(logits, 100)
        out["prompts"][prompt_id] = {
            "input_ids": ids,
            "top100_token_ids": top.indices.tolist(),
            "top100_logits": [round(float(v), 6) for v in top.values],
            "logit_mean": float(logits.mean()),
            "logit_std": float(logits.std()),
        }
        log(f"{prompt_id}: top-1 id {int(top.indices[0])} logit {float(top.values[0]):.4f}")

    # Throughput: forward only, no cache, on batches of real-looking token ids (the prompts, tiled to length).
    pool = [t for ids in prompts.values() for t in ids]
    timing = {}
    for batch, length in ((1, 64), (8, 64), (8, 256), (32, 128)):
        ids = torch.tensor([[pool[(i * 7 + j) % len(pool)] for j in range(length)] for i in range(batch)], device="cuda")
        try:
            with torch.no_grad():
                model(input_ids=ids, use_cache=False)  # warm-up
                torch.cuda.synchronize()
                t = time.time()
                for _ in range(3):
                    model(input_ids=ids, use_cache=False)
                torch.cuda.synchronize()
            seconds = (time.time() - t) / 3
            timing[f"batch{batch}_len{length}"] = {"seconds": round(seconds, 3), "tokens_per_second": round(batch * length / seconds)}
        except torch.cuda.OutOfMemoryError:
            timing[f"batch{batch}_len{length}"] = {"error": "out of memory"}
            torch.cuda.empty_cache()
        log(f"timing batch {batch} x {length}: {timing[f'batch{batch}_len{length}']}")
    out["forward_timing_three_passes"] = timing
    out["gpu_memory_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out["total_seconds"] = round(time.time() - started, 1)
    print("RESULT_JSON " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
