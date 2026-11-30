# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "torch==2.11.0",
#     "transformers==5.24.1",
#     "safetensors>=0.4",
#     "huggingface_hub>=1.0",
#     "numpy>=2.0",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Last-position logits of an Inkling checkpoint from *stock* transformers in float32, on a large-memory CPU machine.

Purpose: the full-size check of the low-memory loader (``loopmem.hooks.inkling.load_lazy``; NOTES/decisions.md D15).
The stock loader de-quantises all 26.4B expert weights at load, about 106 GB in float32, which no local machine
holds. This script runs it where it fits and prints, for each prompt, the 100 largest last-position logits, so they
can be compared with ``results/first_light/first_light_inkling_v1/reference_last_logits.json`` number for number.

Standalone on purpose (no ``loopmem`` import): it is uploaded as a single file.

    hf jobs uv run cloud/inkling_stock_logits.py --flavor cpu-performance --timeout 45m -d -- '<json: {prompt_id: [input ids]}>'

Nothing from the repository other than this file and the token ids on the command line leaves the workstation. No
model code is fetched from the Hub: the model class is the one inside the pinned transformers release.
"""

import hashlib
import json
import resource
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
    digest = sha256(f"{path}/{WEIGHTS}")
    if digest != WEIGHTS_SHA256:
        raise SystemExit(f"weights hash mismatch: {digest}")
    log("weights hash verified")

    import torch
    import transformers
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    transformers.logging.set_verbosity_error()
    t0 = time.time()
    model = Inkling2LoopForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    n_parameters = sum(p.numel() for p in model.parameters())
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    log(f"stock model loaded in {time.time() - t0:.0f}s: {n_parameters:,} parameters, dtypes {dtypes}")

    out = {
        "repo": REPO,
        "revision": REVISION,
        "loader": "stock transformers, float32, CPU",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": torch.get_num_threads(),
        "passes": int(model.config.loop_num_passes),
        "parameters": n_parameters,
        "parameter_dtypes": dtypes,
        "load_seconds": round(time.time() - t0, 1),
        "prompts": {},
    }
    for prompt_id, ids in prompts.items():
        t0 = time.time()
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].float()
        top = torch.topk(logits, 100)
        out["prompts"][prompt_id] = {
            "input_ids": ids,
            "top100_token_ids": top.indices.tolist(),
            "top100_logits": [round(float(v), 6) for v in top.values],
            "logit_mean": float(logits.mean()),
            "logit_std": float(logits.std()),
            "seconds": round(time.time() - t0, 1),
        }
        log(f"{prompt_id}: top-1 id {int(top.indices[0])} logit {float(top.values[0]):.4f} ({time.time() - t0:.0f}s)")
    out["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
    out["total_seconds"] = round(time.time() - started, 1)
    print("RESULT_JSON " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
