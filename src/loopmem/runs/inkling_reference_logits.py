"""Last-position logits of Inkling 2 Mini from the low-memory loader, saved as a reference.

Usage: python -m loopmem.runs.inkling_reference_logits configs/first_light_inkling.yaml   (Inkling environment)

The low-memory loader has been checked against stock transformers on a tiny synthetic checkpoint and, expert by
expert, on two layers of the real file, but not as a whole model at full size (stock needs about 53 GB). This writes
what the comparison needs: for each first-light prompt, the full last-position logit vector at the shipped pass count
(``raw/reference_last_logits.npz``, not committed) and its 50 largest entries (``reference_last_logits.json``,
committed), so a later run of the stock model on a large machine can be compared number for number.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling
from loopmem.runs.common import git_commit, log


def main(config_path: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path("results/first_light") / cfg["run_id"]
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    import transformers
    from transformers import AutoTokenizer

    transformers.logging.set_verbosity_error()
    slim = Path(cfg["model"]["slim_dir"])
    packed = inkling.checkpoint_file(inkling.snapshot_dir(cfg["model"]["repo"], cfg["model"]["revision"]))
    model = inkling.load_lazy(slim, packed)
    tokenizer = AutoTokenizer.from_pretrained(str(slim))
    passes = model.config.loop_num_passes

    summary = {
        "git_commit": git_commit(),
        "model_revision": cfg["model"]["revision"],
        "passes": passes,
        "loader": "lazy packed experts, float32, CPU",
        "prompts": {},
    }
    raw = {}
    for prompt in cfg["prompts"]:
        ids = tokenizer(prompt["text"], return_tensors="pt").input_ids
        t0 = time.time()
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        top = torch.topk(logits, 50)
        raw[prompt["id"]] = logits.numpy()
        summary["prompts"][prompt["id"]] = {
            "input_ids": ids[0].tolist(),
            "top50_token_ids": top.indices.tolist(),
            "top50_logits": [round(float(v), 6) for v in top.values],
            "logit_mean": float(logits.mean()),
            "logit_std": float(logits.std()),
        }
        log(f"{prompt['id']}: top-1 {tokenizer.decode([int(top.indices[0])])!r} logit {float(top.values[0]):.4f} ({time.time() - t0:.0f}s)")
        (out_dir / "reference_last_logits.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        np.savez_compressed(out_dir / "raw" / "reference_last_logits.npz", **raw)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
