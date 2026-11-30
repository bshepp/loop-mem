"""Phase 2 follow-up: the state-swap and injection-swap tests on every pair of pilot prompts of equal length.

    uv run python -m loopmem.runs.huginn_swaps configs/phase2_huginn_swaps.yaml

The pilot (``huginn_phase2``) pairs a prompt with an earlier one of the same token length that is still held in
memory. It holds three, they fill up with lengths that never come again, and most prompts find no partner
(NOTES/decisions.md, D50). This run takes the pilot's prompts, groups them by token length, and runs the same test
(``huginn_phase2.swap_tests``) on ordered pairs within each group: receiver and donor, both ways.

The trajectories are run only as far as the test needs: to the swap, then the recurrences followed, then on to
``final_step``, whose decoded top-1 token stands for the prompt's final answer (the pilot uses recurrence 512).

Expected from arXiv 2609.01924, and written into the plan before any run: the output follows the injected input,
and a swapped state is forgotten within about two recurrences. A harness that finds stored memory in Huginn is
suspect.

Resumable: one JSON per ordered pair under ``<output_dir>/pairs/``; ``tables.md`` is rewritten at the end.
"""

import json
import platform
import random
import sys
import time
from pathlib import Path

import torch
import yaml

from loopmem.hooks import huginn
from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.huginn_phase2 import select_prompts, swap_tests, to_jsonable
from loopmem.runs.huginn_summary import swap_tables


def ordered_pairs(prompts: list[dict], per_length: int, seed: int) -> list[tuple[dict, dict]]:
    """``(receiver, donor)`` among prompts of equal token length: every ordered pair of a group, or ``per_length``
    of them drawn with ``seed`` when a group has more. Groups in order of length, pairs in a fixed order."""
    groups: dict[int, list[dict]] = {}
    for prompt in prompts:
        groups.setdefault(len(prompt["input_ids"]), []).append(prompt)
    rng = random.Random(seed)
    out = []
    for length in sorted(groups):
        group = sorted(groups[length], key=lambda p: p["id"])
        pairs = [(a, b) for a in group for b in group if a is not b]
        if len(pairs) > per_length:
            pairs = [pairs[i] for i in sorted(rng.sample(range(len(pairs)), per_length))]
        out += pairs
    return out


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    pair_dir = out_dir / "pairs"
    pair_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    pilot = yaml.safe_load(Path(cfg["pilot_config"]).read_text(encoding="utf-8"))

    snapshot = huginn.snapshot_dir()
    model = huginn.load_model(snapshot, dtype=getattr(torch, cfg["model"]["dtype"]), device=cfg["model"]["device"])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    prompts = select_prompts(pilot, tokenizer)  # the pilot's prompts, by the pilot's own rule
    pairs = ordered_pairs(prompts, cfg["pairs"]["per_length"], cfg["pairs"]["seed"])
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "pilot_config": cfg["pilot_config"],
        "pilot_config_sha256": file_sha256(Path(cfg["pilot_config"])),
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_revision": huginn.HUGINN_REVISION,
        "reviewed_code_sha256": huginn.REVIEWED_SHA256,
        "prompt_file_sha256": file_sha256(Path(pilot["prompts"]["file"])),
        "pairs": [{"receiver": a["id"], "donor": b["id"], "n_tokens": len(a["input_ids"])} for a, b in pairs],
        "final_answer": f"decoded top-1 token at recurrence {cfg['trajectory']['final_step']}",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "torch_threads": torch.get_num_threads()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(pairs)} ordered pairs among {len({p['id'] for pair in pairs for p in pair})} prompts")

    runs: dict[str, tuple] = {}  # prompt id -> (loop, states); a few dozen short runs fit in memory

    def run_of(prompt: dict) -> tuple:
        if prompt["id"] not in runs:
            loop = huginn.bind(model, torch.tensor(prompt["input_ids"])[None], seed=cfg["trajectory"]["seed"])
            with torch.no_grad():
                runs[prompt["id"]] = (loop, loop.run(cfg["trajectory"]["final_step"])[:, 0])
        return runs[prompt["id"]]

    for index, (receiver, donor) in enumerate(pairs):
        target = pair_dir / f"{receiver['id']}__{donor['id']}.json"
        if target.exists():
            continue
        t0 = time.time()
        (loop, states), (donor_loop, donor_states) = run_of(receiver), run_of(donor)
        record = {
            "id": receiver["id"],
            "category": receiver["category"],
            "n_tokens": len(receiver["input_ids"]),
            "swap": {"donor": donor["id"], "donor_category": donor["category"], **swap_tests(model, loop, donor_loop, states, donor_states, cfg)},
        }
        record["seconds"] = round(time.time() - t0, 1)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(pairs)}] {receiver['id']} <- {donor['id']} ({record['n_tokens']} tokens): {record['seconds']:.0f}s")
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(pair_dir.glob("*.json"))]
    text = (
        "# State swap and injection swap, every pair of equal length\n\nGenerated by `loopmem.runs.huginn_swaps`. The swap is made after "
        f"recurrence {cfg['swap']['at_step']}; a prompt's final token is its decoded top-1 at recurrence {cfg['trajectory']['final_step']}.\n\n"
    )
    (out_dir / "tables.md").write_text(text + swap_tables(records), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
