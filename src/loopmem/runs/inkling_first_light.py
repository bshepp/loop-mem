"""First-light run on Inkling 2 Mini: load, generate, capture checks, and a reproduction of published statistics.

Usage: python -m loopmem.runs.inkling_first_light configs/first_light_inkling.yaml   (Inkling environment)

Writes ``results/first_light/<run_id>/``: ``manifest.json``, ``metrics.json`` (small, committed) and
``raw/states.npz`` (block states per prompt, not committed). Written after every prompt.

Notation follows NOTES/architecture_inkling.md: ``b1`` is the prelude block sum, ``b2[k]`` and ``b3[k]`` the two core
block sums of pass k. Layer indices are zero-based (Goodfire's "layer 18" is layer 17 here).
"""

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling
from loopmem.metrics import trajectory as tm
from loopmem.runs.common import file_sha256, git_commit, log


def rms_normalise(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The model's own gain-free RMS norm (what cross-pass and depth-wise readers see)."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class Indexer:
    """Maps (layer, pass) to a position in the recorded ``hidden_states`` tuple (entry 0 is the embedding)."""

    def __init__(self, config, passes: int):
        self.start, self.end = config.loop_layer_index_start, config.loop_layer_index_end
        self.per_pass = self.end - self.start
        self.passes = passes

    def __call__(self, layer: int, pass_k: int = 1) -> int:
        if layer < self.start:
            visit = layer
        elif layer < self.end:
            visit = self.start + (pass_k - 1) * self.per_pass + (layer - self.start)
        else:
            visit = self.start + self.passes * self.per_pass + (layer - self.end)
        return visit + 1


def forward(model, ids, passes: int, record: bool = True):
    model.config.loop_num_passes = passes
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False, output_hidden_states=record, output_router_logits=record)


def selected_experts(model, router_logits, indexer: Indexer, layer: int, pass_k: int, top_k: int) -> torch.Tensor:
    """Expert indices the router picked at one layer visit, reconstructed from recorded logits. ``[positions, k]``."""
    logits = router_logits[indexer(layer, pass_k) - 1].float()
    bias = model.model.layers[layer].mlp.gate.e_score_correction_bias.float()
    return torch.topk(torch.sigmoid(logits) + bias, top_k, dim=-1).indices


def overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean fraction of the experts in ``b`` that also appear in ``a``, position by position."""
    return float((b[:, :, None] == a[:, None, :]).any(-1).float().mean())


def analyse_prompt(model, ids: torch.Tensor, cfg: dict, tokenizer) -> tuple[dict, dict]:
    conf = model.config
    passes, coord = 3, cfg["outlier_coordinate"]
    idx = Indexer(conf, passes)
    core = range(conf.loop_layer_index_start, conf.loop_layer_index_end)
    block = conf.n_layers_per_attn_res_block
    t0 = time.time()
    out = forward(model, ids, passes)
    seconds = time.time() - t0
    hs = [h[0].float() for h in out.hidden_states]  # each [positions, width]
    width = hs[0].shape[-1]

    b1 = hs[idx(conf.loop_layer_index_start - 1)]
    b2 = {k: hs[idx(conf.loop_layer_index_start + block - 1, k)] for k in range(1, passes + 1)}
    b3 = {k: hs[idx(conf.loop_layer_index_end - 1, k)] for k in range(1, passes + 1)}
    raw = {"b1": b1.numpy(), **{f"b2_pass{k}": v.numpy() for k, v in b2.items()}, **{f"b3_pass{k}": v.numpy() for k, v in b3.items()}}

    entry: dict = {"n_tokens": ids.shape[1], "seconds_forward_3_passes": round(seconds, 1)}

    # --- outlier coordinate: value in the RMS-normalised block sums, and what each core layer writes to it ------
    def coord_stats(x):
        v = rms_normalise(x)[:, coord]
        return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                "share_of_squared_norm": float((v.square() / width).mean())}  # fmt: skip

    entry["coordinate"] = {
        "index": coord,
        "b1": coord_stats(b1),
        **{f"b2_pass{k}": coord_stats(b2[k]) for k in b2},
        **{f"b3_pass{k}": coord_stats(b3[k]) for k in b3},
    }
    writes = {}
    for k in range(1, passes + 1):
        per_layer = []
        for layer in core:
            after = hs[idx(layer, k)]
            # the running block sum restarts at the first layer of each block
            write = after if layer % block == 0 else after - hs[idx(layer - 1, k)]
            block_end = b2[k] if layer < conf.loop_layer_index_start + block else b3[k]
            scale = block_end.square().mean(-1).sqrt()  # RMS of the finished block sum, per position
            per_layer.append(float((write[:, coord] / scale).mean()))
        writes[f"pass{k}"] = per_layer
    entry["write_to_coordinate_per_core_layer_in_block_rms_units"] = {"layers": list(core), **writes}

    # largest coordinates of the normalised end-of-pass-1 block-3 sum
    mean_abs = rms_normalise(b3[1]).abs().mean(0)
    top = torch.topk(mean_abs, 10)
    entry["largest_coordinates_b3_pass1"] = [
        {"index": int(i), "mean_abs_normalised": float(v), "mean_normalised": float(rms_normalise(b3[1])[:, i].mean())}
        for v, i in zip(top.values, top.indices)
    ]

    # --- cross-pass readers: how much weight each puts on block 3 of the previous pass ---------------------------
    readers = model.model.message_input.query.float()  # [core layers, (query, key, value, mlp), width]
    beta3, coord_share = {}, {}
    for k in range(2, passes + 1):
        delta = rms_normalise(b3[k - 1]) - rms_normalise(b2[k - 1])  # [positions, width]
        gap = torch.einsum("lrd,td->lrt", readers, delta) / width**0.5
        beta3[f"pass{k}"] = torch.sigmoid(gap).mean(-1).tolist()  # softmax over two sources = sigmoid of the gap
        contribution = readers[:, :, coord, None] * delta[None, None, :, coord] / width**0.5
        coord_share[f"pass{k}"] = (contribution.sum(-1) / gap.sum(-1)).tolist()
    entry["reader_weight_on_block3"] = {"layers": list(core), "reader_order": ["query", "key", "value", "mlp"], **beta3}
    entry["coordinate_share_of_reader_gap"] = {"layers": list(core), "reader_order": ["query", "key", "value", "mlp"], **coord_share}

    # --- state change between passes (descriptive only: three states are too few to classify) -------------------
    steps = {}
    for name, series in (("b2", b2), ("b3", b3)):
        stack = torch.stack([series[k] for k in sorted(series)]).double()
        steps[name] = {
            "relative_step_mean": tm.relative_step(stack).mean(-1).tolist(),
            "angular_step_mean": (1 - tm.consecutive_cosine(stack)).mean(-1).tolist(),
            "norm_mean": tm.state_norm(stack).mean(-1).tolist(),
        }
    entry["state_change_pass1_to_2_to_3"] = steps

    # --- routing: do later passes reuse the experts of earlier passes at the same layer and position? -----------
    k_top = conf.num_experts_per_tok
    routing = {"layers": list(core), "overlap_1_2": [], "overlap_2_3": [], "overlap_1_3": [], "top1_same_1_2": [],
               "top1_same_2_3": [], "chance_other_position_same_pass": []}  # fmt: skip
    for layer in core:
        sel = {k: selected_experts(model, out.router_logits, idx, layer, k, k_top) for k in range(1, passes + 1)}
        routing["overlap_1_2"].append(overlap(sel[1], sel[2]))
        routing["overlap_2_3"].append(overlap(sel[2], sel[3]))
        routing["overlap_1_3"].append(overlap(sel[1], sel[3]))
        scores = {k: torch.sigmoid(out.router_logits[idx(layer, k) - 1].float()) + model.model.layers[layer].mlp.gate.e_score_correction_bias.float() for k in sel}
        routing["top1_same_1_2"].append(float((scores[1].argmax(-1) == scores[2].argmax(-1)).float().mean()))
        routing["top1_same_2_3"].append(float((scores[2].argmax(-1) == scores[3].argmax(-1)).float().mean()))
        routing["chance_other_position_same_pass"].append(overlap(sel[2], sel[2].roll(1, dims=0)))
    entry["routing"] = routing

    # --- decoded distribution at n = 1, 2, 3 passes (the coda reads only the last pass, so this is the model at n) --
    log_probs = {}
    for n in cfg["decode_at_passes"]:
        logits = out.logits if n == passes else forward(model, ids, n, record=False).logits
        log_probs[n] = torch.log_softmax(logits[0].double(), dim=-1)
    model.config.loop_num_passes = passes
    ordered = sorted(log_probs)
    entry["decoded_by_pass_count"] = {
        "passes": ordered,
        "last_position_top1": [tokenizer.decode([int(log_probs[n][-1].argmax())]) for n in ordered],
        "last_position_top1_prob": [float(log_probs[n][-1].max().exp()) for n in ordered],
        "kl_previous_to_current_mean": tm.kl_consecutive(torch.stack([log_probs[n] for n in ordered])).mean(-1).tolist(),
        "note": "pass counts other than 3 are extrapolation for Inkling 2 Mini",
    }
    return entry, raw


def verify(model, tokenizer, cfg: dict, ids: torch.Tensor) -> dict:
    conf = model.config
    report: dict = {}

    plain = forward(model, ids, 3, record=False).logits
    recorded = forward(model, ids, 3, record=True)
    report["recording_changes_logits"] = {
        "bitwise_equal": bool(torch.equal(plain, recorded.logits)),
        "max_abs_diff": float((plain - recorded.logits).abs().max()),
    }
    report["recorded_counts"] = {
        "hidden_states": len(recorded.hidden_states),
        "router_logits": len(recorded.router_logits),
        "expected_visits": conf.total_num_hidden_layers,
    }
    with torch.no_grad():
        report["entry0_is_embedding"] = bool(torch.equal(recorded.hidden_states[0], model.model.embed_tokens(ids)))

    # Pass-major ordering: everything up to the end of pass 1 must not depend on how many passes follow.
    one = forward(model, ids, 1)
    upto = conf.loop_layer_index_end + 1
    report["prelude_and_pass1_identical_at_1_and_3_passes"] = all(
        torch.equal(a, b) for a, b in zip(one.hidden_states[:upto], recorded.hidden_states[:upto])
    )
    report["final_logits_differ_between_1_and_3_passes"] = bool(not torch.equal(one.logits, recorded.logits))
    model.config.loop_num_passes = 3

    gen_ids = tokenizer(cfg["verify"]["generate_prompt"], return_tensors="pt").input_ids
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(input_ids=gen_ids, max_new_tokens=cfg["verify"]["generate_new_tokens"], do_sample=False)
    report["generate"] = {
        "prompt": cfg["verify"]["generate_prompt"],
        "text": tokenizer.decode(gen[0]),
        "seconds": round(time.time() - t0, 1),
    }
    # the cached, token-by-token path must agree with a single uncached forward over the generated text
    with torch.no_grad():
        uncached = model(input_ids=gen[:, :-1], use_cache=False).logits[0, -1]
    report["generate"]["last_token_is_uncached_argmax"] = bool(int(uncached.argmax()) == int(gen[0, -1]))
    return report


def main(config_path: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path("results/first_light") / cfg["run_id"]
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    import transformers
    from transformers import AutoTokenizer

    transformers.logging.set_verbosity_error()
    snapshot = inkling.snapshot_dir(cfg["model"]["repo"], cfg["model"]["revision"])
    packed = inkling.checkpoint_file(snapshot)
    slim = Path(cfg["model"]["slim_dir"])
    if not (slim / "model.safetensors").exists():
        log(f"writing expert-free copy to {slim}")
        inkling.write_expertless_copy(snapshot, slim)
    t0 = time.time()
    model = inkling.load_lazy(slim, packed, dtype=getattr(torch, cfg["model"]["dtype"]), device=cfg["model"]["device"])
    tokenizer = AutoTokenizer.from_pretrained(str(slim))
    log(f"loaded in {time.time() - t0:.0f}s; elements held in memory: {sum(p.numel() for p in model.parameters()):,}")

    log("hashing the checkpoint file")
    manifest = {
        "run_id": cfg["run_id"],
        "config_path": config_path,
        "config": cfg,
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_revision": cfg["model"]["revision"],
        "checkpoint_file": packed.name,
        "checkpoint_sha256": file_sha256(packed),
        "elements_held_in_memory": sum(p.numel() for p in model.parameters()),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "transformers": transformers.__version__},
        "host": {"platform": platform.platform(), "processor": platform.processor(), "torch_threads": torch.get_num_threads()},
        "precision": "expert weights decoded to float32 from the native NVFP4/MXFP8 checkpoint; all other weights "
        "bf16 cast to float32; forward pass and metrics in float32/float64 on CPU",
    }

    prompts = [{**p, "input_ids": tokenizer(p["text"], return_tensors="pt").input_ids} for p in cfg["prompts"]]
    manifest["prompts"] = [
        {"id": p["id"], "category": p["category"], "n_tokens": int(p["input_ids"].shape[1]), "tokens": tokenizer.convert_ids_to_tokens(p["input_ids"][0].tolist())}
        for p in prompts
    ]

    log("verification")
    manifest["verification"] = verify(model, tokenizer, cfg, prompts[0]["input_ids"])
    log(json.dumps(manifest["verification"], ensure_ascii=False))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    metrics: dict = {"prompts": {}}
    raw: dict[str, np.ndarray] = {}
    for p in prompts:
        entry, states = analyse_prompt(model, p["input_ids"], cfg, tokenizer)
        entry["category"] = p["category"]
        metrics["prompts"][p["id"]] = entry
        raw.update({f"{p['id']}/{k}": v for k, v in states.items()})
        c = entry["coordinate"]
        log(f"  {p['id']}: {entry['n_tokens']} tokens, {entry['seconds_forward_3_passes']}s | coord {c['index']} in b3: "
            f"pass1 {c['b3_pass1']['mean']:+.1f}, pass2 {c['b3_pass2']['mean']:+.1f}, pass3 {c['b3_pass3']['mean']:+.1f} | "
            f"top1 by passes {entry['decoded_by_pass_count']['last_position_top1']}")
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(out_dir / "raw" / "states.npz", **raw)

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
