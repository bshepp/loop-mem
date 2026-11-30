"""Loading Inkling 2 Mini (and the variable-loop research model) without de-quantising every expert.

Stock transformers turns the packed NVFP4/MXFP8 expert weights into dense tensors at load, about 53 GB in bf16.
Here the experts stay packed in the original checkpoint file, memory-mapped, and each forward pass decodes only the
experts it routes to, in float32. Everything else (attention, routers, message gates, norms, embeddings) is loaded by
transformers itself from a copy of the checkpoint with the expert tensors left out, so none of the library's key
renaming is re-implemented here. Architecture notes: NOTES/architecture_inkling.md.

Needs the transformers release that contains ``models/inkling2_loop`` (the ``inkling`` dependency group).
"""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from loopmem.hooks.inkling_packed import PackedExpertStore

INKLING_REPO = "thinkingmachines/Inkling-2-Mini"
INKLING_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
VARLOOP_REPO = "thinkingmachines/TML-d24-varloop-research"
VARLOOP_REVISION = "91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d"

_EXPERT_MARK = ".mlp.experts."
# Decoding is NumPy work that releases the GIL, so the experts a layer visit needs are decoded in parallel,
# a bounded number at a time (one decoded expert is about 32 MB in the full-size model).
_DECODE_POOL = ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4))
_DECODE_CHUNK = 24
_VISION_PREFIX = "model.visual."


def rms_normalise(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The model's own gain-free RMS norm: what depth-wise and cross-pass readers see of a block sum."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class VisitIndex:
    """Maps (layer, pass) to a position in the recorded ``hidden_states`` tuple.

    Entry 0 is the embedding; then one entry per layer visit in execution order: prelude layers, the core layers of
    pass 1, of pass 2, ..., then the coda layers. A layer's entry is the running block sum after that layer, so the
    last layer of a block gives that block's sum. Layers are zero-based, passes one-based.
    """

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


def snapshot_dir(repo: str = INKLING_REPO, revision: str = INKLING_REVISION) -> Path:
    """Where a pinned revision lives in the local Hugging Face cache (whether or not it has been downloaded)."""
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def checkpoint_file(directory: Path) -> Path:
    """The single weights file of an original-format checkpoint directory."""
    files = sorted(p for p in Path(directory).glob("model*.safetensors") if p.name != "mtp.safetensors")
    if len(files) != 1:
        raise FileNotFoundError(f"expected exactly one model*.safetensors in {directory}, found {[p.name for p in files]}")
    return files[0]


def write_expertless_copy(source_dir: Path, target_dir: Path) -> dict:
    """Write ``target_dir/model.safetensors`` with every tensor except the expert weights and the vision tower.

    Also copies ``config.json`` and tokenizer files. Returns counts of kept and dropped tensors.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    source_dir, target_dir = Path(source_dir), Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    kept, dropped = {}, 0
    with safe_open(str(checkpoint_file(source_dir)), framework="pt") as fh:
        for key in fh.keys():
            if _EXPERT_MARK in key or key.startswith(_VISION_PREFIX):
                dropped += 1
            else:
                kept[key] = fh.get_tensor(key)
    save_file(kept, str(target_dir / "model.safetensors"))
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "chat_template.jinja"):  # fmt: skip
        if (source_dir / name).exists():
            shutil.copyfile(source_dir / name, target_dir / name)
    return {"kept": len(kept), "dropped": dropped, "bytes": (target_dir / "model.safetensors").stat().st_size}


def _lazy_moe_block_class(modeling):
    """A drop-in for the library's MoE block whose experts read their weights from a ``PackedExpertStore``.

    The block is replaced rather than the experts class itself because the library's weight initialiser looks
    experts up by class and expects dense parameters on them.
    """

    class LazyPackedExperts(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.num_experts = config.n_routed_experts
            self.act_fn = modeling.Inkling2LoopSoftcappedSwiGLU(config)
            self.store: PackedExpertStore | None = None
            self.layer_idx: int | None = None

        def bind(self, store: PackedExpertStore, layer_idx: int) -> None:
            self.store, self.layer_idx = store, layer_idx

        def _decode(self, expert: int) -> tuple:
            return self.store.gate_up(self.layer_idx, expert), self.store.down(self.layer_idx, expert)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            # Same arithmetic, in the same order, as the library's reference loop over routed experts.
            final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            hit = [int(e[0]) for e in expert_hit if int(e[0]) != self.num_experts]
            for start in range(0, len(hit), _DECODE_CHUNK):
                chunk = hit[start : start + _DECODE_CHUNK]
                for expert, (gate_up, down) in zip(chunk, _DECODE_POOL.map(self._decode, chunk)):
                    top_k_pos, token_idx = torch.where(expert_mask[expert])
                    gate_up = torch.from_numpy(gate_up).to(hidden_states.device)
                    down = torch.from_numpy(down).to(hidden_states.device)
                    current = F.linear(hidden_states[token_idx].float(), gate_up)
                    gate, up = current.chunk(2, dim=-1)
                    current = F.linear(self.act_fn(gate, up), down)
                    current = current * top_k_weights[token_idx, top_k_pos, None]
                    final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
            return final_hidden_states.to(hidden_states.dtype)

    class LazySparseMoeBlock(nn.Module):
        """The library's MoE block (router + experts) with the experts replaced; the router is the library's own."""

        def __init__(self, config):
            super().__init__()
            self.experts = LazyPackedExperts(config)
            self.gate = modeling.Inkling2LoopTopKRouter(config)

        def forward(self, hidden_states):
            batch_size, sequence_length, hidden_dim = hidden_states.shape
            flat = hidden_states.view(-1, hidden_dim)
            _, routing_weights, selected_experts = self.gate(flat)
            out = self.experts(flat, selected_experts, routing_weights)
            return out.reshape(batch_size, sequence_length, hidden_dim)

    return LazySparseMoeBlock


def load_lazy(expertless_dir: Path, packed_file: Path, dtype: torch.dtype = torch.float32, device: str = "cpu", cache_gb: float = 0.0):
    """Text-only Inkling model whose experts are decoded on demand from ``packed_file``.

    ``expertless_dir`` is a directory written by ``write_expertless_copy``. Nothing is fetched from the network.
    ``cache_gb`` keeps decoded experts in memory up to that size (see ``PackedExpertStore``); the values computed
    are the same with and without it.
    """
    from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

    original = modeling.Inkling2LoopSparseMoeBlock
    modeling.Inkling2LoopSparseMoeBlock = _lazy_moe_block_class(modeling)
    try:
        model = modeling.Inkling2LoopForCausalLM.from_pretrained(str(expertless_dir), dtype=dtype, local_files_only=True)
    finally:
        modeling.Inkling2LoopSparseMoeBlock = original
    store = PackedExpertStore(packed_file, cache_bytes=int(cache_gb * 2**30))
    for layer_idx, layer in enumerate(model.model.layers):
        layer.mlp.experts.bind(store, layer_idx)
    return model.to(device).eval().requires_grad_(False)
