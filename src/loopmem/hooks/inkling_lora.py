"""Adapters for fine-tuning Inkling's loop block and nothing else (Phase 5, item 4; NOTES/decisions.md D103).

What is trained, all of it inside the core layers (``loop_layer_index_start`` to ``loop_layer_index_end``):

- low-rank adapters (LoRA) on the four linear maps of every core layer's attention: the query, key, value and
  output projections. ``W x`` becomes ``W x + (alpha / r) B A x`` with ``B`` zero at the start, so the adapted
  model begins as the shipped one;
- the cross-pass machinery itself, updated directly: the message readers (one learned query per core layer and
  input) and the message gates of the core layers, which are low-rank by construction.

Everything else stays as shipped: embeddings, prelude, coda, read-out, unembedding, and inside the core layers
the experts, their router, the norms and the convolutions.

``parts`` restricts the trainable set to one of the two (``("adapters",)`` or ``("gates",)``), to see which of
them a result needs (NOTES/decisions.md D111).

An adapter is saved as the tensors that were trained plus what is needed to put them back (``save_adapter``,
``load_adapter``).
"""

from pathlib import Path

import torch
from torch import nn

ATTENTION_LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj")
GATES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
PARTS = ("adapters", "gates")


class LoRALinear(nn.Module):
    """A frozen linear map plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features, dtype=torch.float32) / rank**0.5)
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        self.in_features, self.out_features, self.bias = base.in_features, base.out_features, base.bias

    @property
    def weight(self) -> torch.Tensor:  # code that asks a linear map for its dtype or device reads this
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (x.to(self.lora_a.dtype) @ self.lora_a.T) @ self.lora_b.T
        return self.base(x) + (self.scale * update).to(x.dtype)


def core_layers(model) -> list:
    text = model.model
    return list(text.layers[text.config.loop_layer_index_start : text.config.loop_layer_index_end])


def attach(model, rank: int, alpha: float, seed: int = 0, parts: tuple | list = PARTS) -> list[str]:
    """Freeze the model, wrap the attention linears of the core layers in LoRA, and make the adapters, the message
    readers and the core layers' message gates trainable (or only the ``parts`` named). Returns the names of the
    trainable parameters."""
    if not parts or set(parts) - set(PARTS):
        raise ValueError(f"parts must be taken from {PARTS}")
    if any(isinstance(module, LoRALinear) for module in model.modules()):
        raise ValueError("this model already has adapters")
    model.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    for layer in core_layers(model):
        if "adapters" in parts:
            for name in ATTENTION_LINEARS:
                projection = getattr(layer.self_attn, name)
                wrapped = LoRALinear(projection.linear, rank, alpha)
                with torch.no_grad():
                    wrapped.lora_a.copy_(torch.randn(wrapped.lora_a.shape, generator=generator) / rank**0.5)
                projection.linear = wrapped.to(projection.linear.weight.device)
        if "gates" in parts:
            for name in GATES:
                getattr(layer, name).requires_grad_(True)
    if "gates" in parts:
        model.model.message_input.requires_grad_(True)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_a.requires_grad_(True)
            module.lora_b.requires_grad_(True)
    return [name for name, param in model.named_parameters() if param.requires_grad]


def trainable(model) -> list[nn.Parameter]:
    return [param for param in model.parameters() if param.requires_grad]


def adapter_state(model) -> dict[str, torch.Tensor]:
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}


def save_adapter(path: Path, model, meta: dict) -> None:
    """``meta`` must hold ``rank`` and ``alpha``; anything else in it is kept as a record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "state": adapter_state(model)}, path)


def load_adapter(model, path: Path) -> dict:
    """Put a saved adapter onto a freshly loaded model. Returns the adapter's ``meta``. An adapter trained with a
    carry brings its carry gate (``model.carry_gate``); one trained with a register or a carry is the model it was
    trained as only when run through ``loopmem.hooks.inkling_induce`` with ``meta["register"]`` and that gate."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    names = attach(model, blob["meta"]["rank"], blob["meta"]["alpha"], parts=blob["meta"].get("parts", PARTS))
    if blob["meta"].get("carry"):
        from loopmem.hooks import inkling_induce

        inkling_induce.attach_carry(model)
        names = [name for name, param in model.named_parameters() if param.requires_grad]
    if set(names) != set(blob["state"]):
        raise ValueError(f"{path} does not fit this model: {sorted(set(names) ^ set(blob['state']))[:6]}")
    own = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in blob["state"].items():
            own[name].copy_(value.to(own[name].device, own[name].dtype))
    model.requires_grad_(False)
    return blob["meta"]
