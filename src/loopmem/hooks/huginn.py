"""State capture for Huginn-0125: a step-by-step driver for its recurrence.

Huginn's ``forward`` runs the whole recurrence internally, draws a fresh random initial state on every call and
returns only a normalised copy of the last state. This module drives the same model code one recurrence at a time
from a seeded initial state, so that every loop state ``h_k`` is available and runs are reproducible. Architecture
notes, including the review of the model's remote code, are in ``NOTES/architecture_huginn.md``.

Shapes: token ids ``[batch, positions]``; states and the injected prelude output ``[batch, positions, width]``.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from loopmem.loop import PassLoop

HUGINN_REPO = "tomg-group-umd/huginn-0125"
HUGINN_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"

# SHA-256 of the two code files as read and reviewed on 2026-11-24. Code that differs is not run.
REVIEWED_SHA256 = {
    "raven_modeling_minimal.py": "a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa",
    "raven_config_minimal.py": "36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278",
}


def snapshot_dir() -> Path:
    """Where the pinned revision lives in the local Hugging Face cache (whether or not it has been downloaded)."""
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / f"models--{HUGINN_REPO.replace('/', '--')}" / "snapshots" / HUGINN_REVISION


def _require_reviewed_code(directory: Path) -> None:
    for name, reviewed in REVIEWED_SHA256.items():
        found = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if found != reviewed:
            raise RuntimeError(
                f"{name} in {directory} does not match the reviewed file (sha256 {found}). "
                "Re-read the code and update NOTES/architecture_huginn.md before running it."
            )


def load_code_classes(directory: Path) -> tuple[type, type]:
    """The model's config and model classes, imported from ``directory`` only if the code is the reviewed code."""
    directory = Path(directory)
    _require_reviewed_code(directory)
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM", str(directory))
    return model_cls.config_class, model_cls


def load_model(directory: Path | None = None, dtype: torch.dtype = torch.float32, device: str = "cpu"):
    """Load the pinned weights with the reviewed code. Nothing is fetched from the network."""
    directory = snapshot_dir() if directory is None else Path(directory)
    _, model_cls = load_code_classes(directory)
    model = model_cls.from_pretrained(str(directory), torch_dtype=dtype, local_files_only=True, low_cpu_mem_usage=True)
    return model.to(device).eval().requires_grad_(False)  # analysis only: weights are constants


@dataclass
class Trajectory:
    states: torch.Tensor  # [num_steps + 1, batch, positions, width]; states[0] is the initial state
    injected: torch.Tensor  # prelude output, re-injected at every recurrence


def _rotary(model, positions: int) -> torch.Tensor:
    return model.freqs_cis[:, :positions]


def embed(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Prelude output for the prompt: the vector that is re-injected at every recurrence."""
    with torch.no_grad():
        hidden = model.transformer.wte(input_ids.to(model.transformer.wte.weight.device))
        if model.emb_scale != 1:
            hidden = hidden * model.emb_scale
        rotary = _rotary(model, input_ids.shape[1])
        block_idx = torch.tensor(-1, dtype=torch.long)
        for block in model.transformer.prelude:
            block_idx += 1
            hidden = block(hidden, rotary, block_idx, None, None)
    return hidden


def initial_state(model, injected: torch.Tensor, seed: int) -> torch.Tensor:
    """A seeded draw from the distribution the model's own ``initialize_state`` uses (truncated normal at 3 sigma).

    Drawn on the CPU in float32 whatever the model runs on and in, then moved: a seed names the same initial state
    on every device, and in half precision that state rounded."""
    std = model.config.init_values["std"]
    state = torch.empty(injected.shape, dtype=torch.float32)
    torch.nn.init.trunc_normal_(
        state, mean=0.0, std=std, a=-3 * std, b=3 * std, generator=torch.Generator().manual_seed(seed)
    )
    return (state * model.emb_scale).to(injected.device, injected.dtype)


def core_step(
    model, state: torch.Tensor, injected: torch.Tensor, step: int = 0, forward_ad: bool = False
) -> torch.Tensor:
    """One recurrence: adapter on ``[state; injected]`` then the core blocks.

    Reverse-mode gradients with respect to ``state`` work as is. Forward-mode products (``torch.func.jvp``) need
    ``forward_ad=True``: PyTorch's fused CPU attention kernel has no forward-mode rule, so the step is then run with
    the plain matmul-softmax attention backend. That is the same function to float round-off.
    """
    args = (state, injected, _rotary(model, state.shape[1]), None, None, torch.tensor(1, dtype=torch.long), step)
    if forward_ad:
        with sdpa_kernel(SDPBackend.MATH):
            out, _ = model.core_block_forward(*args)
    else:
        out, _ = model.core_block_forward(*args)
    return out


def run_trajectory(
    model, input_ids: torch.Tensor, num_steps: int, seed: int = 0, initial: torch.Tensor | None = None
) -> Trajectory:
    """Run ``num_steps`` recurrences and keep every state. ``initial`` overrides the seeded initial state."""
    injected = embed(model, input_ids)
    state = initial_state(model, injected, seed) if initial is None else initial
    states = [state]
    with torch.no_grad():
        for step in range(num_steps):
            state = core_step(model, state, injected, step)
            states.append(state)
    return Trajectory(states=torch.stack(states), injected=injected)


def coda_logits(model, state: torch.Tensor) -> torch.Tensor:
    """Coda lens: the model's own output path (final norm, coda blocks, final norm, head) applied to a raw state."""
    with torch.no_grad():
        return model.predict_from_latents(state).logits


def logit_lens(model, state: torch.Tensor) -> torch.Tensor:
    """Logit lens: final norm and head only, skipping the coda blocks."""
    with torch.no_grad():
        return model.lm_head(model.transformer.ln_f(state)).float()


@dataclass
class HuginnLoop(PassLoop):
    """Huginn bound to one batch of prompts, behind the interface every probe and intervention is written against.

    The trajectory is ``x_0, x_1, ...`` with ``x_0`` the seeded initial state (``first_pass`` is 0). ``forward_ad``
    switches the step to the attention backend that supports forward-mode products (see ``core_step``).
    """

    model: torch.nn.Module
    injected: torch.Tensor
    start: torch.Tensor
    first_pass: int = 0
    forward_ad: bool = False

    def step(self, state: torch.Tensor) -> torch.Tensor:
        return core_step(self.model, state, self.injected, forward_ad=self.forward_ad)

    def readout(self, state: torch.Tensor) -> torch.Tensor:
        return coda_logits(self.model, state)


def bind(model, input_ids: torch.Tensor, seed: int = 0, start: torch.Tensor | None = None, forward_ad: bool = False) -> HuginnLoop:
    """Bind the model to a batch of prompts. ``seed`` fixes the initial state; ``start`` overrides it."""
    injected = embed(model, input_ids)
    state = initial_state(model, injected, seed) if start is None else start
    return HuginnLoop(model, injected, state, forward_ad=forward_ad)

