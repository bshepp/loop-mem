"""Training and evaluation of the toy models (Phase 1).

One ``TrainSpec`` describes one model: task, architecture, how the pass count is chosen during training, seed and
optimiser settings. Data is generated fresh for every step from a seeded generator, so there is no train/test file:
evaluation draws from a different seed.

Pass-count variants:

- ``fixed``: every step uses ``n_fixed`` passes.
- ``sampled``: every step draws its pass count uniformly from ``n_min..n_max``; the target is the same at every count
  (except in the counter task, where the count is what the target is about).
- ``untied``: the untied baseline with ``n_fixed`` pseudo-passes.

Fine-tuning (Phase 5): ``init_from`` names a checkpoint whose weights the model starts from. The new model may have
a register or a carry gate the old one lacked; only a carry gate may be missing from the old weights. ``trainable``
is ``all`` or ``loop``: with ``loop`` only the loop block is updated (``loopmem.toy.models.loop_parameters``) and
the embeddings, the prelude, the coda and the unembedding stay as they were.
"""

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from loopmem.toy.models import ToyConfig, build_model, loop_parameters
from loopmem.toy.tasks import IGNORE, Batch, make_task


@dataclass(frozen=True)
class TrainSpec:
    id: str
    task: str
    arch: str  # iter, msg, untied
    variant: str  # fixed, sampled, untied
    seed: int
    task_args: dict = field(default_factory=dict)
    model_args: dict = field(default_factory=dict)
    n_fixed: int = 6
    n_min: int = 1
    n_max: int = 8
    steps: int = 4000
    batch_size: int = 128
    lr: float = 1e-3
    warmup: int = 200
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    init_from: str = ""  # checkpoint to start from; empty: random initialisation
    trainable: str = "all"  # "all" or "loop"

    def task_object(self):
        return make_task(self.task, **self.task_args)

    def model_config(self) -> ToyConfig:
        task = self.task_object()
        return ToyConfig(
            arch=self.arch,
            field_sizes=tuple(task.field_sizes),
            n_classes=task.n_classes,
            seq_len=task.seq_len,
            local_attention=task.local_attention,
            untied_passes=self.n_fixed,
            **self.model_args,
        )


def run_model(model, fields: torch.Tensor, n_passes: int, seed: int | None = None):
    """Forward with whatever arguments the architecture takes."""
    arch = model.cfg.arch
    if arch == "untied":
        return model(fields)
    if arch == "iter":
        return model(fields, n_passes=n_passes, seed=seed)
    return model(fields, n_passes=n_passes)


def to_device(batch: Batch, device) -> Batch:
    return Batch(batch.fields.to(device), batch.targets.to(device), {k: v.to(device) for k, v in batch.truth.items()})


def learning_rate(spec: TrainSpec, step: int) -> float:
    """Linear warm-up, then cosine decay to a tenth of the peak."""
    if step < spec.warmup:
        return spec.lr * (step + 1) / spec.warmup
    progress = (step - spec.warmup) / max(1, spec.steps - spec.warmup)
    return spec.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def start_from(model, checkpoint: Path) -> None:
    """Load the weights of an earlier checkpoint into ``model``. Everything the old model had must have a place in
    the new one; the only thing the new one may add is a carry gate, which keeps its initialisation."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not name.startswith("carry_gate.") for name in missing):
        raise ValueError(f"{checkpoint} does not fit this model: missing {missing}, unexpected {unexpected}")


def trainable_parameters(model, which: str) -> list:
    """The parameters that are updated; the others are frozen. ``which``: ``all`` or ``loop``."""
    if which == "all":
        return list(model.parameters())
    if which != "loop":
        raise ValueError(f"unknown trainable {which!r}")
    wanted = set(loop_parameters(model))
    for name, param in model.named_parameters():
        param.requires_grad_(name in wanted)
    return [param for name, param in model.named_parameters() if name in wanted]


def train(spec: TrainSpec, device: str = "cpu", log_every: int = 500, log=print):
    """Train one model. Returns ``(model, history)``; ``history`` is a list of dicts with step, loss and accuracy."""
    task = spec.task_object()
    torch.manual_seed(spec.seed)
    model = build_model(spec.model_config()).to(device)
    if spec.init_from:
        start_from(model, Path(spec.init_from))
    updated = trainable_parameters(model, spec.trainable)
    optimiser = torch.optim.AdamW(updated, lr=spec.lr, weight_decay=spec.weight_decay, betas=(0.9, 0.95))
    data = torch.Generator().manual_seed(spec.seed + 10_000)
    passes = torch.Generator().manual_seed(spec.seed + 20_000)
    history = []
    for step in range(spec.steps):
        if spec.variant == "sampled":
            n = int(torch.randint(spec.n_min, spec.n_max + 1, (1,), generator=passes))
        else:
            n = spec.n_fixed
        batch = to_device(task.sample(spec.batch_size, data), device)
        targets = task.targets(batch, n)
        logits = run_model(model, batch.fields, n).logits
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE)
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(spec, step)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(updated, spec.grad_clip)
        optimiser.step()
        if step % log_every == 0 or step == spec.steps - 1:
            scored = targets != IGNORE
            acc = float((logits.argmax(-1)[scored] == targets[scored]).float().mean())
            history.append({"step": step, "n_passes": n, "loss": loss.item(), "accuracy": acc})
            log(f"{spec.id} step {step:5d} n={n:2d} loss {loss.item():.4f} acc {acc:.3f}")
    return model.eval(), history


@torch.no_grad()
def accuracy(model, task, n_passes: int, *, seed: int, batch_size: int = 512, n_batches: int = 4, device: str = "cpu") -> float:
    """Share of scored positions answered correctly at ``n_passes``, on data from ``seed``. NaN if nothing is scored."""
    generator = torch.Generator().manual_seed(seed)
    right = total = 0
    for index in range(n_batches):
        batch = to_device(task.sample(batch_size, generator), device)
        targets = task.targets(batch, n_passes)
        scored = targets != IGNORE
        prediction = run_model(model, batch.fields, n_passes, seed=seed + index).logits.argmax(-1)
        right += int((prediction[scored] == targets[scored]).sum())
        total += int(scored.sum())
    return right / total if total else float("nan")


def save_checkpoint(path: Path, model, spec: TrainSpec, history: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"spec": asdict(spec), "config": model.cfg.to_dict(), "state_dict": state, "history": history}, path)


def load_checkpoint(path: Path, device: str = "cpu", dtype: torch.dtype = torch.float32):
    """Returns ``(model, spec)`` from a file written by ``save_checkpoint``."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ToyConfig.from_dict(blob["config"]))
    model.load_state_dict(blob["state_dict"])
    return model.to(device=device, dtype=dtype).eval(), TrainSpec(**blob["spec"])
