"""Building blocks of the Phase 1 battery that need a trained toy model: trajectories with reference labels, states
for probing, and the pass-resolved quantities each task's ground truth is stated in.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from loopmem.metrics.perturbation import random_perturbation
from loopmem.metrics.reference import reference_labels
from loopmem.metrics.threshold_fit import UNLABELLED, LabelledSet
from loopmem.toy.loops import Loop, bind
from loopmem.toy.tasks import Batch
from loopmem.toy.train import TrainSpec, load_checkpoint

REFERENCE_PASSES = 2048
REFERENCE_WINDOW = 64
REFERENCE_MAX_PERIOD = 16
REFERENCE_TWIN_EPS = 1e-8
WINDOW_TWIN_EPS = 1e-4  # thresholds.yaml: selection_rule.trajectory_classes.fixed_in_advance.twin_rel_eps


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@dataclass
class Loaded:
    spec: TrainSpec
    model: torch.nn.Module  # float32, as trained
    model64: torch.nn.Module  # the same weights in float64, for reference runs and Jacobians

    @property
    def task(self):
        return self.spec.task_object()


def load(checkpoint: Path) -> Loaded:
    model, spec = load_checkpoint(checkpoint)
    model64, _ = load_checkpoint(checkpoint, dtype=torch.float64)
    return Loaded(spec, model, model64)


@torch.no_grad()
def tail_of_run(loop: Loop, n_passes: int, keep: int) -> torch.Tensor:
    """The last ``keep`` states of a run to ``n_passes``, without holding the whole trajectory in memory."""
    state, tail = loop.start, deque([loop.start], maxlen=keep)
    for _ in range(loop.first_pass, n_passes):
        state = loop.step(state)
        tail.append(state)
    return torch.stack(list(tail))


@torch.no_grad()
def reference_run(loaded: Loaded, batch: Batch, seed: int, n_passes: int = REFERENCE_PASSES) -> tuple[np.ndarray, np.ndarray]:
    """Reference labels and periods, ``[prompts, positions]``, from a float64 run of ``n_passes`` with a twin."""
    keep = REFERENCE_WINDOW + REFERENCE_MAX_PERIOD + 1
    loop = bind(loaded.model64, batch.fields, seed=seed)
    nudge = random_perturbation(loop.start, REFERENCE_TWIN_EPS, generator(seed + 1))
    twin = bind(loaded.model64, batch.fields, start=loop.start + nudge)
    return reference_labels(
        tail_of_run(loop, n_passes, keep),
        tail_of_run(twin, n_passes, keep),
        window=REFERENCE_WINDOW,
        max_period=REFERENCE_MAX_PERIOD,
    )


@torch.no_grad()
def window_run(loaded: Loaded, batch: Batch, seed: int, n_passes: int) -> tuple[Loop, torch.Tensor, torch.Tensor]:
    """What the classifier will see: a float32 run and its twin, ``[states, prompts, positions, dim]`` each."""
    loop = bind(loaded.model, batch.fields, seed=seed)
    nudge = random_perturbation(loop.start, WINDOW_TWIN_EPS, generator(seed + 1))
    twin = bind(loaded.model, batch.fields, start=loop.start + nudge)
    return loop, loop.run(n_passes), twin.run(n_passes)


def labelled_sets(loaded: Loaded, split: str, *, n_prompts: int, seed: int, window_passes: int, solved: bool) -> list[LabelledSet]:
    """Trajectories of one model, one per (prompt, position), with reference labels, ready for threshold fitting.

    The unbounded counter is the one system labelled by construction: inside its trained range the scored position
    counts, so it is "drifting" there, provided the model actually learned to count (``solved``). Beyond the trained
    range that position has no label.
    """
    spec, task = loaded.spec, loaded.task
    batch = task.sample(n_prompts, generator(seed))
    labels, _ = reference_run(loaded, batch, seed)
    loop, states, twin = window_run(loaded, batch, seed, window_passes)
    flat = lambda x: x.flatten(1, 2)  # [states, prompts * positions, dim]
    if spec.task != "cnt_lin":
        return [LabelledSet(spec.id, split, flat(states), flat(twin), labels.reshape(-1), first_pass=loop.first_pass)]
    counted = np.full(n_prompts, "drifting" if solved else UNLABELLED, dtype=object)
    return [
        LabelledSet(f"{spec.id}:count", split, states[:, :, -1], twin[:, :, -1], counted, loop.first_pass, max_window=spec.n_max),
        LabelledSet(f"{spec.id}:other", split, flat(states[:, :, :-1]), flat(twin[:, :, :-1]), labels[:, :-1].reshape(-1), loop.first_pass),
    ]


@torch.no_grad()
def collect_states(loaded: Loaded, n_prompts: int, seed: int, n_passes: int, batch_size: int = 512):
    """States of every pass for fresh prompts: ``(batch, states)`` with ``states`` ``[states, prompts, positions, dim]``.

    Returns the loop's first pass index too, so callers can address states by pass.
    """
    task, model = loaded.task, loaded.model
    data = generator(seed)
    batches, chunks, first_pass = [], [], 0
    for start in range(0, n_prompts, batch_size):
        batch = task.sample(min(batch_size, n_prompts - start), data)
        loop = bind(model, batch.fields, seed=seed + start)
        chunks.append(loop.run(n_passes))
        batches.append(batch)
        first_pass = loop.first_pass
    merged = Batch(
        torch.cat([b.fields for b in batches]),
        torch.cat([b.targets for b in batches]),
        {k: torch.cat([b.truth[k] for b in batches]) for k in batches[0].truth},
    )
    return merged, torch.cat(chunks, dim=1), first_pass
