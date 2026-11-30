"""Toy tasks with exact ground truth at every step (LOOPMEM.md Phase 1; NOTES/decisions.md D27).

Every position of a sequence carries several integer *fields*; a model embeds each field with its own table and adds
the embeddings. Field value 0 means "this position has no value in this field" wherever a field is optional.
``targets`` holds one class per position, ``-100`` where the position is not scored. ``truth`` holds whatever the
probes will be checked against.

Tasks:

- ``PointerTask``: an in-context table holding one random cycle through all nodes, then queries (start node, hop
  count). Answer: the node reached. Intermediates: the node after every hop.
- ``ParityTask``: running parity of a bit string. Meant to be used with local attention, so that a prefix parity can
  only arrive by rippling one position per layer.
- ``AddTask``: digit-wise addition, least significant digit first. Intermediates: the carry into each digit and the
  number of ripple steps needed to know it.
- ``CounterTask``: the target depends on how many passes the model ran: ``(start + passes) mod m`` (a cycle) or
  ``start + passes`` (an unbounded count, defined only inside the trained range).
"""

from dataclasses import dataclass, field

import torch

IGNORE = -100


@dataclass(frozen=True)
class Batch:
    fields: torch.Tensor  # [batch, positions, n_fields], int64
    targets: torch.Tensor  # [batch, positions], int64, IGNORE where unscored
    truth: dict[str, torch.Tensor] = field(default_factory=dict)


class _Task:
    """Shared behaviour: by default the target does not depend on the number of passes."""

    name: str
    field_sizes: tuple[int, ...]
    n_classes: int
    seq_len: int
    local_attention: bool = False

    def targets(self, batch: Batch, n_passes: int) -> torch.Tensor:
        return batch.targets


@dataclass(frozen=True)
class PointerTask(_Task):
    n_nodes: int = 10
    max_hops: int = 6
    n_queries: int = 4
    name: str = "ptr"

    @property
    def field_sizes(self) -> tuple[int, ...]:  # key, value, start (each node + 1 for "none"), hops (0 = none)
        return (self.n_nodes + 1, self.n_nodes + 1, self.n_nodes + 1, self.max_hops + 1)

    @property
    def n_classes(self) -> int:
        return self.n_nodes

    @property
    def seq_len(self) -> int:
        return self.n_nodes + self.n_queries

    def sample(self, batch_size: int, generator: torch.Generator, hops: int | None = None) -> Batch:
        """``hops`` fixes the hop count of every query (for interventions that pair up prompts); default: random."""
        n, q = self.n_nodes, self.n_queries
        rows = torch.arange(batch_size)[:, None]
        # one cycle through all nodes: visit the nodes in a random order and link each to the next
        order = torch.rand(batch_size, n, generator=generator).argsort(dim=1)
        perm = torch.empty(batch_size, n, dtype=torch.long)
        perm[rows, order] = order.roll(-1, dims=1)

        start = torch.randint(0, n, (batch_size, q), generator=generator)
        drawn = torch.randint(1, self.max_hops + 1, (batch_size, q), generator=generator)
        hops = drawn if hops is None else torch.full_like(drawn, hops)
        chain = [start]
        for _ in range(self.max_hops):
            chain.append(perm.gather(1, chain[-1]))
        chain = torch.stack(chain, dim=-1)  # [batch, queries, max_hops + 1]
        answer = chain.gather(-1, hops[..., None]).squeeze(-1)

        slot_keys = torch.rand(batch_size, n, generator=generator).argsort(dim=1)  # table rows in shuffled order
        fields = torch.zeros(batch_size, n + q, 4, dtype=torch.long)
        fields[:, :n, 0] = slot_keys + 1
        fields[:, :n, 1] = perm.gather(1, slot_keys) + 1
        fields[:, n:, 2] = start + 1
        fields[:, n:, 3] = hops

        targets = torch.full((batch_size, n + q), IGNORE, dtype=torch.long)
        targets[:, n:] = answer
        return Batch(fields, targets, {"perm": perm, "start": start, "hops": hops, "chain": chain, "slot_keys": slot_keys})


@dataclass(frozen=True)
class ParityTask(_Task):
    n_bits: int = 12
    name: str = "par"
    local_attention: bool = True

    @property
    def field_sizes(self) -> tuple[int, ...]:
        return (2,)

    @property
    def n_classes(self) -> int:
        return 2

    @property
    def seq_len(self) -> int:
        return self.n_bits

    def from_bits(self, bits: torch.Tensor) -> Batch:
        bits = bits.long()
        return Batch(bits[..., None], bits.cumsum(dim=1) % 2, {"bits": bits})

    def sample(self, batch_size: int, generator: torch.Generator) -> Batch:
        return self.from_bits(torch.randint(0, 2, (batch_size, self.n_bits), generator=generator))


@dataclass(frozen=True)
class AddTask(_Task):
    n_digits: int = 8
    base: int = 10
    p_propagate: float = 0.5  # share of digit pairs forced to sum to base - 1, which pass a carry on
    name: str = "add"
    local_attention: bool = True

    @property
    def field_sizes(self) -> tuple[int, ...]:
        return (self.base, self.base)

    @property
    def n_classes(self) -> int:
        return self.base

    @property
    def seq_len(self) -> int:
        return self.n_digits + 1

    def sample(self, batch_size: int, generator: torch.Generator) -> Batch:
        k, base = self.n_digits, self.base
        a = torch.randint(0, base, (batch_size, k), generator=generator)
        b = torch.randint(0, base, (batch_size, k), generator=generator)
        forced = torch.rand(batch_size, k, generator=generator) < self.p_propagate
        b = torch.where(forced, base - 1 - a, b)
        zero = torch.zeros(batch_size, 1, dtype=torch.long)
        a, b = torch.cat([a, zero], dim=1), torch.cat([b, zero], dim=1)

        carry_in = torch.zeros(batch_size, k + 1, dtype=torch.long)
        depth = torch.zeros(batch_size, k + 1, dtype=torch.long)
        digits = torch.zeros(batch_size, k + 1, dtype=torch.long)
        carry = torch.zeros(batch_size, dtype=torch.long)
        steps = torch.zeros(batch_size, dtype=torch.long)
        for i in range(k + 1):
            carry_in[:, i], depth[:, i] = carry, steps
            pair = a[:, i] + b[:, i]
            digits[:, i] = (pair + carry) % base
            steps = 1 + torch.where(pair == base - 1, steps, torch.zeros_like(steps))
            carry = (pair + carry >= base).long()
        return Batch(torch.stack([a, b], dim=-1), digits, {"a": a, "b": b, "carry_in": carry_in, "carry_depth": depth})


@dataclass(frozen=True)
class CounterTask(_Task):
    modulus: int = 5
    cyclic: bool = True
    max_passes: int = 12  # largest pass count the unbounded variant has a class for
    name: str = "cnt"

    @property
    def field_sizes(self) -> tuple[int, ...]:  # 0 = the leading position, 1.. = start value + 1
        return (self.modulus + 1,)

    @property
    def n_classes(self) -> int:
        return self.modulus if self.cyclic else self.modulus + self.max_passes

    @property
    def seq_len(self) -> int:
        return 2

    def sample(self, batch_size: int, generator: torch.Generator) -> Batch:
        start = torch.randint(0, self.modulus, (batch_size,), generator=generator)
        fields = torch.zeros(batch_size, 2, 1, dtype=torch.long)
        fields[:, 1, 0] = start + 1
        return Batch(fields, torch.full((batch_size, 2), IGNORE, dtype=torch.long), {"start": start})

    def targets(self, batch: Batch, n_passes: int) -> torch.Tensor:
        targets = torch.full_like(batch.targets, IGNORE)
        start = batch.truth["start"]
        if self.cyclic:
            targets[:, -1] = (start + n_passes) % self.modulus
        elif n_passes <= self.max_passes:
            targets[:, -1] = start + n_passes
        return targets


def make_task(name: str, **kwargs) -> _Task:
    """Task by short name: ``ptr``, ``par``, ``add``, ``cnt_mod``, ``cnt_lin``."""
    if name == "ptr":
        return PointerTask(**kwargs)
    if name == "par":
        return ParityTask(**kwargs)
    if name == "add":
        return AddTask(**kwargs)
    if name == "cnt_mod":
        return CounterTask(cyclic=True, **kwargs)
    if name == "cnt_lin":
        return CounterTask(cyclic=False, **kwargs)
    raise ValueError(f"unknown task {name!r}")
