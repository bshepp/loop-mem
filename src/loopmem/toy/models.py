"""Toy looped transformers with the same input / loop / output structure as the two real models (Phase 1; D27).

All three share an embedding (one table per input field, plus positions), pre-norm causal transformer layers, a
prelude, a coda and an unembedding. They differ in what happens between prelude and coda:

``iter`` (Huginn-like)
    ``x_0`` is seeded noise. ``x_k = n(Core(Adapter([x_{k-1}; e])))`` where ``e`` is the prelude output and ``n`` is a
    parameter-free RMS normalisation. The coda reads ``x_n``. State on the trajectory: ``x_k``.

``msg`` (Inkling-like)
    Every pass restarts from the prelude output ``b1`` and runs the core layers over a residual stream. The first
    half of the core layers is "block 2", the second half "block 3"; ``b2[k]`` and ``b3[k]`` are the sums of what each
    block added in pass k. From pass 2 on, the input of core layer ``l`` is merged with a message
    ``m = beta_2 n(b2[k-1]) + beta_3 n(b3[k-1])`` (``beta`` a softmax over a learned query's scores, at the same
    position) by a low-rank gate: ``x' = (1 - tanh(F z)) * x + tanh(G z) * m``, ``z = P [n(x); n(m)]``.
    Pass 1 has no message and no gate. The coda reads ``b1 + b2[n] + b3[n]``. State: ``S_k = [b2[k]; b3[k]]``.

``untied``
    A plain transformer with ``n_prelude + untied_passes * n_core + n_coda`` distinct layers. Pseudo-pass states are
    the residual stream after the prelude and after each group of ``n_core`` layers.

Attention is written out by hand so that forward-mode differentiation works on every device.

Two optional mechanisms for Phase 5 (inducing memory; NOTES/decisions.md D101), off by default:

``register`` (r > 0)
    The last r coordinates of the residual space are a protected register: they are set to zero in the prelude's
    output and again in what the coda reads. The input layers cannot write them and the output layers cannot read
    them; the core layers can do both, within a pass and, through the state, from one pass to the next.

``carry``
    An explicit gated residual between passes. The state a pass has computed, ``new``, is merged with the state
    before it: ``g * old + (1 - g) * new`` with ``g = sigmoid(U P [n(old); n(new)] + c)`` per coordinate (``P`` of
    low rank, ``U`` zero and ``c`` negative at the start, so the gate begins nearly closed and the same everywhere).
    In ``msg`` the first pass has no state before it and is not gated.
"""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ToyConfig:
    arch: str  # "iter", "msg" or "untied"
    field_sizes: tuple[int, ...]
    n_classes: int
    seq_len: int
    local_attention: bool = False  # each position attends to itself and its predecessor only
    outer_attention: bool = True  # False: prelude and coda layers have no attention, so only the core moves information
    core_attention: str = "all"  # "last": only the last layer of the core attends, so a pass can do one lookup
    d_model: int = 96
    n_heads: int = 4
    mlp_ratio: int = 4
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    gate_rank: int = 8  # msg only
    init_state_std: float = 1.0  # iter only
    untied_passes: int = 6  # untied only
    register: int = 0  # protected coordinates (the last ones of the residual space); 0: none
    carry: bool = False  # an explicit gated residual between passes

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "ToyConfig":
        values = dict(values)
        values["field_sizes"] = tuple(values["field_sizes"])
        return cls(**values)


@dataclass
class Output:
    logits: torch.Tensor  # [batch, positions, classes]
    states: torch.Tensor  # [states, batch, positions, state_dim]; see each model for what a state is


def rms_normalise(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_normalise(x) * self.weight


class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, positions, dim = x.shape
        q, k, v = self.qkv(x).view(batch, positions, 3, self.n_heads, dim // self.n_heads).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(dim // self.n_heads)
        weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(batch, positions, dim))


class Layer(nn.Module):
    def __init__(self, cfg: ToyConfig, attention: bool = True):
        super().__init__()
        self.norm_attn, self.norm_mlp = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads) if attention else None
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.mlp_ratio * cfg.d_model), nn.GELU(), nn.Linear(cfg.mlp_ratio * cfg.d_model, cfg.d_model)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.attn is not None:
            x = x + self.attn(self.norm_attn(x), mask)
        return x + self.mlp(self.norm_mlp(x))


def core_layer_attends(cfg: ToyConfig, index: int) -> bool:
    """Whether core layer ``index`` (0-based within a pass) has attention."""
    if cfg.core_attention == "all":
        return True
    if cfg.core_attention == "last":
        return index == cfg.n_core - 1
    raise ValueError(f"unknown core_attention {cfg.core_attention!r}")


class _Base(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.cfg = cfg
        self.field_embeddings = nn.ModuleList(nn.Embedding(size, cfg.d_model) for size in cfg.field_sizes)
        self.position_embedding = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.final_norm = RMSNorm(cfg.d_model)
        self.unembed = nn.Linear(cfg.d_model, cfg.n_classes)
        index = torch.arange(cfg.seq_len)
        offset = index[:, None] - index[None, :]  # how far back position j lies from position i
        allowed = (offset >= 0) & (offset <= 1) if cfg.local_attention else offset >= 0
        self.register_buffer("mask", allowed, persistent=False)
        if not 0 <= cfg.register < cfg.d_model:
            raise ValueError("the register must leave some of the residual space to the input and the output")
        visible = torch.ones(cfg.d_model)
        visible[cfg.d_model - cfg.register :] = 0.0
        self.register_buffer("visible", visible, persistent=False)  # 0 on the protected coordinates

    def embed(self, fields: torch.Tensor) -> torch.Tensor:
        x = self.position_embedding.weight[: fields.shape[1]]
        for f, table in enumerate(self.field_embeddings):
            x = x + table(fields[..., f])
        return x

    def _mask(self, x: torch.Tensor) -> torch.Tensor:
        return self.mask[: x.shape[1], : x.shape[1]]

    def _run(self, layers, x: torch.Tensor) -> torch.Tensor:
        mask = self._mask(x)
        for layer in layers:
            x = layer(x, mask)
        return x

    def _unembed(self, x: torch.Tensor) -> torch.Tensor:
        return self.unembed(self.final_norm(x))


class CarryGate(nn.Module):
    """``g * old + (1 - g) * new``: how much of each coordinate of the previous state is kept. ``blocks`` is the
    number of equal parts of the state that are normalised separately before the gate looks at them."""

    def __init__(self, dim: int, rank: int, blocks: int = 1, initial: float = -2.0):
        super().__init__()
        self.blocks = blocks
        self.project = nn.Linear(2 * dim, rank, bias=False)
        self.up = nn.Linear(rank, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.constant_(self.up.bias, initial)

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([rms_normalise(part) for part in x.chunk(self.blocks, dim=-1)], dim=-1)

    def forward(self, old: torch.Tensor, new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.up(self.project(torch.cat([self._normalise(old), self._normalise(new)], dim=-1))))
        return g * old + (1 - g) * new, g


class IterModel(_Base):
    def __init__(self, cfg: ToyConfig):
        super().__init__(cfg)
        self.prelude = nn.ModuleList(Layer(cfg, cfg.outer_attention) for _ in range(cfg.n_prelude))
        self.core = nn.ModuleList(Layer(cfg, core_layer_attends(cfg, i)) for i in range(cfg.n_core))
        self.coda = nn.ModuleList(Layer(cfg, cfg.outer_attention) for _ in range(cfg.n_coda))
        self.adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.carry_gate = CarryGate(cfg.d_model, cfg.gate_rank) if cfg.carry else None

    def encode(self, fields: torch.Tensor) -> torch.Tensor:
        """Prelude output ``e``: re-injected at every pass. The protected register is left empty."""
        return self._run(self.prelude, self.embed(fields)) * self.visible

    def initial_state(self, e: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        """Noise ``x_0``. With a seed it is generated on the CPU, so it is the same on every device."""
        if seed is None:
            noise = torch.randn_like(e)
        else:
            noise = torch.randn(e.shape, generator=torch.Generator().manual_seed(seed), dtype=e.dtype).to(e.device)
        return noise * self.cfg.init_state_std

    def step(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """One pass: ``x_{k-1} -> x_k``."""
        new = self._run(self.core, self.adapter(torch.cat([x, e], dim=-1)))
        if self.carry_gate is not None:
            new = self.carry_gate(x, new)[0]
        return rms_normalise(new)

    def readout(self, x: torch.Tensor, e: torch.Tensor | None = None) -> torch.Tensor:
        """Coda and unembedding applied to a state (the coda lens; exact for the last state). The coda does not
        read the protected register."""
        return self._unembed(self._run(self.coda, x * self.visible))

    def forward(self, fields: torch.Tensor, n_passes: int, seed: int | None = None, x0: torch.Tensor | None = None) -> Output:
        e = self.encode(fields)
        x = self.initial_state(e, seed) if x0 is None else x0
        states = [x]
        for _ in range(n_passes):
            x = self.step(x, e)
            states.append(x)
        return Output(self.readout(x, e), torch.stack(states))


class MessageGate(nn.Module):
    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.project = nn.Linear(2 * dim, rank, bias=False)
        self.keep = nn.Linear(rank, dim, bias=False)  # F: how much of the layer's own input to give up
        self.admit = nn.Linear(rank, dim, bias=False)  # G: how much of the message to let in

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.project(torch.cat([rms_normalise(x), rms_normalise(message)], dim=-1))
        kappa, gamma = torch.tanh(self.keep(z)), torch.tanh(self.admit(z))
        return (1 - kappa) * x + gamma * message, kappa, gamma


class MsgModel(_Base):
    def __init__(self, cfg: ToyConfig):
        super().__init__(cfg)
        if cfg.n_core < 2:
            raise ValueError("msg needs at least two core layers: one per block")
        self.prelude = nn.ModuleList(Layer(cfg, cfg.outer_attention) for _ in range(cfg.n_prelude))
        self.core = nn.ModuleList(Layer(cfg, core_layer_attends(cfg, i)) for i in range(cfg.n_core))
        self.coda = nn.ModuleList(Layer(cfg, cfg.outer_attention) for _ in range(cfg.n_coda))
        self.readers = nn.Parameter(torch.randn(cfg.n_core, cfg.d_model))  # one learned query per core layer
        self.gates = nn.ModuleList(MessageGate(cfg.d_model, cfg.gate_rank) for _ in range(cfg.n_core))
        self.carry_gate = CarryGate(2 * cfg.d_model, cfg.gate_rank, blocks=2) if cfg.carry else None

    @property
    def block2_layers(self) -> int:
        return self.cfg.n_core // 2

    def encode(self, fields: torch.Tensor) -> torch.Tensor:
        """Prelude output ``b1``: every pass starts from it. The protected register is left empty."""
        return self._run(self.prelude, self.embed(fields)) * self.visible

    def split(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.cfg.d_model
        return state[..., :d], state[..., d:]

    def read_message(self, layer: int, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Message for one core layer from the previous pass's state, and the reader's weights on the two blocks."""
        blocks = torch.stack([rms_normalise(b) for b in self.split(state)], dim=-2)  # [..., 2, d]
        beta = (blocks @ self.readers[layer] / math.sqrt(self.cfg.d_model)).softmax(dim=-1)  # [..., 2]
        return (beta[..., None] * blocks).sum(dim=-2), beta

    def _pass(self, b1: torch.Tensor, previous: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
        mask = self._mask(b1)
        stream = b1
        sums = [torch.zeros_like(b1), torch.zeros_like(b1)]
        info = {"beta": [], "kappa": [], "gamma": []}
        for index, layer in enumerate(self.core):
            layer_input = stream
            if previous is not None:
                message, beta = self.read_message(index, previous)
                layer_input, kappa, gamma = self.gates[index](stream, message)
                info["beta"].append(beta), info["kappa"].append(kappa), info["gamma"].append(gamma)
            added = layer(layer_input, mask) - layer_input
            stream = stream + added
            block = 0 if index < self.block2_layers else 1
            sums[block] = sums[block] + added
        return torch.cat(sums, dim=-1), {k: torch.stack(v) for k, v in info.items() if v}

    def first_pass(self, b1: torch.Tensor) -> torch.Tensor:
        """``S_1``: the pass that reads no message."""
        return self._pass(b1, None)[0]

    def step(self, state: torch.Tensor, b1: torch.Tensor, return_info: bool = False):
        """One pass that reads a message: ``S_{k-1} -> S_k`` for k >= 2."""
        new_state, info = self._pass(b1, state)
        if self.carry_gate is not None:
            new_state, info["carry"] = self.carry_gate(state, new_state)
        return (new_state, info) if return_info else new_state

    def readout(self, state: torch.Tensor, b1: torch.Tensor) -> torch.Tensor:
        """Coda and unembedding on ``b1 + b2 + b3``. Decoding ``S_k`` is exactly running the model with k passes.
        The coda does not read the protected register."""
        b2, b3 = self.split(state)
        return self._unembed(self._run(self.coda, (b1 + b2 + b3) * self.visible))

    def forward(self, fields: torch.Tensor, n_passes: int) -> Output:
        b1 = self.encode(fields)
        state = self.first_pass(b1)
        states = [state]
        for _ in range(n_passes - 1):
            state = self.step(state, b1)
            states.append(state)
        return Output(self.readout(state, b1), torch.stack(states))


class UntiedModel(_Base):
    def __init__(self, cfg: ToyConfig):
        super().__init__(cfg)
        if cfg.register or cfg.carry:
            raise ValueError("the untied baseline has no loop: no register and no carry")
        n_layers = cfg.n_prelude + cfg.untied_passes * cfg.n_core + cfg.n_coda


        def attends(i: int) -> bool:
            if cfg.n_prelude <= i < n_layers - cfg.n_coda:
                return core_layer_attends(cfg, (i - cfg.n_prelude) % cfg.n_core)
            return cfg.outer_attention

        self.layers = nn.ModuleList(Layer(cfg, attends(i)) for i in range(n_layers))

    def forward(self, fields: torch.Tensor) -> Output:
        cfg, mask = self.cfg, self.mask[: fields.shape[1], : fields.shape[1]]
        x = self.embed(fields)
        states = []
        for index, layer in enumerate(self.layers):
            x = layer(x, mask)
            in_core = index + 1 - cfg.n_prelude
            if 0 <= in_core <= cfg.untied_passes * cfg.n_core and in_core % cfg.n_core == 0:
                states.append(x)
        return Output(self._unembed(x), torch.stack(states))


def build_model(cfg: ToyConfig) -> nn.Module:
    return {"iter": IterModel, "msg": MsgModel, "untied": UntiedModel}[cfg.arch](cfg)


def register_basis(cfg: ToyConfig) -> torch.Tensor:
    """The protected register as orthonormal rows in the state space of the loop: ``[r, d]`` for ``iter``,
    ``[2r, 2d]`` for ``msg`` (the register coordinates of both block sums). Empty when there is no register."""
    d, r = cfg.d_model, cfg.register
    copies = 2 if cfg.arch == "msg" else 1
    basis = torch.zeros(copies * r, copies * d)
    for c in range(copies):
        for i in range(r):
            basis[c * r + i, c * d + d - r + i] = 1.0
    return basis


def loop_parameters(model: nn.Module) -> list[str]:
    """Names of the parameters of the loop block: the core layers and what carries state between passes. The
    embeddings, the prelude, the coda and the unembedding are not among them."""
    prefixes = ("core.", "adapter.", "readers", "gates.", "carry_gate.")
    return [name for name, _ in model.named_parameters() if name.startswith(prefixes)]
