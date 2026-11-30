"""Record and edit what crosses between passes of Inkling's loop, pass by pass.

Built on the step-by-step driver (``inkling_loop.InklingLoop``). While a pass runs, forward hooks on the library's
own modules record

- ``beta3``: for each of the 4 x (core layers) cross-pass readers, the weight it puts on block 3 of the previous
  pass (the weight on block 2 is one minus it): ``m = (1 - beta3) n(b2) + beta3 n(b3)``;
- ``keep`` and ``gain``: for each of the gates that merge a message into a layer input, ``x' = keep * x + gain * m``
  with ``keep = 1 - tanh(F z)`` and ``gain = tanh(G z)``; recorded as means over coordinates, optionally also at
  chosen coordinates, with ``message_share = |gain * m| / (|keep * x| + |gain * m|)``;
- ``experts``: the expert indices each core layer's router selected (unordered, as the router returns them), and
  ``top1``: the one among them with the highest selection score.

The same hooks can change what a pass reads: ``message_edits`` replaces the messages built from the previous pass's
state (per reader, so one of query / key / value / mlp can be changed alone), and ``forced_experts`` makes the routers
of a pass use given experts, with weights recomputed from that pass's own scores.

Recorded reader weights are those of the unedited state. Nothing is recorded for the prelude or the coda.
"""

import torch

from loopmem.hooks.inkling_loop import InklingLoop

READERS = ("query", "key", "value", "mlp")
GATES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")


def gate_values(gate, hidden_states: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(keep, gain)`` of one message gate for its two inputs, as the gate computes them."""
    x, m = hidden_states.float(), message.float()
    z = torch.cat([gate.norm(x), gate.norm(m)], dim=-1)
    z = gate.down_proj(z.to(gate.down_proj.weight.dtype)).float()
    return 1 - torch.tanh(gate.forget_gate_proj(z)), torch.tanh(gate.message_gate_proj(z))


def reader_weights(message_input, b2: torch.Tensor, b3: torch.Tensor, layer: int) -> torch.Tensor:
    """Weight on block 3 for the four readers of one core layer: ``[4, batch, positions]``.

    ``b2`` is ``[batch, positions, 1, hidden]`` and ``b3`` ``[batch, positions, hidden]``, as the library passes them.
    """
    stacked = message_input.norm(torch.cat([b2, b3.unsqueeze(-2)], dim=-2).float())  # [batch, positions, 2, hidden]
    query = message_input.query[layer].float()  # [4, hidden]
    logits = torch.einsum("rh,btsh->rbts", query, stacked) * stacked.shape[-1] ** -0.5
    return torch.softmax(logits, dim=-1)[..., 1]


class _Recorder:
    """Forward hooks on the message reader, the message gates and the routers of the core, for one pass at a time."""

    def __init__(self, loop: InklingLoop, coordinates: list[int] | tuple = ()):
        self.core = list(loop.core)
        self.batch, self.positions = loop.prelude_output.shape[:2]
        self.coordinates = list(coordinates)
        self.per_reader = ("keep", "gain", "message_share") + (("keep_at", "gain_at") if self.coordinates else ())
        self.current: dict = {}
        self.handles = [loop.text.message_input.register_forward_hook(self._message_hook)]
        for i, layer in enumerate(self.core):
            self.handles.append(layer.mlp.gate.register_forward_hook(self._router_hook(i)))
            self.handles += [getattr(layer, name).register_forward_hook(self._gate_hook(i, r)) for r, name in enumerate(GATES)]

    def _message_hook(self, module, args, output):
        current = self.current
        if current.get("inside_edit"):  # an edit may call the message reader itself (e.g. on another prompt's state)
            return None
        b2, b3, layer = args
        current["beta3"][layer] = reader_weights(module, b2, b3, layer).cpu()
        edit = current["message_edit"]
        if edit is None:
            return None
        current["inside_edit"] = True
        try:
            return edit(output, layer)
        finally:
            current["inside_edit"] = False

    def _gate_hook(self, layer: int, reader: int):
        def hook(module, args, output):
            current = self.current
            keep, gain = gate_values(module, *args)
            kept = torch.linalg.vector_norm(keep * args[0].float(), dim=-1)
            passed = torch.linalg.vector_norm(gain * args[1].float(), dim=-1)
            current["keep"][layer][reader] = keep.mean(-1).cpu()
            current["gain"][layer][reader] = gain.mean(-1).cpu()
            current["message_share"][layer][reader] = (passed / (kept + passed)).cpu()
            if self.coordinates:
                current["keep_at"][layer][reader] = keep[..., self.coordinates].cpu()
                current["gain_at"][layer][reader] = gain[..., self.coordinates].cpu()

        return hook

    def _router_hook(self, layer: int):
        def hook(module, args, output):
            logits, weights, indices = output
            forced = self.current["forced"]
            scores = module.score_fn(logits)
            if forced is not None:
                indices = forced[layer].reshape(-1, forced.shape[-1]).to(indices.device)
                weights = scores.gather(1, indices)
                weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * module.routed_scaling_factor
            # the router returns its choices unordered: the first choice is the one with the highest selection score
            selection = (scores + module.e_score_correction_bias).gather(1, indices)
            top1 = indices.gather(1, selection.argmax(dim=-1, keepdim=True))
            self.current["experts"][layer] = indices.reshape(self.batch, self.positions, -1).cpu()
            self.current["top1"][layer] = top1.reshape(self.batch, self.positions).cpu()
            return None if forced is None else (logits, weights, indices)

        return hook

    def begin(self, message_edit=None, forced=None) -> None:
        """Call before a pass: what it records starts empty, and it runs with this message edit and forced routing."""
        self.current.clear()
        self.current.update(
            beta3=[None] * len(self.core),
            experts=[None] * len(self.core),
            top1=[None] * len(self.core),
            message_edit=message_edit,
            forced=forced,
            **{key: [[None] * len(GATES) for _ in self.core] for key in self.per_reader},
        )

    def record(self, k: int, read_a_message: bool) -> dict:
        """Call after a pass: what the hooks saw during it."""
        record = {"pass": k, "experts": torch.stack(self.current["experts"]), "top1": torch.stack(self.current["top1"])}
        if read_a_message:
            record["beta3"] = torch.stack(self.current["beta3"])
            for key in self.per_reader:
                record[key] = torch.stack([torch.stack(row) for row in self.current[key]])
        return record

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


@torch.no_grad()
def run_recorded(
    loop: InklingLoop,
    n_passes: int,
    edits: dict | None = None,
    message_edits: dict | None = None,
    forced_experts: dict | None = None,
    coordinates: list[int] | tuple = (),
) -> tuple[torch.Tensor, list[dict]]:
    """Run ``n_passes`` passes with recording. Returns the states exactly as ``loop.run`` does and one record per pass.

    - ``edits[k]``: function of the state of pass k; pass k+1 reads its result (as in ``PassLoop.run``).
    - ``message_edits[k]``: function ``(messages, core_layer) -> messages`` applied to the messages pass k+1 reads;
      ``messages`` is ``[batch, positions, 4, hidden]`` in the order of ``READERS``.
    - ``forced_experts[k]``: ``[core_layers, batch, positions, top_k]`` expert indices that pass k must use.
    - ``coordinates``: state coordinates at which ``keep`` and ``gain`` are also kept one by one.
    """
    edits, message_edits, forced_experts = edits or {}, message_edits or {}, forced_experts or {}
    recorder = _Recorder(loop, coordinates)
    states, records = [], []
    try:
        state = None
        for k in range(1, n_passes + 1):
            recorder.begin(message_edits.get(k - 1), forced_experts.get(k))
            if k == 1:
                state = loop._core(None)
            else:
                state = loop.step(edits[k - 1](state) if k - 1 in edits else state)
            states.append(state)
            records.append(recorder.record(k, read_a_message=k > 1))
    finally:
        recorder.close()
    return torch.stack(states), records


@torch.no_grad()
def step_recorded(
    loop: InklingLoop, state: torch.Tensor, k: int, message_edit=None, forced_experts=None, coordinates: list[int] | tuple = ()
) -> tuple[torch.Tensor, dict]:
    """One recorded pass: pass k+1 reading ``state`` as the state of pass k. Returns its state and its record.

    Arguments as for one pass of ``run_recorded``: ``message_edit`` acts on the messages this pass reads,
    ``forced_experts`` on the routing of this pass.
    """
    recorder = _Recorder(loop, coordinates)
    try:
        recorder.begin(message_edit, forced_experts)
        new_state = loop.step(state)
        return new_state, recorder.record(k + 1, read_a_message=True)
    finally:
        recorder.close()


@torch.no_grad()
def continue_from(loop: InklingLoop, state: torch.Tensor, k: int, n_passes: int, message_edit=None) -> torch.Tensor:
    """The state of pass ``n_passes`` when the run goes on from ``state``, taken as the state of pass k.

    ``message_edit`` (``(messages, core_layer) -> messages``) is applied to the messages pass k+1 reads; later passes
    read their messages unedited. Nothing is recorded.
    """
    current = {"edit": message_edit, "inside": False}

    def hook(module, args, output):
        if current["edit"] is None or current["inside"]:
            return None
        current["inside"] = True
        try:
            return current["edit"](output, args[2])
        finally:
            current["inside"] = False

    handle = loop.text.message_input.register_forward_hook(hook)
    try:
        for _ in range(k + 1, n_passes + 1):
            state = loop.step(state)
            current["edit"] = None
    finally:
        handle.remove()
    return state
