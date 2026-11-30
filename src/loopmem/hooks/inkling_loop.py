"""Step-by-step driver for Inkling's loop: the pass map and the output layers as plain functions of the state.

The library's ``forward`` runs every pass internally. This module calls the same layers in the same order, one pass
at a time, so that the cross-pass state can be read, replaced or differentiated through (architecture notes:
``NOTES/architecture_inkling.md``; the forward being mirrored is ``Inkling2LoopTextModel.forward`` in transformers
5.24.1).

The model keeps a running sum per block instead of a residual stream. With ``b0`` the embedding and ``b1`` the sum
of the prelude block, pass k runs the core layers starting again from ``b1`` and produces the sums of the two core
blocks, ``b2[k]`` and ``b3[k]``. From pass 2 on, every core layer also reads four "messages" taken from
``(b2[k-1], b3[k-1])`` at the same position. The coda reads ``b0, b1, b2[n], b3[n]`` of the last pass.

State on the trajectory: ``S_k = [b2[k]; b3[k]]``, shape ``[batch, positions, 2 * hidden]``. ``first_pass`` is 1:
the first state is the output of pass 1, which reads no message.

Text only, no key-value cache (every call sees the whole prompt), no padding mask.
"""

from contextlib import contextmanager

import torch

from loopmem.loop import PassLoop


class InklingLoop(PassLoop):
    first_pass = 1

    def __init__(self, model, input_ids: torch.Tensor):
        from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

        self.model = model
        self.text = text = model.model
        config = text.config
        self.hidden = config.hidden_size
        loop_start, loop_end = config.loop_layer_index_start, config.loop_layer_index_end
        self.prelude, self.core, self.coda = text.layers[:loop_start], text.layers[loop_start:loop_end], text.layers[loop_end:]
        if sum(layer.is_block_boundary for layer in self.core) != 2:
            raise NotImplementedError("the state is defined for a core of exactly two blocks")

        embeds = text.embed_tokens(input_ids)
        self.position_ids = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
        mask_kwargs = {"config": config, "inputs_embeds": embeds, "attention_mask": None, "cache": None, "position_ids": self.position_ids}
        self.masks = {
            "full_attention": modeling.create_causal_mask(**mask_kwargs),
            "sliding_attention": modeling.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": modeling.create_recurrent_attention_mask(**mask_kwargs),
        }
        self.distances = {
            "full_attention": modeling.get_relative_distance(embeds, None, is_sliding=False),
            "sliding_attention": modeling.get_relative_distance(embeds, None, is_sliding=True),
        }
        self._core_input = None  # set by ``reading_prelude`` for the duration of an edit
        no_blocks = embeds.new_zeros(*embeds.shape[:-1], 0, embeds.shape[-1])
        # after the prelude: the running sum is b1, and the finished blocks are [b0]
        self.prelude_output, self.blocks_before_core = self._run(self.prelude, embeds, no_blocks)
        self.start = self._core(None)

    def _run(self, layers, hidden: torch.Tensor, blocks: torch.Tensor, previous: tuple | None = None):
        """Apply ``layers`` to the running sum ``hidden`` and the finished block sums ``blocks``, as the library does.

        A layer that opens a block first files the incoming running sum as a finished block. With ``previous``
        (``b2, b3`` of the previous pass) each layer also gets its messages.
        """
        for index, layer in enumerate(layers):
            extra = ()
            if previous is not None:
                extra = (self.text.message_input(previous[0].unsqueeze(-2), previous[1], index),)
            new_hidden = layer(
                hidden,
                blocks,
                *extra,
                attention_mask=self.masks[layer.attention_type],
                relative_distance=self.distances[layer.attention_type],
                conv_mask=self.masks["linear_attention"],
                cache=None,
                position_ids=self.position_ids,
            )
            if layer.is_block_boundary:
                blocks = torch.cat([blocks.to(hidden.device), hidden.unsqueeze(-2)], dim=-2)
            hidden = new_hidden
        return hidden, blocks

    def split(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(b2, b3)`` from a state."""
        return state[..., : self.hidden], state[..., self.hidden :]

    def _core(self, state: torch.Tensor | None) -> torch.Tensor:
        previous = None if state is None else self.split(state)
        start = self.prelude_output if self._core_input is None else self._core_input
        b3, blocks = self._run(self.core, start, self.blocks_before_core, previous)
        return torch.cat([blocks[..., -1, :], b3], dim=-1)  # the block filed inside the core is b2

    @contextmanager
    def reading_prelude(self, prelude_output: torch.Tensor):
        """For the duration, a pass starts from ``prelude_output`` instead of the prelude's own output (the block
        sum ``b1``): an edit to the depth-wise input of a pass, the reference for edits to its cross-pass input.
        The output layers go on reading the real ``b1``."""
        self._core_input = prelude_output
        try:
            yield
        finally:
            self._core_input = None

    def first_pass_state(self) -> torch.Tensor:
        """The state of pass 1, run again (under ``reading_prelude`` it is pass 1 with that input)."""
        return self._core(None)

    def step(self, state: torch.Tensor) -> torch.Tensor:
        """One pass that reads a message: ``S_{k-1} -> S_k`` for k >= 2."""
        return self._core(state)

    def readout(self, state: torch.Tensor) -> torch.Tensor:
        """Coda, final read-out, norm, unembedding and soft-cap on a state. For the state of pass k this is exactly
        the model run with k passes; for an edited state it is the model with that edit made to what the output
        layers read."""
        b2, b3 = self.split(state)
        blocks = torch.cat([self.blocks_before_core, self.prelude_output.unsqueeze(-2), b2.unsqueeze(-2)], dim=-2)
        hidden, blocks = self._run(self.coda, b3, blocks)
        final = self.text.final_input(blocks, hidden)[0]
        final = self.text.norm(final).to(self.prelude_output.dtype)
        return self.model.logit_softcap(self.model.lm_head(final).float())


@contextmanager
def reference_experts(model):
    """Run the stock model's expert layers through the library's reference loop for the duration.

    By default the library evaluates the routed experts with a grouped matrix-product kernel, which has no
    forward-mode derivative; the reference loop (``experts_implementation="eager"``) is plain linear algebra and
    gives the same values to rounding. Needed around every Jacobian-vector product on a stock model. A model from
    the low-memory loader has its own expert loop and is left as it is.
    """
    configs = {id(m.config): m.config for m in model.modules() if hasattr(m, "_is_expert_parallel") and hasattr(m, "config")}
    before = {key: config._experts_implementation for key, config in configs.items()}
    for config in configs.values():
        config._experts_implementation = "eager"
    try:
        yield
    finally:
        for key, config in configs.items():
            config._experts_implementation = before[key]


def bind(model, input_ids: torch.Tensor) -> InklingLoop:
    """Bind an ``Inkling2LoopForCausalLM`` (stock or from the low-memory loader) to a batch of token ids."""
    return InklingLoop(model, input_ids)
