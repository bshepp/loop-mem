"""Phase 3, forward-only steps on Inkling (NOTES/plan_revision_proposal.md, Phase 3 steps 1-4 and 5 in part).

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_phase3 configs/<run>.yaml

For every prompt: the states ``S_1..S_n`` of the cross-pass channel with the channel quantities (reader weights,
gates, routing), the per-pass metrics of the restated section 5, the output of the model at every pass count
(``readout(S_k)`` is exactly the model run with k passes) and, for some prompts, the message-necessity test.

Message necessity: pass k+1 reads, instead of its own messages, (a) the mean message of each reader over a set of
prompts, for all four readers and for each of query / key / value / mlp alone, (b) the messages another prompt
produces at the same positions, (c) no message, which makes the pass a repeat of pass 1, so the output is exactly
that of the model with n - k passes and costs nothing extra. Reported as KL from the clean output and top-1 agreement.

Depth reference (config ``depth_reference: true``, on the same prompts): each pass in turn starts from the mean
prelude output instead of its own, the scale against which message necessity is read.

Positions (config section ``positions``, on the prompts that get the necessity test): the mean message at the
first position, at punctuation and at repeated tokens only, next to random sets of as many other positions.

Runs on the device the config names (``model.device``): the model, the states and every intermediate tensor live
there, and what is saved is moved to the CPU first. Means and donor states are moved to the device where they are
used.

Resumable: one ``.npz`` (per-position arrays, and full states at a seeded subsample of positions) and one ``.json``
(summaries) per prompt; a prompt whose json exists is skipped. Anything at a pass count other than the shipped one is
extrapolation for Inkling 2 Mini and is labelled so in the record.
"""

import json
import platform
import random
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from loopmem.hooks import inkling_loop
from loopmem.hooks.inkling import rms_normalise
from loopmem.hooks.inkling_capture import READERS, continue_from, run_recorded, step_recorded
from loopmem.runs.common import file_sha256, git_commit, log, memory_line, require_memory

VARIANTS = ("mean_all",) + tuple(f"mean_{r}" for r in READERS) + ("other_prompt",)


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def device_of(model) -> torch.device:
    return next(model.parameters()).device


def pass_metrics(states: torch.Tensor, hidden: int) -> dict:
    """Step sizes between consecutive states, per position. ``states`` is ``[passes, positions, 2 * hidden]``.

    For the whole state and for each block sum: relative step and angular step ``1 - cos`` (rows: passes 2..n), the
    norm of every state, and the cosine between consecutive updates (rows: passes 3..n).
    """
    parts = {"state": states, "b2": states[..., :hidden], "b3": states[..., hidden:]}
    out = {}
    for name, x in parts.items():
        x = x.double()
        norms = torch.linalg.vector_norm(x, dim=-1)
        delta = x[1:] - x[:-1]
        out[f"{name}_norm"] = norms
        out[f"{name}_relative_step"] = torch.linalg.vector_norm(delta, dim=-1) / norms[:-1]
        out[f"{name}_angular_step"] = 1 - (x[1:] * x[:-1]).sum(-1) / (norms[1:] * norms[:-1])
        if delta.shape[0] > 1:
            sizes = torch.linalg.vector_norm(delta, dim=-1)
            out[f"{name}_update_cosine"] = (delta[1:] * delta[:-1]).sum(-1) / (sizes[1:] * sizes[:-1]).clamp_min(1e-300)
    return {k: v.cpu().numpy() for k, v in out.items()}


def decode_metrics(log_probs: list[torch.Tensor], input_ids: torch.Tensor, answer_id: int | None) -> dict:
    """What the model outputs at each pass count. ``log_probs[k-1]`` is ``[positions, vocabulary]`` for k passes.

    Computed one pass count at a time: with a vocabulary of 200k, one stack of every pass count's distribution for
    a prompt of 800 tokens is 4 GB in float64, and the device that holds the model has little to spare."""
    last = log_probs[-1]
    last_p = last.exp()
    out = {
        # KL(previous || this), as ``loopmem.metrics.trajectory.kl_consecutive``: [passes - 1, positions]
        "kl_from_previous_pass_count": torch.stack([(a.exp() * (a - b)).sum(-1) for a, b in zip(log_probs[:-1], log_probs[1:])]),
        "kl_to_last_pass_count": torch.stack([(last_p * (last - x)).sum(-1) for x in log_probs[:-1]]),  # KL(last || k)
        "top1": torch.stack([x.argmax(-1) for x in log_probs]),
        "entropy": torch.stack([-(x.exp() * x).sum(-1) for x in log_probs]),
        "next_token_nll": torch.stack([-x[:-1].gather(-1, input_ids[1:, None])[:, 0] for x in log_probs]),
    }
    if answer_id is not None:
        out["answer_probability"] = torch.stack([x[-1, answer_id].exp() for x in log_probs])
        out["answer_is_top1"] = torch.stack([x[-1].argmax(-1) == answer_id for x in log_probs])
    return {k: v.cpu().numpy() for k, v in out.items()}


def messages_from_state(loop, state: torch.Tensor) -> torch.Tensor:
    """The messages every core layer's four readers take from a state: ``[core_layers, batch, positions, 4, hidden]``."""
    b2, b3 = loop.split(state)
    return torch.stack([loop.text.message_input(b2.unsqueeze(-2), b3, layer).float() for layer in range(len(loop.core))])


def output_effect(clean: torch.Tensor, edited: torch.Tensor) -> dict:
    """KL from the clean output to the edited one and top-1 agreement, per position (log-probabilities in)."""
    return {
        "kl": (clean.exp() * (clean - edited)).sum(-1).cpu().numpy(),
        "top1_same": (clean.argmax(-1) == edited.argmax(-1)).cpu().numpy(),
    }


@torch.no_grad()
def necessity(loop, states: torch.Tensor, log_probs: list[torch.Tensor], mean_messages: dict, donor_states: torch.Tensor | None) -> dict:
    """The message-necessity test for every pass that reads a message. ``mean_messages[k]`` is
    ``[core_layers, 4, hidden]``: the mean message read by pass k+1. Returns ``{variant: {k: effect}}`` with k the
    pass whose state is replaced as a source; ``no_message`` needs no run."""
    n = states.shape[0]
    clean = log_probs[-1]
    out: dict = {variant: {} for variant in VARIANTS + ("no_message",)}

    def run_with(k: int, edit) -> torch.Tensor:
        last = continue_from(loop, states[k - 1], k, n, edit)
        return torch.log_softmax(loop.readout(last)[0].double(), dim=-1)

    for k in range(1, n):
        out["no_message"][k] = output_effect(clean, log_probs[n - k - 1])
        mean = mean_messages.get(k)
        if mean is not None:
            mean = mean.to(states)

            def replace(readers):
                def edit(messages, layer):
                    edited = messages.clone()
                    for r in readers:
                        edited[..., r, :] = mean[layer, r].to(messages.dtype)
                    return edited

                return edit

            out["mean_all"][k] = output_effect(clean, run_with(k, replace(range(len(READERS)))))
            for r, name in enumerate(READERS):
                out[f"mean_{name}"][k] = output_effect(clean, run_with(k, replace([r])))
        if donor_states is not None:
            donor_messages = messages_from_state(loop, donor_states[k - 1].to(states))
            out["other_prompt"][k] = output_effect(clean, run_with(k, lambda messages, layer: donor_messages[layer].to(messages.dtype)))
    return {variant: by_k for variant, by_k in out.items() if by_k}


@torch.no_grad()
def depth_reference(loop, states: torch.Tensor, log_probs: list[torch.Tensor], mean_prelude: torch.Tensor) -> dict:
    """The scale against which message necessity is read (plan revision, Phase 3 step 10): the same replacement made
    to what a pass reads from the prelude. Pass k, for every k, starts from the mean prelude output (``[hidden]``,
    over prompts and positions) at every position after the first; the other passes and the output layers read the
    real one. Returns ``{k: effect}`` with k the pass that reads the replacement.

    A pass reads the prompt through this channel alone, so the effect is expected to be large. It says how much
    output there is to lose at one pass; the message-necessity numbers say how much of that the cross-pass channel
    carries.
    """
    n = states.shape[0]
    replaced = loop.prelude_output.clone()
    replaced[:, 1:] = mean_prelude.to(replaced)
    out = {}
    for k in range(1, n + 1):
        with loop.reading_prelude(replaced):
            state = loop.first_pass_state() if k == 1 else loop.step(states[k - 2])
        last = continue_from(loop, state, k, n) if k < n else state
        out[k] = output_effect(log_probs[-1], torch.log_softmax(loop.readout(last)[0].double(), dim=-1))
    return out


def shared_experts(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Share of the experts in ``a`` that ``b`` also chose at the same layer and position:
    ``[core_layers, 1, positions, top_k]`` in, ``[core_layers, positions]`` out."""
    return (a[:, 0, :, :, None] == b[:, 0, :, None, :]).any(-1).float().mean(-1).numpy()


@torch.no_grad()
def routing_tests(loop, states: torch.Tensor, records: list[dict], log_probs: list[torch.Tensor], mean_messages: dict) -> dict:
    """Routing interventions (plan revision, Phase 3 step 5), on one prompt.

    ``forced``: every pass after the first is made to use (a) the experts pass 1 chose at the same layer and
    position, (b) as a control, its own experts moved one position along: routing of the right kind in the wrong
    place. Reported as KL from the clean output and top-1 agreement, per position.

    ``message``: for every pass that reads a message, the experts it chooses when the message to the expert
    layers alone (``mean_mlp``), or to all four readers (``mean_all``), is replaced by the mean message: the share
    of those experts that the unedited pass chose, and that pass 1 chose. With no message at all the pass is a
    repeat of pass 1, so its routing is that of pass 1; ``clean`` gives the unedited pass against pass 1.
    """
    n = states.shape[0]
    clean = log_probs[-1]
    first = records[0]["experts"]
    out: dict = {"forced": {}, "message": {"clean": {}, "mean_mlp": {}, "mean_all": {}}}

    forced = {
        "pass1_experts": {k: first for k in range(2, n + 1)},
        "own_experts_one_position_along": {k: torch.roll(records[k - 1]["experts"], 1, dims=2) for k in range(2, n + 1)},
    }
    for variant, by_pass in forced.items():
        edited, _ = run_recorded(loop, n, forced_experts=by_pass)
        out["forced"][variant] = output_effect(clean, torch.log_softmax(loop.readout(edited[-1])[0].double(), dim=-1))

    mlp = READERS.index("mlp")
    for k in range(1, n):
        own = records[k]["experts"]  # of pass k+1
        out["message"]["clean"][k] = {"shared_with_pass1": shared_experts(own, first)}
        mean = mean_messages.get(k)
        if mean is None:
            continue
        mean = mean.to(states)

        def replace(readers):
            def edit(messages, layer):
                edited = messages.clone()
                for r in readers:
                    edited[..., r, :] = mean[layer, r].to(messages.dtype)
                return edited

            return edit

        for variant, readers in (("mean_mlp", [mlp]), ("mean_all", range(len(READERS)))):
            _, record = step_recorded(loop, states[k - 1], k, message_edit=replace(readers))
            out["message"][variant][k] = {"shared_with_clean": shared_experts(record["experts"], own), "shared_with_pass1": shared_experts(record["experts"], first)}
    out["message"] = {variant: by_k for variant, by_k in out["message"].items() if by_k}
    return out


def position_classes(input_ids: list[int], pieces: list[str]) -> dict[str, list[int]]:
    """Low-information positions of a prompt (plan revision, Phase 3 step 8). ``pieces`` is the text of each token.

    ``first``: position 0. ``punctuation``: the token's text is punctuation only. ``repeat``: the token is the same
    as the one before it (filler). A position is put in the first class that fits, in that order.
    """
    out: dict[str, list[int]] = {"first": [0], "punctuation": [], "repeat": []}
    for t in range(1, len(input_ids)):
        text = pieces[t].strip()
        if text and all(ch in string.punctuation for ch in text):
            out["punctuation"].append(t)
        elif input_ids[t] == input_ids[t - 1]:
            out["repeat"].append(t)
    return out


@torch.no_grad()
def ablate_at(loop, states: torch.Tensor, mean: torch.Tensor, k: int, positions: list[int]) -> torch.Tensor:
    """Log-probabilities of the output when pass k+1 reads the mean message (all four readers) at ``positions``
    only and its own messages everywhere else. ``mean`` is ``[core_layers, 4, hidden]``."""
    index = torch.tensor(positions, dtype=torch.long, device=states.device)

    def edit(messages, layer):
        edited = messages.clone()
        edited[:, index] = mean[layer].to(messages)
        return edited

    last = continue_from(loop, states[k - 1], k, states.shape[0], edit)
    return torch.log_softmax(loop.readout(last)[0].double(), dim=-1)


@torch.no_grad()
def position_tests(loop, states: torch.Tensor, log_probs: list[torch.Tensor], mean_messages: dict, classes: dict, n_controls: int, seed: int) -> dict:
    """Do later tokens depend on what low-information positions carry between passes? (Phase 3 step 8)

    For each class of positions and each pass that reads a message: the messages at those positions alone are
    replaced by the mean message, and the output is scored at the positions after the first ablated one that are
    not themselves ablated. Next to it, ``n_controls`` random sets of as many other positions (never the first or
    the last position of the prompt), scored the same way. A class with no position is left out; one that leaves
    too few other positions gets no controls.

    The model is causal and its tokenizer adds no start token, so the state at the first position depends on the
    first token and on nothing after it. An effect there shows that later tokens rely on what that one token
    leaves at its position, not that anything about the rest of the prompt is stored there.
    """
    n, t = states.shape[0], states.shape[2]
    clean = log_probs[-1]
    rng = random.Random(seed)

    def effect(k: int, positions: list[int]) -> dict:
        scored = [p for p in range(min(positions) + 1, t) if p not in positions]
        if not scored:
            return {"positions": positions, "scored_positions": 0, "kl_mean": None, "top1_same": None}
        edited = ablate_at(loop, states, mean_messages[k].to(states), k, positions)
        kl = (clean.exp() * (clean - edited)).sum(-1)[scored]
        same = (clean.argmax(-1) == edited.argmax(-1))[scored]
        return {"positions": positions, "scored_positions": len(scored), "kl_mean": float(kl.mean()), "top1_same": float(same.double().mean())}

    out: dict = {}
    for name, positions in classes.items():
        if not positions:
            continue
        others = [p for p in range(1, t - 1) if p not in positions]
        draws = [sorted(rng.sample(others, len(positions))) for _ in range(n_controls)] if len(others) >= len(positions) else []
        out[name] = {}
        for k in range(1, n):
            if k in mean_messages:
                out[name][f"read_by_pass{k + 1}"] = {"candidate": effect(k, list(positions)), "controls": [effect(k, draw) for draw in draws]}
    return out


def fit_donor(donor: torch.Tensor, positions: int) -> torch.Tensor:
    """Another prompt's states laid over ``positions`` positions: cut if longer, repeated cyclically if shorter."""
    index = torch.arange(positions, device=donor.device) % donor.shape[2]
    return donor[:, :, index]


def sample_positions(prompt_id: str, n_positions: int, rate: float, seed: int) -> np.ndarray:
    """Positions of this prompt whose full states are kept: an independent draw per position at ``rate``, fixed by
    the prompt id and the seed (not by the order prompts are run in)."""
    rng = np.random.default_rng([seed, *prompt_id.encode("utf-8")])
    return np.nonzero(rng.random(n_positions) < rate)[0]


@torch.no_grad()
def analyse_prompt(
    model, prompt: dict, cfg: dict, mean_messages: dict | None, donor_states: torch.Tensor | None, answer_id: int | None, positions_test: bool = True
) -> tuple:
    """Everything recorded for one prompt. Returns ``(record, arrays, states)``: json summaries, per-position numpy
    arrays, and the states ``[passes, 1, positions, 2 * hidden]`` (kept by the caller only as a donor).
    ``positions_test`` false leaves out the test of low-information positions, which is most of the cost."""
    c = cfg["capture"]
    ids = torch.tensor(prompt["input_ids"], device=device_of(model))[None]
    t0 = time.time()
    loop = inkling_loop.bind(model, ids)
    states, passes = run_recorded(loop, c["passes"], coordinates=c["coordinates"])
    seconds_passes = time.time() - t0
    t0 = time.time()
    logits = [loop.readout(state)[0] for state in states]
    log_probs = [torch.log_softmax(x.double(), dim=-1) for x in logits]
    hidden = loop.hidden
    positions = ids.shape[1]

    arrays = {f"metric/{k}": v for k, v in pass_metrics(states[:, 0], hidden).items()}
    arrays.update({f"decode/{k}": v for k, v in decode_metrics(log_probs, ids[0], answer_id).items()})
    arrays["experts"] = torch.stack([p["experts"][:, 0] for p in passes]).numpy().astype(np.int16)  # [passes, layers, positions, k]
    arrays["experts_top1"] = torch.stack([p["top1"][:, 0] for p in passes]).numpy().astype(np.int16)  # [passes, layers, positions]
    for key in ("beta3", "keep", "gain", "message_share", "keep_at", "gain_at"):
        if key in passes[-1]:
            arrays[f"channel/{key}"] = torch.stack([p[key][:, :, 0] for p in passes[1:]]).numpy().astype(np.float32)
    # the tracked coordinates of the RMS-normalised block sums, and of the prelude output
    b2, b3 = loop.split(states[:, 0])
    arrays["coordinate/b2"] = rms_normalise(b2.float())[..., c["coordinates"]].cpu().numpy()
    arrays["coordinate/b3"] = rms_normalise(b3.float())[..., c["coordinates"]].cpu().numpy()
    arrays["coordinate/b1"] = rms_normalise(loop.prelude_output[0].float())[..., c["coordinates"]].cpu().numpy()
    kept = sample_positions(prompt["id"], positions, c["state_sample_rate"], c["seed"])
    arrays["sample/positions"] = kept.astype(np.int32)
    arrays["sample/states"] = states[:, 0, kept].float().cpu().numpy()
    arrays["sample/b1"] = loop.prelude_output[0, kept].float().cpu().numpy()

    # routing: share of a pass's experts that the previous pass also chose at the same layer and position
    experts = arrays["experts"]
    shared = (experts[1:, :, :, :, None] == experts[:-1, :, :, None, :]).any(-1).mean(-1)  # [passes - 1, layers, positions]
    arrays["routing/shared_with_previous_pass"] = shared.astype(np.float32)

    record = {
        "id": prompt["id"],
        "category": prompt["category"],
        "n_tokens": positions,
        "passes": c["passes"],
        "seconds": {"passes": round(seconds_passes, 2), "decode": round(time.time() - t0, 2)},
        "last_position_top1_by_pass_count": [int(x) for x in arrays["decode/top1"][:, -1]],
        "mean_over_positions": {
            key: np.asarray(arrays[key], dtype=float)[..., 1:].mean(-1).tolist() if arrays[key].shape[-1] == positions else None
            for key in ("metric/state_relative_step", "metric/state_angular_step", "decode/kl_from_previous_pass_count", "routing/shared_with_previous_pass")
        },
        "reader_weight_on_block3": arrays["channel/beta3"].mean(-1).tolist() if "channel/beta3" in arrays else None,
        "message_share": arrays["channel/message_share"].mean(-1).tolist() if "channel/message_share" in arrays else None,
    }
    if "decode/answer_probability" in arrays:
        record["answer_probability_by_pass_count"] = arrays["decode/answer_probability"].tolist()
        record["answer_is_top1_by_pass_count"] = arrays["decode/answer_is_top1"].tolist()
    if cfg.get("verify"):
        t0 = time.time()
        configured = model.config.loop_num_passes
        model.config.loop_num_passes = c["passes"]
        try:
            reference = model(input_ids=ids, use_cache=False).logits[0]
        finally:
            model.config.loop_num_passes = configured
        record["library_forward_max_abs_logit_difference"] = float((reference.float() - logits[-1].float()).abs().max())
        record["seconds"]["library_forward"] = round(time.time() - t0, 2)
    if mean_messages is not None or donor_states is not None:
        t0 = time.time()
        donor = None if donor_states is None else fit_donor(donor_states, positions)
        result = necessity(loop, states, log_probs, mean_messages or {}, donor)
        for variant, by_k in result.items():
            for k, effect in by_k.items():
                arrays[f"necessity/{variant}/read_by_pass{k + 1}/kl"] = effect["kl"]
                arrays[f"necessity/{variant}/read_by_pass{k + 1}/top1_same"] = effect["top1_same"]
        record["necessity"] = {
            variant: {
                f"read_by_pass{k + 1}": {"kl_mean": float(e["kl"][1:].mean()), "kl_last_position": float(e["kl"][-1]), "top1_same": float(e["top1_same"][1:].mean())}
                for k, e in by_k.items()
            }
            for variant, by_k in result.items()
        }
        record["seconds"]["necessity"] = round(time.time() - t0, 2)
    if mean_messages is not None:
        t0 = time.time()
        result = routing_tests(loop, states, passes, log_probs, mean_messages)
        record["routing"] = {"forced": {}, "message": {}}
        for variant, effect in result["forced"].items():
            arrays[f"routing/forced/{variant}/kl"] = effect["kl"]
            arrays[f"routing/forced/{variant}/top1_same"] = effect["top1_same"]
            record["routing"]["forced"][variant] = {
                "kl_mean": float(effect["kl"][1:].mean()), "kl_last_position": float(effect["kl"][-1]), "top1_same": float(effect["top1_same"][1:].mean())
            }  # fmt: skip
        for variant, by_k in result["message"].items():
            record["routing"]["message"][variant] = {}
            for k, shares in by_k.items():
                for key, value in shares.items():
                    arrays[f"routing/message/{variant}/read_by_pass{k + 1}/{key}"] = value.astype(np.float32)
                record["routing"]["message"][variant][f"read_by_pass{k + 1}"] = {key: float(value[:, 1:].mean()) for key, value in shares.items()}
        record["seconds"]["routing"] = round(time.time() - t0, 2)
    if mean_messages is not None and cfg.get("depth_reference") and 0 in mean_messages:
        t0 = time.time()
        record["depth_reference"] = {}
        for k, effect in depth_reference(loop, states, log_probs, mean_messages[0]).items():
            arrays[f"depth/mean/read_by_pass{k}/kl"] = effect["kl"]
            arrays[f"depth/mean/read_by_pass{k}/top1_same"] = effect["top1_same"]
            record["depth_reference"][f"read_by_pass{k}"] = {
                "kl_mean": float(effect["kl"][1:].mean()), "kl_last_position": float(effect["kl"][-1]), "top1_same": float(effect["top1_same"][1:].mean())
            }  # fmt: skip
        record["seconds"]["depth_reference"] = round(time.time() - t0, 2)
    if mean_messages is not None and positions_test and cfg.get("positions") and prompt.get("position_classes"):
        t0 = time.time()
        record["positions"] = position_tests(loop, states, log_probs, mean_messages, prompt["position_classes"], cfg["positions"]["controls"], cfg["positions"]["seed"])
        record["seconds"]["positions"] = round(time.time() - t0, 2)
    return record, arrays, states


@torch.no_grad()
def mean_messages_over(model, prompts: list[dict], passes: int) -> dict:
    """Mean message per reader over all positions (first position left out) of the given prompts:
    ``{k: [core_layers, 4, hidden]}`` for the messages read by pass k+1. Under key 0: the mean prelude output over
    the same positions, ``[hidden]``, which is what every pass reads through the depth-wise channel. Returned on the
    CPU, whatever device the model is on."""
    sums: dict = {}
    count = 0
    for prompt in prompts:
        loop = inkling_loop.bind(model, torch.tensor(prompt["input_ids"], device=device_of(model))[None])
        states = loop.run(passes)
        sums[0] = sums.get(0, 0) + loop.prelude_output[0, 1:].double().sum(0)
        for k in range(1, passes):
            messages = messages_from_state(loop, states[k - 1])[:, 0, 1:]  # [layers, positions - 1, 4, hidden]
            sums[k] = sums.get(k, 0) + messages.double().sum(1)
        count += len(prompt["input_ids"]) - 1
    return {k: (v / count).float().cpu() for k, v in sums.items()}


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        value = float(x)
        return None if value != value or value in (float("inf"), float("-inf")) else float(f"{value:.6g}")
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def select_prompts(cfg: dict, tokenizer) -> list[dict]:
    """Up to ``per_category`` prompts per category within the token limit, in rounds of one per category.
    ``categories``, if given, restricts the run to those.

    With ``ids`` the run is those prompts, in that order, and nothing is drawn. An id may end in ``@n``: the
    prompt cut to its first ``n`` tokens, which is a prompt in its own right for a causal model (the record keeps
    the id as written, which is also a file name, and the length it was cut from)."""
    import random

    c = cfg["prompts"]
    wanted = {}
    for item in c.get("ids") or []:
        name, _, cut = item.partition("@")
        wanted[name] = (item, int(cut) if cut else None)
    by_category: dict[str, list] = {}
    named: dict[str, dict] = {}
    for line in Path(c["file"]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if c.get("categories") and row["category"] not in c["categories"]:
            continue
        if wanted and row["id"] not in wanted:
            continue
        row["input_ids"] = tokenizer.encode(row["text"], add_special_tokens=True)
        if wanted:
            row["id"], cut = wanted[row["id"]]
            if cut is not None and len(row["input_ids"]) > cut:
                row["cut_from_tokens"], row["input_ids"] = len(row["input_ids"]), row["input_ids"][:cut]
            named[row["id"]] = row
        if cfg.get("positions"):
            row["position_classes"] = position_classes(row["input_ids"], [tokenizer.decode([i]) for i in row["input_ids"]])
        if len(row["input_ids"]) <= c["max_tokens"]:
            by_category.setdefault(row["category"], []).append(row)
    if wanted:
        missing = [item for item, _ in wanted.values() if item not in named or len(named[item]["input_ids"]) > c["max_tokens"]]
        if missing:
            raise ValueError(f"prompts not in {c['file']} or over the token limit: {missing}")
        return [named[item] for item, _ in wanted.values()]
    rng = random.Random(c["seed"])
    chosen = {k: rng.sample(v, min(c["per_category"], len(v))) for k, v in by_category.items()}
    return [v[i] for i in range(c["per_category"]) for v in chosen.values() if i < len(v)]


def load_model(cfg: dict):
    """The model by the loader the config names: ``lazy`` (expert weights decoded on demand; for machines that
    cannot hold the stock model) or ``stock``. Returns ``(model, tokenizer, description)``."""
    import transformers
    from transformers import AutoTokenizer

    from loopmem.hooks import inkling

    transformers.logging.set_verbosity_error()
    m = cfg["model"]
    dtype = getattr(torch, m["dtype"])
    snapshot = inkling.snapshot_dir(m["repo"], m["revision"])
    if m["loader"] == "lazy":
        slim = Path(m["slim_dir"])
        if not (slim / "model.safetensors").exists():
            inkling.write_expertless_copy(snapshot, slim)
        model = inkling.load_lazy(slim, inkling.checkpoint_file(snapshot), dtype=dtype, device=m["device"], cache_gb=m.get("expert_cache_gb", 0.0))
        return model, AutoTokenizer.from_pretrained(str(slim)), "expert weights decoded on demand to float32 from the native checkpoint"
    # the model class by name: the checkpoint's config is the composite one, which AutoModelForCausalLM does not map
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    model = Inkling2LoopForCausalLM.from_pretrained(str(snapshot), dtype=dtype).to(m["device"]).eval().requires_grad_(False)
    description = f"stock transformers, weights cast to {m['dtype']}"
    if m.get("adapter"):  # a fine-tuned loop block (Phase 5): the shipped weights plus what loopmem.runs.inkling_finetune trained
        from loopmem.hooks import inkling_lora

        meta = inkling_lora.load_adapter(model, Path(m["adapter"]))
        if meta.get("register") or meta.get("carry"):
            raise ValueError("this adapter was trained with a register or a carry: the runners that use the plain driver would not run the model it belongs to")
        description += f"; with the adapter {m['adapter']} (sha256 {file_sha256(Path(m['adapter']))}, {meta.get('steps_done')} steps): NOT the shipped model"
    return model, AutoTokenizer.from_pretrained(str(snapshot)), description


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    commit = git_commit()
    out_dir = Path(cfg["output_dir"])
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    model, tokenizer, loaded_as = load_model(cfg)
    prompts = select_prompts(cfg, tokenizer)
    c, shipped = cfg["capture"], cfg["model"]["shipped_passes"]
    manifest = {
        "run_id": cfg["run_id"],
        "config": config_path,
        "config_sha256": file_sha256(Path(config_path)),
        "git_commit": commit,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"],
        "capture": cfg["capture"],
        "loaded_as": loaded_as,
        "prompt_file_sha256": file_sha256(Path(cfg["prompts"]["file"])),
        "prompts": [{"id": p["id"], "category": p["category"], "n_tokens": len(p["input_ids"])} for p in prompts],
        # a checkpoint that saw several pass counts in training says so in its config (``model.training_note``)
        "extrapolation": cfg["model"].get("training_note")
        or f"the checkpoint was trained at {shipped} passes; every quantity at another pass count is out of distribution",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "device": str(device_of(model)),
            "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(prompts)} prompts, {sum(len(p['input_ids']) for p in prompts)} tokens, {c['passes']} passes")
    log(memory_line())
    floor = cfg.get("memory_floor_gb", 0)  # the run ends itself, between prompts, when the machine has less left

    n = cfg["necessity"]
    means_file = out_dir / "raw" / "message_means.npz"
    if means_file.exists():
        loaded = np.load(means_file)
        mean_messages = {int(k): torch.from_numpy(loaded[k]) for k in loaded.files}
    else:
        mean_messages = mean_messages_over(model, prompts[: n["mean_from_prompts"]], c["passes"])
        np.savez(means_file, **{str(k): v.numpy() for k, v in mean_messages.items()})
    log(f"mean messages from {min(n['mean_from_prompts'], len(prompts))} prompts. {memory_line()}")

    tested: dict[str, int] = {}
    positioned: dict[str, int] = {}
    for path in (out_dir / "prompts").glob("*.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        if "necessity" in r:
            tested[r["category"]] = tested.get(r["category"], 0) + 1
        if "positions" in r:
            positioned[r["category"]] = positioned.get(r["category"], 0) + 1
    positions_per_category = (cfg.get("positions") or {}).get("prompts_per_category", n["prompts_per_category"])
    donor = None
    for index, prompt in enumerate(prompts):
        target = out_dir / "prompts" / f"{prompt['id']}.json"
        if target.exists():
            continue
        require_memory(floor)
        answer_id = tokenizer.encode(prompt["answer"], add_special_tokens=False)[0] if prompt.get("answer") else None
        wants = tested.get(prompt["category"], 0) < n["prompts_per_category"]
        with_positions = wants and positioned.get(prompt["category"], 0) < positions_per_category
        record, arrays, states = analyse_prompt(model, prompt, cfg, mean_messages if wants else None, donor if wants else None, answer_id, with_positions)
        if wants:
            tested[prompt["category"]] = tested.get(prompt["category"], 0) + 1
        if "positions" in record:
            positioned[prompt["category"]] = positioned.get(prompt["category"], 0) + 1
        donor = states
        np.savez_compressed(out_dir / "raw" / f"{prompt['id']}.npz", **arrays)
        target.write_text(json.dumps(to_jsonable(record)), encoding="utf-8", newline="\n")
        log(f"[{index + 1}/{len(prompts)}] {prompt['id']} ({record['n_tokens']} tokens): {sum(record['seconds'].values()):.0f}s. {memory_line()}")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
