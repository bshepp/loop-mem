"""Answers, not next-token loss: does the model give the right answer with n passes? (NOTES/decisions.md D122.)

    UV_PROJECT_ENVIRONMENT=.venv-inkling uv run python -m loopmem.runs.inkling_answers configs/<run>.yaml

Everything said so far about what a pass count costs is in next-token loss on the prompt. The lab's own results
say tasks of several steps behave differently from that. The prompt set has three kinds of prompt with a known
answer that the model is asked to give at once, without writing its working out: sums, two-hop facts, and pointer
chasing. The answer measure of Phase 3 scored the first token of the answer, which is often a space or half a
number. Here the model writes: for every pass count in the config, greedy decoding of a few tokens after the
prompt, and

- **right**: the text written starts with the answer (leading white space and case ignored) and the answer ends
  there (the next character is not a letter or a digit);
- **answer loss**: the negative log-probability of the whole answer given the prompt, summed over its tokens
  (teacher forcing): a measure that moves before a whole answer flips.

The model is the one the config names: the shipped checkpoint, or the shipped checkpoint with an adapter
(``model.adapter``; a fine-tuned loop block, NOT the shipped model), or the research model. Any pass count the
model was not trained with is EXTRAPOLATION. Decoding runs the library's own forward on whole batches without a
cache: the model is causal, so padding on the right changes nothing before it.

With ``answers.format: chat`` (D126) the questions come from a file worded for the model's chat format
(``loopmem.data.chat_questions``). Each is put through the chat template as a user's message with the thinking
effort set to none, and the reply is started for the model as a plain text message, so that it answers at once.
The reply is what it writes before its first special token. Right, in that format: the reply contains the answer
as a whole word (case, accents and the commas inside numbers ignored); for a pointer chain, the first letter
standing alone in the reply is the answer. ``exact``: the reply is the answer and nothing else. Categories named
``kind-part`` are also pooled by kind.

With ``answers.cache: true`` and ``answers.first_tokens`` (D127) the model is given room to write: more tokens,
decoded with the library's key-value cache in batches of prompts of one length (no padding). ``right`` and
``exact`` are still judged on the first ``first_tokens`` tokens, the measure of D126. Added per reply: whether the
message was ended, how many tokens it has, ``in_the_end`` (the whole reply contains the answer; not judged for
pointer chains, where a reply that traces the arrows names many letters), and for a two-hop question whether the
reply names the bridge country, which the question does not.

Outputs: ``answers.jsonl`` (one line per prompt: what was written at every pass count), ``summary.json``,
``tables.md``, ``manifest.json``.
"""

import json
import platform
import re
import sys
import time
import unicodedata
from pathlib import Path

import torch
import yaml

from loopmem.runs.common import file_sha256, git_commit, log
from loopmem.runs.inkling_finetune import prompts_from
from loopmem.runs.inkling_phase3 import device_of, load_model
from loopmem.runs.toy_summary import fmt, table


def is_right(written: str, answer: str) -> bool:
    """Whether the text written gives the answer: it starts with it (white space and case ignored) and the answer
    ends there."""
    text, wanted = written.lstrip().lower(), answer.strip().lower()
    return bool(wanted) and text.startswith(wanted) and (len(text) == len(wanted) or not text[len(wanted)].isalnum())


def reply_text(written: str) -> str:
    """What the model wrote before its first special token."""
    return written.split("<|", 1)[0]


def plain(text: str) -> str:
    """Lower case, accents dropped, the commas inside numbers removed."""
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def gives(reply: str, answer: str, single_letter: bool = False) -> bool:
    """Whether a reply in the chat format gives the answer: it contains it as a whole word; for a pointer chain
    (``single_letter``) the first letter A to H standing alone in the reply is the answer."""
    if single_letter:
        found = re.search(r"(?<![A-Za-z0-9])[A-H](?![A-Za-z0-9])", reply)
        return bool(found) and found.group(0) == answer.strip()
    return re.search(r"(?<![a-z0-9])" + re.escape(plain(answer.strip())) + r"(?![a-z0-9])", plain(reply)) is not None


def chat_prompts(questions_file: str, tokenizer) -> list[dict]:
    """The questions of a file as chat prompts: the user's message through the model's chat template with the
    thinking effort at none, then the start of a plain text reply."""
    start = []
    for token in ("<|message_model|>", "<|content_text|>"):
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{token} is not one token for this tokenizer")
        start.append(ids[0])
    out = []
    for line in Path(questions_file).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        ids = tokenizer.apply_chat_template([{"role": "user", "content": row["question"]}], tokenize=True, reasoning_effort="none")
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        out.append({"id": row["id"], "category": row["category"], "input_ids": list(ids) + start, "answer": row["answer"], "answer_ids": tokenizer.encode(row["answer"], add_special_tokens=False)})
    return out


@torch.no_grad()
def write(model, batch: list[list[int]], passes: int, new_tokens: int) -> list[list[int]]:
    """Greedy decoding of ``new_tokens`` tokens after each prompt of a batch, with ``passes`` passes."""
    device = device_of(model)
    lengths = torch.tensor([len(p) for p in batch], device=device)
    ids = torch.zeros(len(batch), int(lengths.max()) + new_tokens, dtype=torch.long, device=device)
    for row, prompt in enumerate(batch):
        ids[row, : len(prompt)] = torch.tensor(prompt, device=device)
    rows = torch.arange(len(batch), device=device)
    model.config.loop_num_passes = passes
    for _ in range(new_tokens):
        logits = model(input_ids=ids[:, : int(lengths.max())]).logits
        ids[rows, lengths] = logits[rows, lengths - 1].argmax(dim=-1)
        lengths = lengths + 1
    return [ids[row, len(prompt) : len(prompt) + new_tokens].tolist() for row, prompt in enumerate(batch)]


@torch.no_grad()
def write_cached(model, batch: list[list[int]], passes: int, new_tokens: int) -> list[list[int]]:
    """Greedy decoding of ``new_tokens`` tokens with the library's key-value cache, for prompts of one length. The
    same tokens as ``write`` up to rounding (``tests/test_inkling_answers_precision.py``); the cost of a long reply
    is then one position a step."""
    ids = torch.tensor(batch, device=device_of(model))
    model.config.loop_num_passes = passes
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=new_tokens, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0)
    return out[:, ids.shape[1] :].tolist()


def reply_length(tokens: list[int], tokenizer) -> tuple[int, bool]:
    """Number of tokens written before the first special token, and whether there was one."""
    for k in range(len(tokens)):
        if "<|" in tokenizer.decode(tokens[: k + 1]):
            return k, True
    return len(tokens), False


@torch.no_grad()
def answer_loss(model, batch: list[list[int]], answers: list[list[int]], passes: int) -> list[float]:
    """Negative log-probability of each answer given its prompt, summed over the answer's tokens."""
    device = device_of(model)
    full = [p + a for p, a in zip(batch, answers)]
    ids = torch.zeros(len(full), max(len(x) for x in full), dtype=torch.long, device=device)
    for row, tokens in enumerate(full):
        ids[row, : len(tokens)] = torch.tensor(tokens, device=device)
    model.config.loop_num_passes = passes
    log_p = torch.log_softmax(model(input_ids=ids).logits.double(), dim=-1)
    out = []
    for row, (prompt, answer) in enumerate(zip(batch, answers)):
        positions = torch.arange(len(prompt) - 1, len(prompt) + len(answer) - 1, device=device)
        out.append(float(-log_p[row, positions, torch.tensor(answer, device=device)].sum()))
    return out


EXTRA = {"exact": "share_exact", "in_the_end": "share_in_the_end", "ended": "share_ended", "names_bridge": "share_names_bridge", "reply_tokens": "mean_reply_tokens"}
TITLES = {
    "share_exact": "Share of replies that are the answer and nothing else, %",
    "share_in_the_end": "Share of replies that contain the answer anywhere, % (sums and two-hop facts)",
    "share_names_bridge": "Share of replies to a two-hop question that name the bridge country, %",
    "share_ended": "Share of replies ended within the tokens written, %",
    "mean_reply_tokens": "Mean number of tokens in a reply (capped at the tokens written)",
}


def summarise(rows: list[dict], passes: list[int]) -> dict:
    out: dict = {"prompts": len(rows), "passes": passes, "by_category": {}}
    categories = sorted({r["category"] for r in rows})
    kinds = sorted({c.split("-")[0] for c in categories if "-" in c})  # ``kind-part`` categories are pooled by kind too
    for category in categories + kinds + ["all"]:
        chosen = [r for r in rows if category == "all" or r["category"] == category or (category in kinds and r["category"].split("-")[0] == category)]
        out["by_category"][category] = {
            "prompts": len(chosen),
            "share_right": {n: sum(r["by_passes"][str(n)]["right"] for r in chosen) / len(chosen) for n in passes},
            "answer_loss": {n: sum(r["by_passes"][str(n)]["answer_loss"] for r in chosen) / len(chosen) for n in passes},
        }
        for key, name in EXTRA.items():  # measures only some runs or some kinds of question have
            having = [r for r in chosen if key in r["by_passes"][str(passes[0])]]
            if having:
                out["by_category"][category][name] = {n: sum(r["by_passes"][str(n)][key] for r in having) / len(having) for n in passes}
    return out


def tables(summary: dict, note: str, chat: bool = False) -> str:
    passes = summary["passes"]
    rule = (
        "Chat format: the question as a user's message, thinking effort none, the reply started as plain text. Right: the reply (greedy) contains the answer as a whole word; "
        "for a pointer chain the first letter standing alone is the answer."
        if chat
        else "Right: the text the model writes after the prompt (greedy) starts with the answer."
    )
    text = (
        "# Right answers by number of passes\n\nGenerated by `loopmem.runs.inkling_answers`. "
        f"**{note}** {summary['prompts']} prompts with a known answer, none of them in any fine-tuning data. {rule} "
        "Answer loss: negative log-probability of the whole answer, nats.\n\n## Share of answers right, %\n\n"
    )
    text += table(["category", "prompts", *(f"{n}" for n in passes)], [[c, e["prompts"], *(fmt(100 * e["share_right"][str(n)], 1) for n in passes)] for c, e in summary["by_category"].items()])
    for name, title in TITLES.items():
        having = {c: e for c, e in summary["by_category"].items() if name in e}
        if having:
            scale, digits = (1, 1) if name.startswith("mean") else (100, 1)
            text += f"\n## {title}\n\n"
            text += table(["category", *(f"{n}" for n in passes)], [[c, *(fmt(scale * e[name][str(n)], digits) for n in passes)] for c, e in having.items()])
    text += "\n## Answer loss, nats\n\n"
    text += table(["category", "prompts", *(f"{n}" for n in passes)], [[c, e["prompts"], *(fmt(e["answer_loss"][str(n)], 3) for n in passes)] for c, e in summary["by_category"].items()])
    return text


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    c = cfg["answers"]
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    model, tokenizer, loaded_as = load_model(cfg)
    chat = c.get("format") == "chat"
    if chat:
        prompts = chat_prompts(c["questions_file"], tokenizer)
        bridges = {json.loads(line)["id"]: json.loads(line).get("meta", {}).get("bridge") for line in Path(c["questions_file"]).read_text(encoding="utf-8").splitlines()}
    else:
        prompts = prompts_from(c["ids_file"], cfg["prompts"]["file"], tokenizer, c["max_tokens"])
        texts = {json.loads(line)["id"]: json.loads(line) for line in Path(cfg["prompts"]["file"]).read_text(encoding="utf-8").splitlines()}
        for prompt in prompts:
            prompt["answer"] = texts[prompt["id"].partition("@")[0]]["answer"]
            prompt["answer_ids"] = tokenizer.encode(prompt["answer"], add_special_tokens=False)
    shipped = cfg["model"]["shipped_passes"]
    note = cfg["model"].get("training_note") or f"EXTRAPOLATION: the checkpoint was trained at {shipped} passes; every other pass count is out of distribution."
    manifest = {
        "run_id": cfg["run_id"], "config": config_path, "config_sha256": file_sha256(Path(config_path)), "git_commit": git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": cfg["model"], "loaded_as": loaded_as, "answers": c, "questions_sha256": file_sha256(Path(c["questions_file"] if chat else c["ids_file"])),
        "prompt_file_sha256": None if chat else file_sha256(Path(cfg["prompts"]["file"])), "tokens_per_prompt": [min(len(p["input_ids"]) for p in prompts), max(len(p["input_ids"]) for p in prompts)],
        "prompts": len(prompts), "extrapolation": note,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "host": {"platform": platform.platform(), "device": str(device_of(model)), "gpu": torch.cuda.get_device_name(0) if device_of(model).type == "cuda" else None},
    }  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    configured = model.config.loop_num_passes
    order = sorted(prompts, key=lambda p: len(p["input_ids"]))
    rows = {p["id"]: {"id": p["id"], "category": p["category"], "answer": p["answer"], "by_passes": {}} for p in prompts}
    first = c.get("first_tokens", c["new_tokens"])
    if c.get("cache"):  # batches of prompts of one length: the cached decoder takes no padding
        by_length: dict = {}
        for p in order:
            by_length.setdefault(len(p["input_ids"]), []).append(p)
        batches = [members[i : i + c["batch_size"]] for members in by_length.values() for i in range(0, len(members), c["batch_size"])]
    else:
        batches = [order[i : i + c["batch_size"]] for i in range(0, len(order), c["batch_size"])]
    for n in c["passes"]:
        started = time.time()
        for batch in batches:
            written = (write_cached if c.get("cache") else write)(model, [p["input_ids"] for p in batch], n, c["new_tokens"])
            losses = answer_loss(model, [p["input_ids"] for p in batch], [p["answer_ids"] for p in batch], n)
            for prompt, tokens, loss in zip(batch, written, losses):
                text = tokenizer.decode(tokens)
                if chat:
                    pointer = prompt["category"].startswith("pointer")
                    reply = reply_text(tokenizer.decode(tokens[:first]))
                    found = {"written": reply_text(text), "right": gives(reply, prompt["answer"], pointer), "exact": plain(reply).strip().rstrip(".") == plain(prompt["answer"])}
                    if first < len(tokens):
                        found["reply_tokens"], found["ended"] = reply_length(tokens, tokenizer)
                        if not pointer:
                            found["in_the_end"] = gives(found["written"], prompt["answer"])
                        if bridges.get(prompt["id"]):
                            found["names_bridge"] = gives(found["written"], bridges[prompt["id"]])
                else:
                    found = {"written": text, "right": is_right(text, prompt["answer"])}
                rows[prompt["id"]]["by_passes"][str(n)] = {**found, "answer_loss": loss}
        share = sum(r["by_passes"][str(n)]["right"] for r in rows.values()) / len(rows)
        log(f"{n} passes: {100 * share:.1f}% right ({time.time() - started:.0f}s)")
    model.config.loop_num_passes = configured
    (out_dir / "answers.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows.values()) + "\n", encoding="utf-8", newline="\n")
    summary = json.loads(json.dumps(summarise(list(rows.values()), c["passes"])))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out_dir / "tables.md").write_text(tables(summary, note, chat), encoding="utf-8", newline="\n")
    log("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
