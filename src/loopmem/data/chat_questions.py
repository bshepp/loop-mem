"""Questions with a known answer, worded for the model's chat format (NOTES/decisions.md D126).

    uv run python -m loopmem.data.chat_questions data/phase5_chat_questions.jsonl

The probing prompts of the fixed set stop right before the answer and are meant to be continued as bare text. Asked
that way the models often write a quiz layout or a colon first (D123). Here the same three kinds of question are
worded as a user's question that asks for the answer alone, to be put through the model's chat template:

- sums: new ones from ``arithmetic_prompts`` with a seed of their own, none of them in the fixed set;
- pointer chains: new ones from ``pointer_prompts`` with a seed of their own, none of them in the fixed set, the
  same number for 1, 2, 3 and 4 hops (category ``pointer-<hops>``);
- two-hop facts: those of the fixed set that no fine-tune saw (the ids file), since the facts are a closed list.

No fine-tune of Phase 5 has seen any of these questions in either wording. One JSON object per line: ``id``,
``category``, ``question``, ``answer`` (no leading space), ``meta``.
"""

import json
import sys
from pathlib import Path

from loopmem.data import prompts as P

SEEDS = {"arithmetic": 5101, "pointer": 5102}
WORDING = {
    "arithmetic": "What is {a} + {b}? Answer with the number only.",
    "pointer": "{arrows}. Start at {start} and follow {hops}. Which letter do you arrive at? Answer with the letter only.",
    "capital": "What is the capital of the country where {city} is located? Answer with the name of the city only.",
    "currency": "What is the currency used in the country where {city} is located? Answer with the name of the currency only.",
}


def build(prompt_file: str, held_out_ids_file: str, n_sums: int, n_pointer: int) -> list[dict]:
    fixed = [json.loads(line) for line in Path(prompt_file).read_text(encoding="utf-8").splitlines()]
    known = {row["text"] for row in fixed}
    held_out = set(json.loads(Path(held_out_ids_file).read_text(encoding="utf-8")))
    out = []
    sums = [p for p in P.arithmetic_prompts(2 * n_sums, SEEDS["arithmetic"]) if p.text not in known][:n_sums]
    for index, p in enumerate(sums):
        out.append({"id": f"chat-sum-{index:04d}", "category": "arithmetic", "question": WORDING["arithmetic"].format(a=p.meta["a"], b=p.meta["b"]), "answer": str(p.meta["sum"]),
                    "meta": {"longest_carry_chain": p.meta["longest_carry_chain"]}})  # fmt: skip
    chains = [p for p in P.pointer_prompts(2 * n_pointer, SEEDS["pointer"]) if p.text not in known][:n_pointer]
    for index, p in enumerate(chains):
        arrows, rest = p.text.split(". Start at ")
        out.append({"id": f"chat-pointer-{index:04d}", "category": f"pointer-{p.meta['hops']}",
                    "question": WORDING["pointer"].format(arrows=arrows, start=p.meta["start"], hops=P._HOP_WORDS[p.meta["hops"]]), "answer": p.meta["chain"][-1],
                    "meta": {"hops": p.meta["hops"], "n_nodes": p.meta["n_nodes"]}})  # fmt: skip
        assert rest.startswith(p.meta["start"])
    for row in fixed:
        if row["category"] == "two_hop" and row["id"] in held_out:
            relation = row["meta"]["relation"]
            out.append({"id": f"chat-{row['id']}", "category": f"two_hop-{relation}", "question": WORDING[relation].format(city=row["meta"]["city"]), "answer": row["answer"].strip(),
                        "meta": {"bridge": row["meta"]["bridge"], "fixed_set_id": row["id"]}})  # fmt: skip
    return out


if __name__ == "__main__":
    rows = build("data/prompts_v2.jsonl", "data/phase5_answer_eval_ids.json", n_sums=100, n_pointer=200)
    Path(sys.argv[1]).write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8", newline="\n")
    counts: dict = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    print(len(rows), counts)
