"""Prompt-set builders (LOOPMEM.md section 8): ground truth recorded with each prompt is checked independently."""

import re

from loopmem.data.prompts import (
    COUNTRIES,
    arithmetic_prompts,
    code_prompts,
    pointer_prompts,
    repeat_prompts,
    shuffled_prompts,
    two_hop_prompts,
)


def test_arithmetic_answers_and_carries_are_right():
    prompts = arithmetic_prompts(300, seed=0)
    assert len(prompts) == 300 and len({p.id for p in prompts}) == 300
    carry_counts = set()
    for p in prompts:
        a, b = (int(x) for x in re.fullmatch(r"(\d+) \+ (\d+) =", p.text).groups())
        assert p.meta["a"] == a and p.meta["b"] == b
        assert p.answer == f" {a + b}"
        carries, carry = [], 0
        for i in range(max(len(str(a)), len(str(b)))):
            digit_sum = (a // 10**i) % 10 + (b // 10**i) % 10 + carry
            carry = int(digit_sum >= 10)
            carries.append(carry)
        assert p.meta["carries"] == carries  # carry out of each digit, least significant first
        chain = longest = 0
        for c in carries:
            chain = chain + 1 if c else 0
            longest = max(longest, chain)
        assert p.meta["longest_carry_chain"] == longest
        carry_counts.add(sum(carries))
    assert {0, 1, 2, 3} <= carry_counts, "the set should span no carries to several"


def test_arithmetic_is_balanced_over_carry_chain_length():
    prompts = arithmetic_prompts(300, seed=0)
    by_chain = {}
    for p in prompts:
        by_chain[p.meta["longest_carry_chain"]] = by_chain.get(p.meta["longest_carry_chain"], 0) + 1
    assert all(by_chain.get(k, 0) >= 40 for k in range(0, 5)), by_chain


def test_pointer_prompts_state_a_chain_whose_answer_and_intermediates_follow_the_arrows():
    prompts = pointer_prompts(300, seed=0)
    assert len(prompts) == 300
    words = {1: "one arrow", 2: "two arrows", 3: "three arrows", 4: "four arrows"}
    seen_hops = set()
    for p in prompts:
        edges_text, question = p.text.split(". ", 1)
        edges = dict(e.split("->") for e in edges_text.split(", "))
        start = re.search(r"Start at (\w)", question).group(1)
        hops = p.meta["hops"]
        assert words[hops] in question and question.endswith("You arrive at")
        node, visited = start, [start]
        for _ in range(hops):
            node = edges[node]
            visited.append(node)
        assert p.meta["chain"] == visited
        assert p.answer == f" {node}"
        assert len(set(visited)) == hops + 1, "the walk never revisits a node"
        assert p.meta["start"] == start
        seen_hops.add(hops)
    assert seen_hops == {1, 2, 3, 4}
    assert len({p.text for p in prompts}) == 300


def test_pointer_edges_are_not_listed_in_walking_order():
    prompts = pointer_prompts(300, seed=0)
    in_order = 0
    for p in prompts:
        listed = [e.split("->")[0] for e in p.text.split(". ", 1)[0].split(", ")]
        in_order += listed[: len(p.meta["chain"]) - 1] == p.meta["chain"][:-1]
    assert in_order < 30


def test_two_hop_table_is_consistent():
    names = [c["country"] for c in COUNTRIES]
    assert len(names) == len(set(names)) and len(names) >= 40
    capitals = [c["capital"] for c in COUNTRIES]
    assert len(capitals) == len(set(capitals))
    all_cities = [city for c in COUNTRIES for city in c["cities"]]
    assert len(all_cities) == len(set(all_cities)), "a city must point to one country"
    for c in COUNTRIES:
        assert c["capital"] not in c["cities"]
        assert 2 <= len(c["cities"]) <= 3 and c["currency"] and c["capital"]
    assert not set(all_cities) & set(capitals)


def test_two_hop_prompts_carry_the_bridge_entity_and_the_answer():
    prompts = two_hop_prompts()
    assert len(prompts) >= 200 and len({p.id for p in prompts}) == len(prompts)
    by_country = {c["country"]: c for c in COUNTRIES}
    relations = set()
    for p in prompts:
        country = by_country[p.meta["bridge"]]
        assert p.meta["city"] in country["cities"] and p.meta["city"] in p.text
        assert p.meta["bridge"] not in p.text, "the intermediate entity is never written out"
        expected = country["capital"] if p.meta["relation"] == "capital" else country["currency"]
        assert p.answer == f" {expected}"
        assert expected not in p.text
        relations.add(p.meta["relation"])
    assert relations == {"capital", "currency"}


def test_repeat_and_shuffle_controls():
    repeats = repeat_prompts(60, seed=0)
    assert len(repeats) == 60
    for p in repeats:
        tokens = p.text.split(" ")
        assert len(set(tokens)) == 1 and len(tokens) == p.meta["count"] and 8 <= len(tokens) <= 48
    base = ["The quick brown fox jumps over the lazy dog near the quiet river bank today"] * 3
    shuffled = shuffled_prompts(base, ids=["a", "b", "c"], seed=0)
    for original, p in zip(base, shuffled):
        assert sorted(p.text.split(" ")) == sorted(original.split(" "))
        assert p.text != original and p.meta["shuffle_of"] in ("a", "b", "c")


def test_code_prompts_are_function_openings_from_the_standard_library():
    prompts = code_prompts(40, seed=0)
    assert len(prompts) == 40 and len({p.text for p in prompts}) == 40
    for p in prompts:
        assert p.text.lstrip().startswith(("def ", "async def ", "@"))
        assert 3 <= p.text.count("\n") <= 14
        assert p.meta["module"] and p.meta["function"]
        assert not p.text.endswith("\n")


def test_builders_are_deterministic():
    assert arithmetic_prompts(20, seed=3) == arithmetic_prompts(20, seed=3)
    assert pointer_prompts(20, seed=3) == pointer_prompts(20, seed=3)
    assert arithmetic_prompts(20, seed=3) != arithmetic_prompts(20, seed=4)
