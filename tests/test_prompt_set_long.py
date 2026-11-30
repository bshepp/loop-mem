"""Longer prompts added in version 2 of the prompt set: passages of prose, stretches of code, and their controls."""

import random

from loopmem.data.prompts import code_passages, code_prompts, prose_passages, prose_prompts, repeat_prompts, shuffled_prompts


def _book(seed: int, paragraphs: int = 120) -> str:
    """A made-up book: paragraphs of 30 to 110 words, with a heading in capitals now and then."""
    rng = random.Random(seed)
    out = []
    for i in range(paragraphs):
        if i % 17 == 5:
            out.append(f"CHAPTER {i}")
        words = [f"Opening{seed}x{i}"] + [rng.choice(["river", "stone", "walked", "and", "the", "slowly", "house", "said"]) for _ in range(rng.randint(29, 109))]
        out.append(" ".join(words) + ".")
    return "\n\n".join(out)


BOOKS = {"one": _book(1), "two": _book(2)}


def test_prose_passages_start_at_a_paragraph_and_have_the_length_asked_for():
    passages = prose_passages(12, BOOKS, seed=0, words=(250, 350))
    assert len(passages) == 12 and len({p.id for p in passages}) == 12
    assert {p.meta["source"] for p in passages} == {"one", "two"}
    for p in passages:
        assert p.category == "prose_long" and p.answer is None
        assert 250 <= len(p.text.split()) <= 350
        paragraphs = [" ".join(x.split()) for x in BOOKS[p.meta["source"]].split("\n\n")]
        pieces = p.text.split("\n\n")
        assert len(pieces) == p.meta["paragraphs"] >= 2
        first = paragraphs.index(pieces[0])  # the passage starts with a whole paragraph of the book
        assert pieces[:-1] == paragraphs[first : first + len(pieces) - 1]  # and runs on through the next ones
        assert paragraphs[first + len(pieces) - 1].startswith(pieces[-1])  # the last may be cut short
        assert not any(piece.isupper() for piece in pieces)  # headings are never inside a passage


def test_prose_passages_do_not_share_text_with_each_other_or_with_the_openings_given():
    openings = [p.text for p in prose_prompts(20, BOOKS, seed=3)]
    passages = prose_passages(12, BOOKS, seed=0, words=(250, 350), exclude_openings=openings)
    used = [piece.split()[0] for p in passages for piece in p.text.split("\n\n")]  # the first word names the paragraph
    assert len(used) == len(set(used))
    assert not set(used) & {opening.split()[0] for opening in openings}
    assert passages == prose_passages(12, BOOKS, seed=0, words=(250, 350), exclude_openings=openings)
    assert passages != prose_passages(12, BOOKS, seed=1, words=(250, 350), exclude_openings=openings)


def test_code_passages_are_stretches_of_library_code_that_avoid_the_short_code_prompts():
    short = code_prompts(40, seed=4)
    taken = {(p.meta["module"], p.meta["function"]) for p in short}
    passages = code_passages(30, seed=0, lines=(40, 60), exclude=taken)
    assert len(passages) == 30 and len({p.id for p in passages}) == 30
    spans: dict[str, list] = {}
    for p in passages:
        assert p.category == "code_long" and p.answer is None
        lines = p.text.split("\n")
        assert 40 <= len(lines) <= 60 and lines[-1].strip()
        assert lines[0].startswith(("def ", "async def ", "class ", "@"))  # starts at a top-level definition
        assert p.meta["last_line"] - p.meta["first_line"] + 1 >= len(lines)  # blank lines at the cut are dropped
        spans.setdefault(p.meta["module"], []).append((p.meta["first_line"], p.meta["last_line"]))
        for q in short:  # no short prompt's text is inside a passage
            assert q.text not in p.text
    for module_spans in spans.values():
        module_spans.sort()
        assert all(a[1] < b[0] for a, b in zip(module_spans, module_spans[1:]))  # passages do not overlap
    assert passages == code_passages(30, seed=0, lines=(40, 60), exclude=taken)


def test_long_controls_keep_their_own_names_and_lengths():
    repeats = repeat_prompts(10, seed=0, counts=(150, 300), prefix="repeatlong", category="control_repeat_long")
    for p in repeats:
        tokens = p.text.split(" ")
        assert p.id.startswith("repeatlong-") and p.category == "control_repeat_long"
        assert len(set(tokens)) == 1 and 150 <= len(tokens) <= 300
    passage = "First paragraph of some words here.\n\nSecond paragraph follows with more words in it."
    (shuffled,) = shuffled_prompts([passage], ids=["a"], seed=0, prefix="shufflelong", category="control_shuffle_long")
    assert shuffled.id == "shufflelong-0000" and shuffled.category == "control_shuffle_long"
    assert sorted(shuffled.text.split(" ")) == sorted(passage.split()) and "\n" not in shuffled.text


def test_the_short_controls_are_unchanged_by_the_new_arguments():
    assert repeat_prompts(5, seed=5)[0].id == "repeat-0000" and repeat_prompts(5, seed=5)[0].category == "control_repeat"
    (p,) = shuffled_prompts(["one two three four five six"], ids=["x"], seed=6)
    assert p.id == "shuffle-0000" and p.category == "control_shuffle"
