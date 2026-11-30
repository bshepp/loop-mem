"""Build the fixed prompt set and its manifest.

    uv run python -m loopmem.data.build            # writes data/prompts_v1.jsonl and data/prompts_v1.manifest.json
    uv run python -m loopmem.data.build data v2    # version 2: every row of version 1, then the longer prompts

The prose category is cut from public-domain books fetched once from a Project Gutenberg mirror into ``data/sources/`` (not
committed; their hashes are in the manifest). The code category is cut from the standard library of the interpreter
that runs the build, whose version is in the manifest. Everything else is generated from seeds.
"""

import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

from loopmem.data import prompts as P
from loopmem.runs.common import git_commit, log

BOOKS = {  # Project Gutenberg ebook numbers; all public domain in the United States
    "darwin_origin_of_species": 1228,
    "austen_pride_and_prejudice": 1342,
    "melville_moby_dick": 2701,
    "shelley_frankenstein": 84,
    "doyle_adventures_of_sherlock_holmes": 1661,
    "smith_wealth_of_nations": 3300,
}
SEEDS = {"arithmetic": 1, "pointer": 2, "prose": 3, "code": 4, "control_repeat": 5, "control_shuffle": 6}
COUNTS = {"arithmetic": 300, "pointer": 300, "prose": 300, "code": 300, "control_repeat": 150, "control_shuffle": 150}
# version 2 adds these to version 1; the version 1 rows come first and are unchanged
LONG_SEEDS = {"prose_long": 7, "code_long": 8, "control_repeat_long": 9, "control_shuffle_long": 10}
LONG_COUNTS = {"prose_long": 300, "code_long": 200, "control_repeat_long": 40, "control_shuffle_long": 100}
LONG_SIZES = {"prose_long_words": [250, 350], "code_long_lines": [40, 60], "control_repeat_long_count": [150, 300]}


def fetch_book(name: str, number: int, cache: Path) -> tuple[str, str]:
    """Body text of a Gutenberg book (between its START and END markers) and the SHA-256 of the file as fetched."""
    path = cache / f"{name}.txt"
    if not path.exists():
        # a Project Gutenberg mirror: the main site refused automated requests from this network
        folder = "/".join(str(number)[:-1]) or "0"
        url = f"https://mirrors.xmission.com/gutenberg/{folder}/{number}/{number}-0.txt"
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; research-script)"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
        log(f"fetched {url}")
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    body = re.split(r"\*\*\* ?START OF TH[EI]S? PROJECT GUTENBERG EBOOK[^\n]*\n", text, maxsplit=1)[-1]
    body = re.split(r"\*\*\* ?END OF TH[EI]S? PROJECT GUTENBERG EBOOK", body, maxsplit=1)[0]
    return body, hashlib.sha256(raw).hexdigest()


def version_1(books: dict[str, str]) -> list[P.Prompt]:
    prose = P.prose_prompts(COUNTS["prose"], books, SEEDS["prose"])
    to_shuffle = prose[: COUNTS["control_shuffle"]]
    return (
        P.arithmetic_prompts(COUNTS["arithmetic"], SEEDS["arithmetic"])
        + P.two_hop_prompts()
        + P.pointer_prompts(COUNTS["pointer"], SEEDS["pointer"])
        + prose
        + P.code_prompts(COUNTS["code"], SEEDS["code"])
        + P.repeat_prompts(COUNTS["control_repeat"], SEEDS["control_repeat"])
        + P.shuffled_prompts([p.text for p in to_shuffle], [p.id for p in to_shuffle], SEEDS["control_shuffle"])
    )


def long_additions(books: dict[str, str], short: list[P.Prompt]) -> list[P.Prompt]:
    """The prompts version 2 adds: none of them contains the text of a version 1 prose or code prompt."""
    prose = P.prose_passages(
        LONG_COUNTS["prose_long"], books, LONG_SEEDS["prose_long"], tuple(LONG_SIZES["prose_long_words"]),
        exclude_openings=[p.text for p in short if p.category == "prose"],
    )  # fmt: skip
    code = P.code_passages(
        LONG_COUNTS["code_long"], LONG_SEEDS["code_long"], tuple(LONG_SIZES["code_long_lines"]),
        exclude={(p.meta["module"], p.meta["function"]) for p in short if p.category == "code"},
    )  # fmt: skip
    repeats = P.repeat_prompts(
        LONG_COUNTS["control_repeat_long"], LONG_SEEDS["control_repeat_long"], tuple(LONG_SIZES["control_repeat_long_count"]),
        prefix="repeatlong", category="control_repeat_long",
    )  # fmt: skip
    to_shuffle = prose[: LONG_COUNTS["control_shuffle_long"]]
    shuffled = P.shuffled_prompts(
        [p.text for p in to_shuffle], [p.id for p in to_shuffle], LONG_SEEDS["control_shuffle_long"],
        prefix="shufflelong", category="control_shuffle_long",
    )  # fmt: skip
    return prose + code + repeats + shuffled


def as_bytes(prompts: list[P.Prompt]) -> bytes:
    return ("\n".join(json.dumps(p.to_dict(), ensure_ascii=False) for p in prompts) + "\n").encode("utf-8")


def main(out_dir: str = "data", version: str = "v1") -> None:
    if version not in ("v1", "v2"):
        raise ValueError(f"unknown prompt set version {version!r}")
    commit = git_commit()  # before anything is written, so that the build's own output does not mark the tree as changed
    out = Path(out_dir)
    cache = out / "sources"
    cache.mkdir(parents=True, exist_ok=True)
    books, book_hashes = {}, {}
    for name, number in BOOKS.items():
        books[name], book_hashes[name] = fetch_book(name, number, cache)

    short = version_1(books)
    everything = short + (long_additions(books, short) if version == "v2" else [])
    assert len({p.id for p in everything}) == len(everything)
    target = out / f"prompts_{version}.jsonl"
    target.write_bytes(as_bytes(everything))
    manifest = {
        "version": version,
        "file": target.name,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "counts": dict(Counter(p.category for p in everything)),
        "total": len(everything),
        "seeds": SEEDS | (LONG_SEEDS if version == "v2" else {}),
        "prose_sources": {name: {"gutenberg_ebook": BOOKS[name], "sha256_as_fetched": book_hashes[name]} for name in BOOKS},
        "code_source": f"CPython {P.python_version()} standard library",
        "git_commit": commit,
    }
    if version == "v2":
        manifest["sizes"] = LONG_SIZES
        manifest["extends"] = {"version": "v1", "rows": len(short), "sha256_of_those_rows": hashlib.sha256(as_bytes(short)).hexdigest()}
    (out / f"prompts_{version}.manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(everything)} prompts -> {target}: {manifest['counts']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:])
