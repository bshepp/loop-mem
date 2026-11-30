"""Build the fixed prompt set and its manifest.

    uv run python -m loopmem.data.build            # writes data/prompts_v1.jsonl and data/prompts_v1.manifest.json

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

VERSION = "v1"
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


def main(out_dir: str = "data") -> None:
    out = Path(out_dir)
    cache = out / "sources"
    cache.mkdir(parents=True, exist_ok=True)
    books, book_hashes = {}, {}
    for name, number in BOOKS.items():
        books[name], book_hashes[name] = fetch_book(name, number, cache)

    prose = P.prose_prompts(COUNTS["prose"], books, SEEDS["prose"])
    to_shuffle = prose[: COUNTS["control_shuffle"]]
    everything = (
        P.arithmetic_prompts(COUNTS["arithmetic"], SEEDS["arithmetic"])
        + P.two_hop_prompts()
        + P.pointer_prompts(COUNTS["pointer"], SEEDS["pointer"])
        + prose
        + P.code_prompts(COUNTS["code"], SEEDS["code"])
        + P.repeat_prompts(COUNTS["control_repeat"], SEEDS["control_repeat"])
        + P.shuffled_prompts([p.text for p in to_shuffle], [p.id for p in to_shuffle], SEEDS["control_shuffle"])
    )
    assert len({p.id for p in everything}) == len(everything)
    target = out / f"prompts_{VERSION}.jsonl"
    lines = [json.dumps(p.to_dict(), ensure_ascii=False) for p in everything]
    target.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    manifest = {
        "version": VERSION,
        "file": target.name,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "counts": dict(Counter(p.category for p in everything)),
        "total": len(everything),
        "seeds": SEEDS,
        "prose_sources": {name: {"gutenberg_ebook": BOOKS[name], "sha256_as_fetched": book_hashes[name]} for name in BOOKS},
        "code_source": f"CPython {P.python_version()} standard library",
        "git_commit": git_commit(),
    }
    (out / f"prompts_{VERSION}.manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    log(f"{len(everything)} prompts -> {target}: {manifest['counts']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:])
