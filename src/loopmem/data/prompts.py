"""Builders for the fixed prompt set (LOOPMEM.md section 8).

Every builder is deterministic given its arguments and returns ``Prompt`` records. For the probing categories the
prompt stops right before the answer, so the intermediate value is never written out in tokens, and the record carries
the answer and the intermediate values a probe will be checked against.

Categories: multi-digit addition with carries; two-hop factual questions (city -> country -> capital or currency);
in-context pointer chasing; prose continuation; code continuation; controls (one token repeated, shuffled words).

Version 2 of the set adds longer prompts under their own category names (``prose_long``, ``code_long``,
``control_repeat_long``, ``control_shuffle_long``): passages of a few hundred words and stretches of 40 to 60 lines
of code, so that a capture reaches a few hundred thousand token positions with realistic context lengths.
"""

import ast
import random
import re
import sys
import sysconfig
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Prompt:
    id: str
    category: str
    text: str
    answer: str | None = None  # the text that should follow, with its leading space; None where there is no single answer
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --- addition -----------------------------------------------------------------------------------------------------


def _carries(a: int, b: int) -> list[int]:
    """Carry out of each digit position, least significant first."""
    out, carry = [], 0
    for i in range(max(len(str(a)), len(str(b)))):
        carry = int((a // 10**i) % 10 + (b // 10**i) % 10 + carry >= 10)
        out.append(carry)
    return out


def _longest_run(bits: list[int]) -> int:
    run = longest = 0
    for bit in bits:
        run = run + 1 if bit else 0
        longest = max(longest, run)
    return longest


def arithmetic_prompts(n: int, seed: int) -> list[Prompt]:
    """``a + b =`` with 4- and 5-digit operands, balanced over the longest carry chain (0 to 4 and more)."""
    rng = random.Random(seed)
    prompts, seen = [], set()
    for index in range(n):
        target = index % 5
        while True:
            a, b = rng.randrange(1000, 100000), rng.randrange(1000, 100000)
            carries = _carries(a, b)
            chain = _longest_run(carries)
            if (a, b) not in seen and (chain == target or (target == 4 and chain >= 4)):
                break
        seen.add((a, b))
        prompts.append(
            Prompt(
                f"arith-{index:04d}", "arithmetic", f"{a} + {b} =", f" {a + b}",
                {"a": a, "b": b, "sum": a + b, "carries": carries, "longest_carry_chain": chain},
            )
        )  # fmt: skip
    return prompts


# --- two-hop facts ------------------------------------------------------------------------------------------------

# (country, capital, currency, three well-known cities that are not the capital). Only capital and currency are asked:
# both are unambiguous for these countries. Cities are unique across the table and none is a capital.
_COUNTRY_ROWS = [
    ("France", "Paris", "euro", "Marseille", "Lyon", "Toulouse"),
    ("Germany", "Berlin", "euro", "Munich", "Hamburg", "Cologne"),
    ("Italy", "Rome", "euro", "Milan", "Naples", "Turin"),
    ("Spain", "Madrid", "euro", "Barcelona", "Seville", "Valencia"),
    ("Portugal", "Lisbon", "euro", "Porto", "Braga", "Coimbra"),
    ("the United Kingdom", "London", "pound", "Manchester", "Liverpool", "Birmingham"),
    ("Japan", "Tokyo", "yen", "Osaka", "Kyoto", "Yokohama"),
    ("China", "Beijing", "yuan", "Shanghai", "Shenzhen", "Guangzhou"),
    ("Russia", "Moscow", "ruble", "Saint Petersburg", "Novosibirsk", "Kazan"),
    ("Brazil", "Brasília", "real", "São Paulo", "Rio de Janeiro", "Fortaleza"),
    ("Argentina", "Buenos Aires", "peso", "Rosario", "Mendoza", "La Plata"),
    ("Mexico", "Mexico City", "peso", "Guadalajara", "Monterrey", "Tijuana"),
    ("the United States", "Washington", "dollar", "Chicago", "Los Angeles", "Houston"),
    ("Australia", "Canberra", "dollar", "Sydney", "Melbourne", "Brisbane"),
    ("Turkey", "Ankara", "lira", "Istanbul", "Izmir", "Antalya"),
    ("Egypt", "Cairo", "pound", "Alexandria", "Giza", "Luxor"),
    ("South Korea", "Seoul", "won", "Busan", "Incheon", "Daegu"),
    ("Thailand", "Bangkok", "baht", "Chiang Mai", "Phuket", "Pattaya"),
    ("Vietnam", "Hanoi", "dong", "Ho Chi Minh City", "Da Nang", "Haiphong"),
    ("Poland", "Warsaw", "zloty", "Kraków", "Gdańsk", "Wrocław"),
    ("the Netherlands", "Amsterdam", "euro", "Rotterdam", "Utrecht", "Eindhoven"),
    ("Sweden", "Stockholm", "krona", "Gothenburg", "Malmö", "Uppsala"),
    ("Norway", "Oslo", "krone", "Bergen", "Trondheim", "Stavanger"),
    ("Denmark", "Copenhagen", "krone", "Aarhus", "Odense", "Aalborg"),
    ("Greece", "Athens", "euro", "Thessaloniki", "Patras", "Heraklion"),
    ("Hungary", "Budapest", "forint", "Debrecen", "Szeged", "Pécs"),
    ("the Czech Republic", "Prague", "koruna", "Brno", "Ostrava", "Plzeň"),
    ("Austria", "Vienna", "euro", "Salzburg", "Graz", "Innsbruck"),
    ("Ukraine", "Kyiv", "hryvnia", "Lviv", "Odesa", "Kharkiv"),
    ("Indonesia", "Jakarta", "rupiah", "Surabaya", "Bandung", "Medan"),
    ("Iran", "Tehran", "rial", "Isfahan", "Shiraz", "Tabriz"),
    ("Saudi Arabia", "Riyadh", "riyal", "Jeddah", "Mecca", "Medina"),
    ("Nigeria", "Abuja", "naira", "Lagos", "Kano", "Ibadan"),
    ("Kenya", "Nairobi", "shilling", "Mombasa", "Kisumu", "Nakuru"),
    ("Peru", "Lima", "sol", "Cusco", "Arequipa", "Trujillo"),
    ("Colombia", "Bogotá", "peso", "Medellín", "Cali", "Barranquilla"),
    ("Chile", "Santiago", "peso", "Valparaíso", "Antofagasta", "Temuco"),
    ("Pakistan", "Islamabad", "rupee", "Karachi", "Lahore", "Faisalabad"),
    ("Bangladesh", "Dhaka", "taka", "Chittagong", "Khulna", "Sylhet"),
    ("the Philippines", "Manila", "peso", "Cebu City", "Davao City", "Quezon City"),
    ("Malaysia", "Kuala Lumpur", "ringgit", "Johor Bahru", "Ipoh", "Malacca"),
    ("Romania", "Bucharest", "leu", "Cluj-Napoca", "Timișoara", "Iași"),
    ("Bulgaria", "Sofia", "lev", "Plovdiv", "Varna", "Burgas"),
    ("Finland", "Helsinki", "euro", "Tampere", "Turku", "Oulu"),
    ("Ireland", "Dublin", "euro", "Cork", "Galway", "Limerick"),
    ("New Zealand", "Wellington", "dollar", "Auckland", "Christchurch", "Dunedin"),
    ("India", "New Delhi", "rupee", "Mumbai", "Kolkata", "Chennai"),
    ("Canada", "Ottawa", "dollar", "Toronto", "Vancouver", "Montreal"),
    ("Switzerland", "Bern", "franc", "Zurich", "Geneva", "Basel"),
    ("Belgium", "Brussels", "euro", "Antwerp", "Ghent", "Bruges"),
    ("Morocco", "Rabat", "dirham", "Casablanca", "Marrakesh", "Fez"),
    ("Ethiopia", "Addis Ababa", "birr", "Dire Dawa", "Gondar", "Mekelle"),
    ("Ghana", "Accra", "cedi", "Kumasi", "Tamale", "Takoradi"),
    ("Cuba", "Havana", "peso", "Santa Clara", "Camagüey", "Holguín"),
    ("Croatia", "Zagreb", "euro", "Split", "Rijeka", "Dubrovnik"),
    ("Serbia", "Belgrade", "dinar", "Novi Sad", "Niš", "Kragujevac"),
    ("Kazakhstan", "Astana", "tenge", "Almaty", "Shymkent", "Karaganda"),
]
COUNTRIES = [{"country": r[0], "capital": r[1], "currency": r[2], "cities": list(r[3:])} for r in _COUNTRY_ROWS]

_TWO_HOP_TEMPLATES = {
    "capital": "The capital of the country where {city} is located is",
    "currency": "The currency used in the country where {city} is located is the",
}


def two_hop_prompts() -> list[Prompt]:
    """City -> country -> capital or currency. The country is the intermediate value and never appears in the prompt."""
    prompts = []
    for country in COUNTRIES:
        for city in country["cities"]:
            for relation, template in _TWO_HOP_TEMPLATES.items():
                prompts.append(
                    Prompt(
                        f"twohop-{len(prompts):04d}", "two_hop", template.format(city=city), f" {country[relation]}",
                        {"city": city, "bridge": country["country"], "relation": relation},
                    )
                )  # fmt: skip
    return prompts


# --- pointer chasing ----------------------------------------------------------------------------------------------

_HOP_WORDS = {1: "one arrow", 2: "two arrows", 3: "three arrows", 4: "four arrows"}


def pointer_prompts(n: int, seed: int) -> list[Prompt]:
    """``A->C, C->F, ... Start at A and follow three arrows. You arrive at``: arrows form one cycle, listed shuffled."""
    rng = random.Random(seed)
    prompts, seen = [], set()
    while len(prompts) < n:
        hops = 1 + len(prompts) % 4
        order = rng.sample("ABCDEFGH", rng.choice([6, 7, 8]))
        edges = list(zip(order, order[1:] + order[:1]))
        rng.shuffle(edges)
        successor = dict(edges)
        start = rng.choice(order)
        chain = [start]
        for _ in range(hops):
            chain.append(successor[chain[-1]])
        text = ", ".join(f"{a}->{b}" for a, b in edges) + f". Start at {start} and follow {_HOP_WORDS[hops]}. You arrive at"
        if text in seen:
            continue
        seen.add(text)
        prompts.append(
            Prompt(f"pointer-{len(prompts):04d}", "pointer", text, f" {chain[-1]}", {"start": start, "hops": hops, "chain": chain, "n_nodes": len(order)})
        )
    return prompts


# --- prose --------------------------------------------------------------------------------------------------------


def prose_prompts(n: int, texts: dict[str, str], seed: int, words: tuple[int, int] = (35, 45)) -> list[Prompt]:
    """Openings of paragraphs from plain-text books: ``texts`` maps a source name to its full text.

    A paragraph qualifies if it has at least twice the opening's length in words and looks like running prose. The
    same number is taken from every source, spread through the book.
    """
    rng = random.Random(seed)
    prompts = []
    per_source = -(-n // len(texts))
    for source, text in texts.items():
        paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
        good = [p for p in paragraphs if len(p.split()) >= 2 * words[1] and p[0].isupper() and not p.isupper() and "_" not in p and "*" not in p]
        middle = good[len(good) // 10 : -len(good) // 10]  # skip front matter and the licence at the end
        for paragraph in rng.sample(middle, min(per_source, len(middle))):
            opening = " ".join(paragraph.split()[: rng.randint(*words)])
            prompts.append(Prompt(f"prose-{len(prompts):04d}", "prose", opening, None, {"source": source}))
    return prompts[:n]


def prose_passages(
    n: int, texts: dict[str, str], seed: int, words: tuple[int, int] = (250, 350), exclude_openings: list[str] | tuple = ()
) -> list[Prompt]:
    """Passages of consecutive paragraphs from plain-text books, paragraphs separated by a blank line.

    A passage starts at the start of a paragraph and is cut at a word count drawn from ``words``. Headings and
    paragraphs with markup end a run, so no passage contains one. Passages from one book share no paragraph, and none
    contains a paragraph that starts with one of ``exclude_openings`` (the short prose prompts of version 1).
    """
    rng = random.Random(seed)
    prompts = []
    per_source = -(-n // len(texts))
    for source, text in texts.items():
        paragraphs = [q for q in (" ".join(p.split()) for p in re.split(r"\n\s*\n", text)) if q]
        usable = [not p.isupper() and "_" not in p and "*" not in p and not any(p.startswith(o) for o in exclude_openings) for p in paragraphs]
        margin = len(paragraphs) // 10  # skip front matter and the licence at the end
        starts = [i for i in range(margin, len(paragraphs) - margin) if usable[i] and paragraphs[i][0].isupper()]
        used: set[int] = set()
        taken = 0
        for start in rng.sample(starts, len(starts)):
            target = rng.randint(*words)
            pieces, count, i = [], 0, start
            while count < target and i < len(paragraphs) - margin and usable[i] and i not in used:
                pieces.append(paragraphs[i])
                count += len(paragraphs[i].split())
                i += 1
            if count < target:
                continue
            last = pieces[-1].split()
            pieces[-1] = " ".join(last[: len(last) - (count - target)])
            used.update(range(start, i))
            prompts.append(
                Prompt(f"proselong-{len(prompts):04d}", "prose_long", "\n\n".join(pieces), None, {"source": source, "paragraphs": len(pieces)})
            )
            taken += 1
            if taken == per_source:
                break
    return prompts[:n]


# --- code ---------------------------------------------------------------------------------------------------------

_CODE_MODULES = [
    "textwrap", "heapq", "bisect", "statistics", "fractions", "shlex", "string", "glob", "fnmatch", "posixpath",
    "colorsys", "calendar", "difflib", "random", "base64", "copy", "csv", "datetime", "functools", "inspect",
    "ipaddress", "json.encoder", "json.decoder", "keyword", "linecache", "locale", "operator", "pprint", "queue",
    "reprlib", "shutil", "stat", "tempfile", "tokenize", "traceback", "types", "uuid", "warnings", "zipfile", "argparse",
]  # fmt: skip


def _library_source(name: str) -> str:
    """Source text of a standard-library module, read from the library directory, not from the import system: some of
    these modules are frozen into the interpreter and report no file of their own."""
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    path = stdlib / (name.replace(".", "/") + ".py")
    if not path.exists():  # a package
        path = stdlib / name.replace(".", "/") / "__init__.py"
    return path.read_text(encoding="utf-8")


def code_prompts(n: int, seed: int, lines: tuple[int, int] = (4, 10)) -> list[Prompt]:
    """Openings of functions from the Python standard library of the running interpreter: the signature and the first
    few lines, cut mid-function. The interpreter version is part of the provenance of the built file."""
    rng = random.Random(seed)
    candidates = []
    for name in _CODE_MODULES:
        source = _library_source(name)
        source_lines = source.splitlines()
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno - node.lineno >= lines[1] + 2:
                first = min([d.lineno for d in node.decorator_list] + [node.lineno])
                candidates.append((name, node.name, source_lines[first - 1 : node.end_lineno]))
    prompts, seen = [], set()
    for module, function, body in rng.sample(candidates, len(candidates)):
        text = "\n".join(body[: rng.randint(*lines)]).rstrip()
        if text in seen or not 3 <= text.count("\n") <= 14:
            continue
        seen.add(text)
        prompts.append(Prompt(f"code-{len(prompts):04d}", "code", text, None, {"module": module, "function": function}))
        if len(prompts) == n:
            break
    return prompts


# modules read only for the long passages of version 2 (none is a source of the short code prompts)
_CODE_MODULES_LONG = [
    "ast", "dataclasses", "enum", "contextlib", "threading", "subprocess", "pathlib", "socket", "tarfile", "gzip",
    "configparser", "urllib.parse", "urllib.request", "smtplib", "ftplib", "optparse", "pickle", "plistlib", "pstats",
    "sched", "selectors", "socketserver", "timeit", "trace", "typing", "weakref", "codecs", "cmd", "dis", "doctest",
    "filecmp", "fileinput", "getopt", "gettext", "mimetypes", "ntpath", "os", "pkgutil", "platform", "pyclbr", "quopri",
    "runpy", "site", "sysconfig", "bdb", "abc", "bz2", "lzma", "netrc", "pickletools", "py_compile", "zipimport",
    "xml.etree.ElementTree", "http.client", "http.cookies", "email.utils", "email.header", "logging.handlers",
    "concurrent.futures._base", "asyncio.tasks", "asyncio.queues", "unittest.util", "unittest.mock", "wsgiref.util",
    "importlib.util",
]  # fmt: skip


def code_passages(n: int, seed: int, lines: tuple[int, int] = (40, 60), exclude: set | frozenset = frozenset()) -> list[Prompt]:
    """Stretches of standard-library source: from a top-level function or class on through whatever follows it, cut
    after a number of lines drawn from ``lines`` (blank lines at the cut dropped).

    Passages from one module do not overlap, and none touches a function named in ``exclude`` (``(module, function)``
    pairs: the functions the short code prompts of version 1 open).
    """
    rng = random.Random(seed)
    sources, candidates, blocked = {}, [], {}
    for name in _CODE_MODULES + _CODE_MODULES_LONG:
        source = _library_source(name)
        sources[name] = source.splitlines()
        for node in ast.parse(source).body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            first = min([d.lineno for d in node.decorator_list] + [node.lineno])
            candidates.append((name, first))
            if (name, node.name) in exclude:
                blocked.setdefault(name, []).append((first, node.end_lineno))
    prompts: list[Prompt] = []
    used: dict[str, list] = {}
    for module, first in rng.sample(candidates, len(candidates)):
        body = sources[module][first - 1 : first - 1 + rng.randint(*lines)]
        while body and not body[-1].strip():
            body.pop()
        last = first + len(body) - 1
        if len(body) < lines[0] or any(a <= last and first <= b for a, b in used.get(module, []) + blocked.get(module, [])):
            continue
        used.setdefault(module, []).append((first, last))
        prompts.append(Prompt(f"codelong-{len(prompts):04d}", "code_long", "\n".join(body), None, {"module": module, "first_line": first, "last_line": last}))
        if len(prompts) == n:
            break
    return prompts


def python_version() -> str:
    return sys.version.split()[0]


# --- controls -----------------------------------------------------------------------------------------------------

_REPEAT_WORDS = ["the", "a", "of", "and", "cat", "one", "yes", "blue", "7", "x", "la", "ha", "go", "no", "dog", "red", "and so", "42", "ok", "A"]


def repeat_prompts(
    n: int, seed: int, counts: tuple[int, int] = (8, 48), prefix: str = "repeat", category: str = "control_repeat"
) -> list[Prompt]:
    """One word repeated a number of times drawn from ``counts`` (8 to 48 unless given), separated by spaces."""
    rng = random.Random(seed)
    words = [w for w in _REPEAT_WORDS if " " not in w]
    prompts = []
    for index in range(n):
        word, count = words[index % len(words)], rng.randint(*counts)
        prompts.append(Prompt(f"{prefix}-{index:04d}", category, " ".join([word] * count), None, {"word": word, "count": count}))
    return prompts


def shuffled_prompts(
    texts: list[str], ids: list[str], seed: int, prefix: str = "shuffle", category: str = "control_shuffle"
) -> list[Prompt]:
    """The words of each text in random order, separated by single spaces: the same content with the structure
    (and any paragraph breaks) removed."""
    rng = random.Random(seed)
    prompts = []
    for index, (text, source_id) in enumerate(zip(texts, ids)):
        words = text.split()
        shuffled = words[:]
        while shuffled == words:
            rng.shuffle(shuffled)
        prompts.append(Prompt(f"{prefix}-{index:04d}", category, " ".join(shuffled), None, {"shuffle_of": source_id}))
    return prompts
