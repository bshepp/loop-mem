"""Builders for the fixed prompt set (LOOPMEM.md section 8).

Every builder is deterministic given its arguments and returns ``Prompt`` records. For the probing categories the
prompt stops right before the answer, so the intermediate value is never written out in tokens, and the record carries
the answer and the intermediate values a probe will be checked against.

Categories: multi-digit addition with carries; two-hop factual questions (city -> country -> capital or currency);
in-context pointer chasing; prose continuation; code continuation; controls (one token repeated, shuffled words).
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


# --- code ---------------------------------------------------------------------------------------------------------

_CODE_MODULES = [
    "textwrap", "heapq", "bisect", "statistics", "fractions", "shlex", "string", "glob", "fnmatch", "posixpath",
    "colorsys", "calendar", "difflib", "random", "base64", "copy", "csv", "datetime", "functools", "inspect",
    "ipaddress", "json.encoder", "json.decoder", "keyword", "linecache", "locale", "operator", "pprint", "queue",
    "reprlib", "shutil", "stat", "tempfile", "tokenize", "traceback", "types", "uuid", "warnings", "zipfile", "argparse",
]  # fmt: skip


def code_prompts(n: int, seed: int, lines: tuple[int, int] = (4, 10)) -> list[Prompt]:
    """Openings of functions from the Python standard library of the running interpreter: the signature and the first
    few lines, cut mid-function. The interpreter version is part of the provenance of the built file."""
    rng = random.Random(seed)
    candidates = []
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    for name in _CODE_MODULES:
        # read from the library directory, not from the import system: some of these modules are frozen into the
        # interpreter and report no file of their own
        path = stdlib / (name.replace(".", "/") + ".py")
        if not path.exists():  # a package
            path = stdlib / name.replace(".", "/") / "__init__.py"
        source = path.read_text(encoding="utf-8")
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


def python_version() -> str:
    return sys.version.split()[0]


# --- controls -----------------------------------------------------------------------------------------------------

_REPEAT_WORDS = ["the", "a", "of", "and", "cat", "one", "yes", "blue", "7", "x", "la", "ha", "go", "no", "dog", "red", "and so", "42", "ok", "A"]


def repeat_prompts(n: int, seed: int) -> list[Prompt]:
    """One word repeated 8 to 48 times, separated by spaces."""
    rng = random.Random(seed)
    words = [w for w in _REPEAT_WORDS if " " not in w]
    prompts = []
    for index in range(n):
        word, count = words[index % len(words)], rng.randint(8, 48)
        prompts.append(Prompt(f"repeat-{index:04d}", "control_repeat", " ".join([word] * count), None, {"word": word, "count": count}))
    return prompts


def shuffled_prompts(texts: list[str], ids: list[str], seed: int) -> list[Prompt]:
    """The words of each text in random order: the same content with the structure removed."""
    rng = random.Random(seed)
    prompts = []
    for index, (text, source_id) in enumerate(zip(texts, ids)):
        words = text.split(" ")
        shuffled = words[:]
        while shuffled == words:
            rng.shuffle(shuffled)
        prompts.append(Prompt(f"shuffle-{index:04d}", "control_shuffle", " ".join(shuffled), None, {"shuffle_of": source_id}))
    return prompts
