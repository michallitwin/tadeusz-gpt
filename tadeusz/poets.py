"""Poems by five poets from Wolne Lektury: download, cleaning, passages and splits by whole work."""

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from http.client import HTTPSConnection

from tadeusz.data import ROOT

POEMS = ROOT / "data" / "poets.jsonl"
HOST = "wolnelektury.pl"
POETS = {
    "Mickiewicz": "adam-mickiewicz",
    "Słowacki": "juliusz-slowacki",
    "Syrokomla": "wladyslaw-syrokomla",
    "Konopnicka": "maria-konopnicka",
    "Tetmajer": "kazimierz-przerwa-tetmajer",
}

# Bielik was tuned on Beniowski. In Phase 6 the classifier must judge the style, not remember this poem.
LEFT_OUT = {"beniowski"}

# Footnotes, names of themes, editors' remarks, and verses quoted from others. They sit inside the stanzas.
NOT_THE_POEM = {"pe", "pa", "pr", "pt", "motyw", "uwaga", "extra", "zastepnik_wersu", "poezja_cyt", "motto"}
FOOTNOTES = {"pe", "pa", "pr", "pt"}

MIN_CHARS = 200  # a shorter poem or ending says too little about its author
TARGET_CHARS = 400  # a passage ends with the first verse that reaches this length
MIN_SHARED = 3  # this many long verses in common mean a second version, not an accident
MAX_PER_WORK = 40  # so that Pan Tadeusz is not most of what the model sees of Mickiewicz
# Chosen by the publisher of each edition, not by the poet, so they would give the answer away.
SAME_FOR_ALL = {"é": "e", "É": "E", "–": "—", "\ufeff": ""} | dict.fromkeys("«»„”“", '"')
SHARES = {"train": 0.7, "val": 0.15, "test": 0.15}


def read_text(element: ET.Element) -> str:
    """Join the text of an element, without the parts that are not the poem."""
    parts = [element.text or ""]
    for child in element:
        if child.tag not in NOT_THE_POEM:
            parts.append(read_text(child))
        parts.append(child.tail or "")  # the verse goes on after a footnote
    return "".join(parts)


def find_outside(element: ET.Element, tag: str, skipped: set[str]) -> list[ET.Element]:
    """Find the elements with this tag, but don't look inside the skipped ones."""
    found = []
    for child in element:
        if child.tag == tag:
            found.append(child)
        elif child.tag not in skipped:
            found += find_outside(child, tag, skipped)
    return found


def clean_stanza(raw: str) -> str:
    """Turn the source's notation into plain verses, one per line."""
    verses = [" ".join(verse.split()) for verse in re.split(r"/\s*\n", raw)]
    text = "\n".join(verse for verse in verses if verse)
    for old, new in {"---": "—", "--": "–", ",,": "„", '"': "”"}.items():
        text = text.replace(old, new)
    return text


def read_poem(xml: str) -> str:
    """Return the stanzas of a work, or an empty string if most of it is prose."""
    root = ET.fromstring(xml)
    stanzas = [clean_stanza(read_text(s)) for s in find_outside(root, "strofa", NOT_THE_POEM)]
    poem = "\n\n".join(s for s in stanzas if s)
    prose = sum(len(read_text(p)) for p in find_outside(root, "akap", FOOTNOTES))
    return poem if len(poem) > prose else ""


def long_verses(text: str) -> set[str]:
    """The verses long enough that two works don't share them by accident."""
    return {verse for verse in text.splitlines() if len(verse) > 15}


def drop_repeats(poems: list[dict]) -> list[dict]:
    """Leave out a poem that has several long verses in common with a longer one by the same poet."""
    kept, seen = [], {}
    for poem in sorted(poems, key=lambda p: -len(p["text"])):
        verses, known = long_verses(poem["text"]), seen.setdefault(poem["poet"], set())
        if len(verses & known) < MIN_SHARED:
            kept.append(poem)
            known |= verses
    return kept


def download() -> list[dict]:
    """Get every Polish poem by the five poets. About 1,250 small requests, one at a time."""
    # Binding to an IPv4 address skips IPv6, where this server does not always answer.
    connection = HTTPSConnection(HOST, timeout=30, source_address=("0.0.0.0", 0))

    def get(path: str) -> str:
        connection.request("GET", path.removeprefix(f"https://{HOST}"))
        response = connection.getresponse()
        body = response.read().decode("utf-8")
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}")
        return body

    poems = []
    for poet, author in POETS.items():
        slugs = dict.fromkeys(b["slug"] for b in json.loads(get(f"/api/authors/{author}/books/")))
        books = {slug: json.loads(get(f"/api/books/{slug}/")) for slug in slugs}
        for slug, book in books.items():
            work = top_work(slug, books)
            kinds = {kind["slug"] for kind in book["kinds"]}
            if book["language"] != "pol" or book["translators"] or book["children"] or "dramat" in kinds:
                continue
            if work in LEFT_OUT or not book.get("xml"):
                continue
            if text := read_poem(get(book["xml"])):
                poems.append(
                    {"poet": poet, "work": work, "title": book["title"], "url": book["url"], "text": text}
                )
    return drop_repeats(poems)


def top_work(slug: str, books: dict[str, dict]) -> str:
    """Find the cycle or volume a poem belongs to, or the poem itself if there is none."""
    while (parent := (books.get(slug) or {}).get("parent")) is not None:
        slug = parent["slug"]
    return slug


def even_out(text: str) -> str:
    """Write accents, dashes, quotation marks and the first letter of a verse in one way for all poets."""
    text = text.translate(str.maketrans(SAME_FOR_ALL))
    # Half of Tetmajer's verses start with a small letter, and almost none of the others' do.
    return re.sub(r"^\W*\w", lambda start: start.group().upper(), text, flags=re.MULTILINE)


def cut_passages(text: str) -> list[str]:
    """Cut a poem into passages of whole verses. A short ending joins the passage before it."""
    passages, current = [], ""
    for verse in text.splitlines(keepends=True):
        current += verse
        if len(current) >= TARGET_CHARS:
            passages.append(current)
            current = ""
    if len(current) >= MIN_CHARS or not passages:
        passages.append(current)
    else:
        passages[-1] += current
    return [p.strip() for p in passages if len(p.strip()) >= MIN_CHARS]


def pick_evenly[T](items: list[T], limit: int) -> list[T]:
    """Keep at most this many items, spread over the whole list."""
    if len(items) <= limit:
        return items
    return [items[i * len(items) // limit] for i in range(limit)]


def assign_splits(sizes: dict[str, int]) -> dict[str, str]:
    """Put each work of one poet, from the largest, into the split that is most short of passages."""
    missing = {name: share * sum(sizes.values()) for name, share in SHARES.items()}
    splits = {}
    for work in sorted(sizes, key=lambda w: (-sizes[w], w)):
        split = max(missing, key=lambda name: missing[name])
        splits[work] = split
        missing[split] -= sizes[work]
    return splits


def load_passages() -> list[dict]:
    """Read the saved poems as passages, each with its poet, work, title and split."""
    poems = [json.loads(line) for line in POEMS.read_text(encoding="utf-8").splitlines()]
    passages = []
    for poet in POETS:
        works: dict[str, list[dict]] = {}
        for poem in (p for p in poems if p["poet"] == poet):
            for text in cut_passages(even_out(poem["text"])):
                row = {"poet": poet, "work": poem["work"], "title": poem["title"], "text": text}
                works.setdefault(poem["work"], []).append(row)
        works = {work: pick_evenly(rows, MAX_PER_WORK) for work, rows in works.items()}
        splits = assign_splits({work: len(rows) for work, rows in works.items()})
        passages += [row | {"split": splits[work]} for work, rows in works.items() for row in rows]
    return passages


def find_names(texts: list[str]) -> set[str]:
    """Words with a capital letter in the middle of a sentence that are never written with a small one."""
    joined = "\n".join(texts)
    small = set(re.findall(r"\b[^\W\d_]+\b", joined)) & set(re.findall(r"\b[^\W\d_]+\b", joined.lower()))
    # A letter or a comma before the space means that no new sentence starts here.
    capital = {w for w in re.findall(r"(?<=[\w,] )[^\W\d_]+\b", joined) if w[0].isupper()}
    return {name for name in capital if name.lower() not in small}


def hide_names(text: str, names: set[str]) -> str:
    """Write X for every name, also at the start of a verse."""
    return re.sub(r"\b[^\W\d_]+\b", lambda word: "X" if word.group() in names else word.group(), text)


def load_split_texts(hidden_names: bool = False) -> dict[str, tuple[list[str], list[str]]]:
    """The passages and their poets, for each split."""
    passages = load_passages()
    names = find_names([p["text"] for p in passages]) if hidden_names else set()
    return {
        split: (
            [hide_names(p["text"], names) for p in passages if p["split"] == split],
            [p["poet"] for p in passages if p["split"] == split],
        )
        for split in SHARES
    }


def main() -> None:
    """Download the poems if they are not saved yet, then show how many passages each poet has."""
    if not POEMS.exists():
        lines = [json.dumps(poem, ensure_ascii=False) for poem in download()]
        POEMS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    passages = load_passages()
    counts = Counter((p["poet"], p["split"]) for p in passages)
    print(f"{'poet':<12}{'works':>6}" + "".join(f"{name:>7}" for name in SHARES))
    for poet in POETS:
        works = len({p["work"] for p in passages if p["poet"] == poet})
        print(f"{poet:<12}{works:>6}" + "".join(f"{counts[poet, name]:>7}" for name in SHARES))


if __name__ == "__main__":
    main()
