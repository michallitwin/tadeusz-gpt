"""Słowacki's Beniowski: cleaning, and splits by whole canto."""

import re

from tadeusz.data import ROOT

FILES = [ROOT / "data" / "beniowski_1_5.txt", ROOT / "data" / "beniowski_6_14.txt"]

# Each held-out set has one canto from the finished part (I-V) and one from the later drafts (VI-XIV).
VAL_CANTOS = ("IV", "XIII")
TEST_CANTOS = ("V", "XII")

# The model knows only the characters of Pan Tadeusz, so the others get the closest one it knows.
# An empty string removes the character. The keys В, п, е, р, д are Cyrillic: one Russian word in canto VII.
REPLACEMENTS = {
    "„": "«",
    "”": "»",
    "''": "»",  # a closing quote typed as two apostrophes, so it must come before the single one
    "'": "",
    "–": "—",
    "0": "O",  # a typo in the source: "0j!"
    "ö": "o",
    "ë": "e",
    "В": "W",
    "п": "p",
    "е": "e",
    "р": "r",
    "д": "d",
}


def split_cantos(raw: str) -> dict[str, str]:
    """Cut a file into cantos by their headings, without the title header and the license footer."""
    poem = raw[: raw.rindex("-----")]
    # The brackets keep the numbers: [header, "I", text of I, "II", text of II, ...]
    parts = re.split(r"^Pieśń ([IVX]+)$", poem, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def remove_markers(text: str) -> str:
    """Drop section numbers and dotted lines, which mark missing verses, and extra empty lines."""
    lines = [line for line in text.splitlines() if not re.fullmatch(r"\s*([IVX]+|[….]+)\s*", line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n")


def replace_unknown(text: str) -> tuple[str, dict[str, int]]:
    """Replace the characters the model doesn't know, and count each replacement."""
    counts = {}
    for old, new in REPLACEMENTS.items():
        counts[old] = text.count(old)
        text = text.replace(old, new)
    return text, counts


def clean_prompt(prompt: str, stoi: dict[str, int]) -> tuple[str, list[str]]:
    """Keep the characters TadeuszGPT knows, and list the ones that were skipped."""
    text = replace_unknown(prompt)[0]
    return "".join(c for c in text if c in stoi).strip(), sorted(set(text) - set(stoi))


def load_cantos(only_known: bool = True) -> dict[str, str]:
    """Read all 14 cantos, cleaned. only_known keeps to the characters TadeuszGPT has."""
    cantos = {}
    for path in FILES:
        for number, text in split_cantos(path.read_text(encoding="utf-8")).items():
            text = remove_markers(text)
            cantos[number] = replace_unknown(text)[0] if only_known else text
    return cantos


def load_splits(only_known: bool = True) -> dict[str, str]:
    """Join the cantos into the training, validation and test texts."""
    cantos = load_cantos(only_known)
    train_cantos = [n for n in cantos if n not in VAL_CANTOS + TEST_CANTOS]
    groups = {"train": train_cantos, "val": VAL_CANTOS, "test": TEST_CANTOS}
    return {name: "\n\n".join(cantos[n] for n in numbers) for name, numbers in groups.items()}
