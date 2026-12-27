"""Text, character vocabulary, splits and batches."""

from pathlib import Path

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parent.parent
PAN_TADEUSZ = ROOT / "pan_tadeusz.txt"


def clean_text(raw: str) -> str:
    """Keep only the poem: cut the title header and the license footer."""
    return raw[raw.index("Litwo! Ojczyzno moja!") : raw.rindex("-----")].strip()


def load_text(path: Path = PAN_TADEUSZ) -> str:
    """Read the poem without its header and footer."""
    return clean_text(path.read_text(encoding="utf-8"))


def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    """Map each distinct character to an ID, and each ID back to its character."""
    chars = sorted(set(text))
    return {ch: i for i, ch in enumerate(chars)}, dict(enumerate(chars))


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    """Turn text into IDs."""
    return [stoi[ch] for ch in text]


def decode(ids: list[int], itos: dict[int, str]) -> str:
    """Turn IDs into text."""
    return "".join(itos[i] for i in ids)


def make_splits(text: str, stoi: dict[str, int], train_frac: float = 0.9) -> tuple[Tensor, Tensor]:
    """Encode the text; the first part is for training, the rest for validation."""
    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    n_train = int(train_frac * len(data))
    return data[:n_train], data[n_train:]


def get_batch(data: Tensor, block_size: int, batch_size: int) -> tuple[Tensor, Tensor]:
    """Pick random chunks x, and y: the same chunks one character later."""
    starts = torch.randint(len(data) - block_size, (batch_size,)).tolist()
    x = torch.stack([data[i : i + block_size] for i in starts])  # (batch, time)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])  # (batch, time)
    return x, y
