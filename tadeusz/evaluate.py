"""Measure loss on a whole set.

uv run python -m tadeusz.evaluate
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tadeusz.data import build_vocab, load_text, make_splits
from tadeusz.model import CHECKPOINT, load_model

WINDOW = 64


@torch.no_grad()
def whole_set_loss(model: nn.Module, data: Tensor, window: int = WINDOW) -> float:
    """Mean loss per character over the set, cut into windows that don't overlap."""
    device = next(model.parameters()).device
    n = (len(data) - 1) // window
    x = data[: n * window].view(n, window)  # (windows, time)
    y = data[1 : n * window + 1].view(n, window)  # (windows, time)

    was_training = model.training
    model.eval()
    total = 0.0
    for xb, yb in zip(x.split(256), y.split(256), strict=True):
        logits = model(xb.to(device))  # (batch, time, vocab)
        total += F.cross_entropy(logits.flatten(0, 1), yb.to(device).flatten(), reduction="sum").item()
    model.train(was_training)
    return total / (n * window)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a checkpoint on the validation set.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()

    text = load_text()
    _, val_data = make_splits(text, build_vocab(text)[0])
    print(
        f"{args.checkpoint.name}: validation loss {whole_set_loss(load_model(args.checkpoint), val_data):.4f}"
    )


if __name__ == "__main__":
    main()
