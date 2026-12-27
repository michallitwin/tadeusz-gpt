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
def whole_set_scores(model: nn.Module, data: Tensor, window: int = WINDOW) -> tuple[float, float]:
    """Loss per character and next-character accuracy, over windows that don't overlap."""
    device = next(model.parameters()).device
    n = (len(data) - 1) // window
    x = data[: n * window].view(n, window)  # (windows, time)
    y = data[1 : n * window + 1].view(n, window)  # (windows, time)

    was_training = model.training
    model.eval()
    total, correct = 0.0, 0
    for xb, yb in zip(x.split(256), y.split(256), strict=True):
        logits = model(xb.to(device))  # (batch, time, vocab)
        targets = yb.to(device)
        total += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").item()
        correct += int((logits.argmax(dim=-1) == targets).sum())
    model.train(was_training)
    return total / (n * window), correct / (n * window)


def whole_set_loss(model: nn.Module, data: Tensor, window: int = WINDOW) -> float:
    """Loss per character over the whole set."""
    return whole_set_scores(model, data, window)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a checkpoint on the validation set.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()

    text = load_text()
    _, val_data = make_splits(text, build_vocab(text)[0])
    model = load_model(args.checkpoint)
    loss, accuracy = whole_set_scores(model, val_data, model.config.block_size)
    print(f"{args.checkpoint.name}: validation loss {loss:.4f}, next character right {accuracy:.1%}")


if __name__ == "__main__":
    main()
