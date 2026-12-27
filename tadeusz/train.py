"""Train MiniGPT or the bigram baseline.

uv run python -m tadeusz.train --model minigpt --seed 0
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tadeusz.data import ROOT, build_vocab, get_batch, load_text, make_splits
from tadeusz.evaluate import WINDOW, whole_set_loss, whole_set_scores
from tadeusz.model import BigramModel, GPTConfig, MiniGPT


@dataclass(frozen=True)
class TrainConfig:
    """The settings of one training run."""

    model: str
    steps: int
    lr: float
    block_size: int
    batch_size: int = 32
    eval_every: int = 500
    eval_window: int = WINDOW
    seed: int = 0


PRESETS = {
    "minigpt": TrainConfig(model="minigpt", steps=5000, lr=1e-3, block_size=64),
    "bigram": TrainConfig(model="bigram", steps=3000, lr=1e-2, block_size=8),
}


def train_model(model: nn.Module, train_data: Tensor, val_data: Tensor, config: TrainConfig) -> None:
    """Train the model in place and print its validation loss along the way."""
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    model.train()
    for step in range(config.steps):
        if step % config.eval_every == 0:
            loss = whole_set_loss(model, val_data, config.eval_window)
            print(f"step {step}: validation loss {loss:.3f}", flush=True)
        x, y = get_batch(train_data, config.block_size, config.batch_size)
        logits = model(x.to(device))  # (batch, time, vocab)
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a model on Pan Tadeusz.")
    parser.add_argument("--model", choices=PRESETS, default="minigpt")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    preset = PRESETS[args.model]
    steps = preset.steps if args.steps is None else args.steps
    config = TrainConfig(**{**asdict(preset), "steps": steps, "seed": args.seed})

    text = load_text()
    stoi, _ = build_vocab(text)
    train_data, val_data = make_splits(text, stoi)

    torch.manual_seed(config.seed)
    model = BigramModel(len(stoi)) if config.model == "bigram" else MiniGPT(GPTConfig(vocab_size=len(stoi)))
    model.to(args.device)

    start = time.perf_counter()
    train_model(model, train_data, val_data, config)
    val_loss, val_accuracy = whole_set_scores(model, val_data, config.eval_window)
    result = {
        "config": asdict(config),
        "device": args.device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_loss": round(whole_set_loss(model, train_data, config.eval_window), 4),
        "val_loss": round(val_loss, 4),
        "val_accuracy": round(val_accuracy, 4),
        "seconds": round(time.perf_counter() - start),
    }

    name = f"{config.model}_steps{config.steps}_seed{config.seed}"
    for folder in ("results", "checkpoints"):
        (ROOT / folder).mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    torch.save(model.state_dict(), ROOT / "checkpoints" / f"{name}.pt")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
