"""Train MiniGPT or the bigram baseline.

uv run python -m tadeusz.train --model minigpt --seed 0
uv run python -m tadeusz.train --name wider --d 128
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace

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
    d: int = 64
    n_blocks: int = 3
    cosine: bool = False
    batch_size: int = 32
    eval_every: int = 500
    seed: int = 0

    @property
    def eval_window(self) -> int:
        """MiniGPT is measured with its full context; the bigram looks at one character anyway."""
        return self.block_size if self.model == "minigpt" else WINDOW


PRESETS = {
    "minigpt": TrainConfig(model="minigpt", steps=5000, lr=1e-3, block_size=64),
    "bigram": TrainConfig(model="bigram", steps=3000, lr=1e-2, block_size=8),
}


def learning_rate(step: int, config: TrainConfig) -> float:
    """A constant rate, or one that falls along a cosine curve to a tenth of the start."""
    if not config.cosine:
        return config.lr
    progress = step / config.steps
    return config.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def train_model(
    model: nn.Module, train_data: Tensor, val_data: Tensor, config: TrainConfig
) -> list[tuple[int, float]]:
    """Train the model in place. Return its validation loss along the way, as (step, loss)."""
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    history = []
    model.train()
    for step in range(config.steps):
        if step % config.eval_every == 0:
            history.append((step, round(whole_set_loss(model, val_data, config.eval_window), 4)))
            print(f"step {step}: validation loss {history[-1][1]:.3f}", flush=True)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, config)
        x, y = get_batch(train_data, config.block_size, config.batch_size)
        logits = model(x.to(device))  # (batch, time, vocab)
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return history


def parse_args() -> tuple[TrainConfig, str, str]:
    """Read the settings, the name of the run and the device from the command line."""
    parser = argparse.ArgumentParser(description="Train a model on Pan Tadeusz.")
    parser.add_argument("--model", choices=PRESETS, default="minigpt")
    parser.add_argument("--name", help="name of the run in results/ and checkpoints/")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--block-size", type=int, help="context length in characters")
    parser.add_argument("--d", type=int, help="numbers per character inside the model")
    parser.add_argument("--n-blocks", type=int)
    parser.add_argument("--cosine", action="store_true", default=None, help="lower the learning rate")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu")
    args = vars(parser.parse_args())

    name, device = args.pop("name"), args.pop("device")
    changes = {key: value for key, value in args.items() if value is not None}
    config = replace(PRESETS[args["model"]], **changes)
    return config, f"{name or config.model}_steps{config.steps}_seed{config.seed}", device


def main() -> None:
    config, name, device = parse_args()
    text = load_text()
    stoi, _ = build_vocab(text)
    train_data, val_data = make_splits(text, stoi)

    torch.manual_seed(config.seed)
    shape = GPTConfig(len(stoi), d=config.d, n_blocks=config.n_blocks, block_size=config.block_size)
    model = BigramModel(len(stoi)) if config.model == "bigram" else MiniGPT(shape)
    model.to(device)

    start = time.perf_counter()
    history = train_model(model, train_data, val_data, config)
    val_loss, val_accuracy = whole_set_scores(model, val_data, config.eval_window)
    result = {
        "config": asdict(config),
        "device": device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_loss": round(whole_set_loss(model, train_data, config.eval_window), 4),
        "val_loss": round(val_loss, 4),
        "val_accuracy": round(val_accuracy, 4),
        "seconds": round(time.perf_counter() - start),
        "history": history,
    }

    for folder in ("results", "checkpoints"):
        (ROOT / folder).mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    torch.save({"config": asdict(shape), "weights": model.state_dict()}, ROOT / "checkpoints" / f"{name}.pt")
    print({key: value for key, value in result.items() if key != "history"})


if __name__ == "__main__":
    main()
