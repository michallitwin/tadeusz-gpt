"""Quantization from scratch: store the weights of the linear layers as int8 instead of float32.

uv run python -m tadeusz.quantize
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tadeusz.data import ROOT, build_vocab, encode, load_text, make_splits
from tadeusz.evaluate import whole_set_loss
from tadeusz.generate import generate
from tadeusz.model import CHECKPOINT, MiniGPT, load_model

LARGEST = 127  # int8 goes from -128 to 127; without -128 the range is the same on both sides of zero
ROUNDS = 5
CHARACTERS = 500


def quantize(weight: Tensor, per_row: bool) -> tuple[Tensor, Tensor]:
    """Turn float weights into int8 and a scale: one for the whole layer, or one per output row."""
    # Per row: (out, 1). Per layer: one number.
    largest = weight.abs().amax(dim=1, keepdim=True) if per_row else weight.abs().max()
    scale = largest.clamp(min=1e-8) / LARGEST  # the clamp avoids dividing by zero when all weights are zero
    return torch.round(weight / scale).to(torch.int8), scale


class QuantLinear(nn.Module):
    """A linear layer that stores int8 weights and turns them back into floats each time it runs."""

    weight: Tensor
    scale: Tensor
    bias: Tensor | None

    def __init__(self, layer: nn.Linear, per_row: bool) -> None:
        super().__init__()
        weight, scale = quantize(layer.weight.detach(), per_row)
        self.register_buffer("weight", weight)  # (out, in)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach())

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight * self.scale, self.bias)


def quantize_model(model: MiniGPT, per_row: bool) -> None:
    """Replace every linear layer. Embeddings, layer norms and biases stay float32."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, QuantLinear(child, per_row))


def weight_bytes(model: nn.Module) -> int:
    """The size of everything the model has learned. The causal masks are not learned, so they don't count."""
    return sum(t.numel() * t.element_size() for name, t in model.state_dict().items() if "mask" not in name)


def characters_per_second(model: MiniGPT, prompt: list[int]) -> float:
    """The speed of writing one text."""
    start = time.perf_counter()
    generate(model, prompt, CHARACTERS)
    return CHARACTERS / (time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare float32 with int8 weights, on the CPU.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    path = parser.parse_args().checkpoint

    text = load_text()
    stoi, _ = build_vocab(text)
    _, val_data = make_splits(text, stoi)
    prompt = encode("Litwo! Ojczyzno", stoi)

    models = {name: load_model(path) for name in ("float32", "int8_per_layer", "int8_per_row")}
    quantize_model(models["int8_per_layer"], per_row=False)
    quantize_model(models["int8_per_row"], per_row=True)

    # The versions take turns, so that a busy moment on the computer doesn't slow down only one of them.
    speeds = {name: [] for name in models}
    for _ in range(ROUNDS):
        for name, model in models.items():
            speeds[name].append(characters_per_second(model, prompt))

    result = {}
    for name, model in models.items():
        result[name] = {
            "bytes": weight_bytes(model),
            "val_loss": round(whole_set_loss(model, val_data, model.config.block_size), 5),
            "characters_per_second": [round(speed) for speed in speeds[name]],
        }
        print(name, result[name], "median speed", round(statistics.median(speeds[name])))
    (ROOT / "results" / f"3_{path.stem}.json").write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
