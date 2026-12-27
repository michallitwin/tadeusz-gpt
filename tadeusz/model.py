"""The bigram baseline and MiniGPT.

The layer names must stay as they are: the saved weights are stored under them.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tadeusz.data import ROOT

ORIGINAL = ROOT / "minigpt_pan_tadeusz.pt"
CHECKPOINT = ROOT / "tadeusz_gpt_v2.pt"


@dataclass(frozen=True)
class GPTConfig:
    """The shape of the model. The defaults match the original weights."""

    vocab_size: int = 87
    d: int = 64
    n_heads: int = 4
    n_blocks: int = 3
    block_size: int = 64
    dropout: float = 0.1


class BigramModel(nn.Module):
    """Predict the next character from the current one only: a lookup table."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.config = GPTConfig(vocab_size, block_size=1)  # generate() reads the context length here
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.table(x)  # (batch, time) -> (batch, time, vocab)


class Head(nn.Module):
    """One head of causal self-attention."""

    mask: Tensor

    def __init__(self, d: int, head_size: int, block_size: int) -> None:
        super().__init__()
        self.q = nn.Linear(d, head_size, bias=False)
        self.k = nn.Linear(d, head_size, bias=False)
        self.v = nn.Linear(d, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: Tensor) -> Tensor:
        t = x.shape[1]
        q, k, v = self.q(x), self.k(x), self.v(x)  # (batch, time, head_size)
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5  # (batch, time, time)
        scores = scores.masked_fill(self.mask[:t, :t] == 0, float("-inf"))
        return F.softmax(scores, dim=-1) @ v  # (batch, time, head_size)


class MultiHead(nn.Module):
    """Several heads side by side, mixed by one linear layer."""

    def __init__(self, d: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList([Head(d, d // n_heads, block_size) for _ in range(n_heads)])
        self.proj = nn.Linear(d, d)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(torch.cat([head(x) for head in self.heads], dim=-1))  # (batch, time, d)


class FeedForward(nn.Module):
    """A small network applied to each position on its own."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Block(nn.Module):
    """Attention, then feed-forward, each with a layer norm before and a residual around."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d)
        self.sa = MultiHead(config.d, config.n_heads, config.block_size)
        self.ln2 = nn.LayerNorm(config.d)
        self.ff = FeedForward(config.d)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop(self.sa(self.ln1(x)))
        return x + self.drop(self.ff(self.ln2(x)))


class MiniGPT(nn.Module):
    """Character and position embeddings, transformer blocks, scores for the next character."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d)
        self.pos_emb = nn.Embedding(config.block_size, config.d)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_blocks)])
        self.ln_f = nn.LayerNorm(config.d)
        self.head = nn.Linear(config.d, config.vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        positions = torch.arange(x.shape[1], device=x.device)
        h = self.tok_emb(x) + self.pos_emb(positions)  # (batch, time, d)
        return self.head(self.ln_f(self.blocks(h)))  # (batch, time, vocab)


def load_model(path: Path = CHECKPOINT, device: str = "cpu") -> MiniGPT:
    """Load a saved MiniGPT, ready for measuring or generating.

    The original file holds only weights. Newer ones also hold the shape of the model.
    """
    saved = torch.load(path, map_location=device, weights_only=True)
    if "config" not in saved:
        saved = {"config": {}, "weights": saved}
    model = MiniGPT(GPTConfig(**saved["config"]))
    model.load_state_dict(saved["weights"])
    return model.to(device).eval()
