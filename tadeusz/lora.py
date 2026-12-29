"""LoRA from scratch: freeze a trained model and learn a small correction next to some of its layers."""

import torch
import torch.nn as nn
from torch import Tensor

from tadeusz.model import Head, MiniGPT

TARGETS = ("q", "v")


class LoRALinear(nn.Module):
    """A frozen linear layer plus a small trainable correction: base(x) + (alpha / r) * B(A(x))."""

    def __init__(self, base: nn.Linear, r: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        device = base.weight.device
        self.A = nn.Linear(base.in_features, r, bias=False, device=device)
        self.B = nn.Linear(r, base.out_features, bias=False, device=device)
        # B = 0 makes the correction zero, so training starts from exactly the old model.
        # A must not be zero too: each one's gradient is multiplied by the other, so neither would ever move.
        nn.init.normal_(self.A.weight, std=0.02)
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    def forward(self, x: Tensor) -> Tensor:
        # A: (batch, time, d) -> (batch, time, r), then B: -> (batch, time, head_size)
        return self.base(x) + self.scale * self.B(self.A(x))

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Add the correction to the frozen weights and return one ordinary layer."""
        self.base.weight += self.scale * self.B.weight @ self.A.weight  # (head_size, d)
        return self.base


def add_lora(model: MiniGPT, r: int = 4, alpha: float = 8) -> None:
    """Freeze the whole model, then put LoRA on q and v in every head."""
    model.requires_grad_(False)
    for head in [m for m in model.modules() if isinstance(m, Head)]:
        for name in TARGETS:
            setattr(head, name, LoRALinear(getattr(head, name), r, alpha))


def merge_lora(model: MiniGPT) -> None:
    """Turn every LoRA layer back into an ordinary one, keeping what it learned."""
    for head in [m for m in model.modules() if isinstance(m, Head)]:
        for name in TARGETS:
            setattr(head, name, getattr(head, name).merge())


def count_trainable(model: nn.Module) -> int:
    """Count the parameters that training may change."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
