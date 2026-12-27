"""Write text with a trained model.

uv run python -m tadeusz.generate "Litwo! Ojczyzno"
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from tadeusz.data import build_vocab, decode, encode, load_text
from tadeusz.model import CHECKPOINT, BigramModel, MiniGPT, load_model


@torch.no_grad()
def generate(
    model: MiniGPT | BigramModel,
    ids: list[int],
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 10,
) -> list[int]:
    """Add characters one at a time. Higher temperature is more random; top_k keeps the k likeliest."""
    model.eval()
    device = next(model.parameters()).device
    idx = torch.tensor([ids], device=device)  # (1, time)
    for _ in range(max_new_tokens):
        logits = model(idx[:, -model.config.block_size :])[:, -1] / temperature  # (1, vocab)
        if top_k is not None:
            kth_best = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth_best, float("-inf"))
        next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)  # (1, 1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx[0].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue a prompt in the style of Pan Tadeusz.")
    parser.add_argument("prompt", nargs="?", default="Litwo! Ojczyzno")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    stoi, itos = build_vocab(load_text())
    unknown = sorted(set(args.prompt) - set(stoi))
    if not args.prompt or unknown:
        parser.error(f"the prompt must not be empty or use characters outside the vocabulary: {unknown}")

    torch.manual_seed(args.seed)
    model = load_model(args.checkpoint)
    print(decode(generate(model, encode(args.prompt, stoi), args.length, args.temperature, args.top_k), itos))


if __name__ == "__main__":
    main()
