"""The final measurement of Phase 2, on the two cantos of Beniowski that nothing was chosen on.

Run it once, after every setting is fixed. It needs the weights that tadeusz.finetune saves in checkpoints/.

uv run python -m tadeusz.final_test --device mps
"""

import argparse
import json
from pathlib import Path

import torch

from tadeusz.beniowski import load_splits
from tadeusz.data import ROOT, build_vocab, encode, load_text
from tadeusz.evaluate import whole_set_loss
from tadeusz.model import CHECKPOINT, load_model

# Chosen on the validation set.
VERSIONS = {
    "lora_r2": "2_lora_r2_lr0.001_steps3000",
    "lora_r4": "2_lora_r4_lr0.001_steps3000",
    "lora_r8": "2_lora_r8_lr0.001_steps3000",
    "full": "2_full_lr0.0001_steps3000",
}
SEEDS = (0, 1, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the tuned models on the test cantos.")
    parser.add_argument("--device", default="cpu")
    device = parser.parse_args().device

    stoi, _ = build_vocab(load_text())
    text = torch.tensor(encode(load_splits()["test"], stoi))

    def loss(path: Path) -> float:
        model = load_model(path, device)
        return round(whole_set_loss(model, text, model.config.block_size), 4)

    result = {"none": [loss(CHECKPOINT)]}
    for version, name in VERSIONS.items():
        result[version] = [loss(ROOT / "checkpoints" / f"{name}_seed{seed}.pt") for seed in SEEDS]
    (ROOT / "results" / "2_test.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
