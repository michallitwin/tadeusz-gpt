"""Adapt TadeuszGPT v2 to Beniowski with LoRA or full fine-tuning, or only measure it.

uv run python -m tadeusz.finetune --method lora --r 4 --seed 0 --device mps
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from tadeusz.beniowski import load_splits
from tadeusz.data import ROOT, build_vocab, encode, load_text, make_splits
from tadeusz.evaluate import whole_set_loss
from tadeusz.lora import add_lora, count_trainable, merge_lora
from tadeusz.model import MiniGPT, load_model
from tadeusz.train import TrainConfig, train_model


@dataclass(frozen=True)
class FinetuneConfig:
    """The settings of one run. r and alpha matter only for LoRA."""

    method: str
    steps: int
    lr: float
    seed: int
    r: int
    alpha: float

    @property
    def name(self) -> str:
        """The name of the run in results/ and checkpoints/."""
        if self.method == "none":
            return "2_none"
        method = f"lora_r{self.r}" if self.method == "lora" else self.method
        return f"2_{method}_lr{self.lr:g}_steps{self.steps}_seed{self.seed}"


def load_data() -> dict[str, Tensor]:
    """Encode the texts with the vocabulary of Pan Tadeusz. The test set stays out until the end."""
    poem = load_text()
    stoi, _ = build_vocab(poem)
    splits = load_splits()
    return {
        "beniowski_train": torch.tensor(encode(splits["train"], stoi)),
        "beniowski_val": torch.tensor(encode(splits["val"], stoi)),
        "pan_tadeusz_val": make_splits(poem, stoi)[1],
    }


def finetune(model: MiniGPT, data: dict[str, Tensor], config: FinetuneConfig) -> dict:
    """Train the model in place on Beniowski. Return its trained parameters and history."""
    if config.method == "none":
        return {"trainable": 0, "history": []}
    if config.method == "lora":
        add_lora(model, config.r, config.alpha)
    trainable = count_trainable(model)
    settings = TrainConfig("minigpt", config.steps, config.lr, model.config.block_size, seed=config.seed)
    history = train_model(model, data["beniowski_train"], data["beniowski_val"], settings)
    if config.method == "lora":
        merge_lora(model)  # the saved file then loads like any other TadeuszGPT
    return {"trainable": trainable, "history": history}


def parse_args() -> tuple[FinetuneConfig, str]:
    """Read the settings and the device from the command line."""
    parser = argparse.ArgumentParser(description="Adapt TadeuszGPT v2 to Beniowski.")
    parser.add_argument("--method", choices=["none", "lora", "full"], default="lora")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--r", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=8)
    parser.add_argument("--device", default="cpu")
    args = vars(parser.parse_args())
    device = args.pop("device")
    return FinetuneConfig(**args), device


def main() -> None:
    config, device = parse_args()
    data = load_data()
    torch.manual_seed(config.seed)
    model = load_model(device=device)

    start = time.perf_counter()
    result = {"config": asdict(config), "device": device, **finetune(model, data, config)}
    for name, text in data.items():
        result[f"{name}_loss"] = round(whole_set_loss(model, text, model.config.block_size), 4)
    result["seconds"] = round(time.perf_counter() - start)

    for folder in ("results", "checkpoints"):
        (ROOT / folder).mkdir(exist_ok=True)
    (ROOT / "results" / f"{config.name}.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    if config.method != "none":
        saved = {"config": asdict(model.config), "weights": model.state_dict()}
        torch.save(saved, ROOT / "checkpoints" / f"{config.name}.pt")
    print({key: value for key, value in result.items() if key != "history"})


if __name__ == "__main__":
    main()
