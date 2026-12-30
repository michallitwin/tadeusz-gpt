"""Measure other pretrained models the same way as Bielik 1.5B in bielik.ipynb.

It runs on a Colab GPU, from compare.ipynb.
"""

import gc
import json
from dataclasses import asdict, dataclass

import torch

from tadeusz.data import ROOT
from tadeusz.pretrained import (
    PROMPTS,
    TuneConfig,
    add_lora,
    cut_passages,
    load_pretrained,
    loss_per_character,
    tune,
    write,
)


@dataclass(frozen=True)
class Candidate:
    """A model on Hugging Face, the exact version of its files and its training settings."""

    name: str
    revision: str
    config: TuneConfig


# The settings of Bielik 1.5B, fixed before these models were measured.
# Bielik 4.5B reads one block at a time to fit on the free GPU. It still learns from four per step.
CANDIDATES = {
    "qwen3_1.7b": Candidate("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", TuneConfig()),
    "bielik_4.5b": Candidate(
        "speakleash/Bielik-4.5B-v3", "bbe76e983911839bb163138a65770ef0d2a9c18f", TuneConfig(micro_batch=1)
    ),
}


def measure(model, tokenizer, passages: list[str], examples: str = "") -> float:
    """One passage at a time: slower, but long prompts then fit in memory. The loss is the same."""
    return loss_per_character(model, tokenizer, passages, examples, batch_size=1)


def run(key: str, splits: dict[str, str]) -> dict:
    """Measure one model, tune it with LoRA, measure it again, and save the scores, texts and adapter."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # give back the memory of the model before
        torch.cuda.reset_peak_memory_stats()
    candidate = CANDIDATES[key]
    val, test = cut_passages(splits["val"]), cut_passages(splits["test"])
    examples = "".join(cut_passages(splits["train"])[:2])

    model, tokenizer = load_pretrained(candidate.name, candidate.revision)
    result: dict = {
        "model": candidate.name,
        "revision": candidate.revision,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
        "dtype": str(model.dtype),
        "bytes": model.get_memory_footprint(),
        "config": asdict(candidate.config),
    }
    print(f"{candidate.name}: {result['bytes'] / 1e9:.2f} GB. Measuring it before training.")
    result["val_loss"] = {
        "untuned": measure(model, tokenizer, val),
        "examples": measure(model, tokenizer, val, examples),
    }
    result["test_loss"] = {
        "untuned": measure(model, tokenizer, test),
        "examples": measure(model, tokenizer, test, examples),
    }
    samples = {"untuned": [write(model, tokenizer, prompt) for prompt in PROMPTS]}

    print("Training.")
    tuned = add_lora(model, candidate.config)
    result["training"] = tune(tuned, tokenizer, splits["train"], val, candidate.config)
    result["peak_bytes"] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    tuned.save_pretrained(str(ROOT / "checkpoints" / f"{key}_beniowski"))

    result["val_loss"]["lora"] = measure(tuned, tokenizer, val)
    result["test_loss"]["lora"] = measure(tuned, tokenizer, test)
    samples["lora"] = [write(tuned, tokenizer, prompt) for prompt in PROMPTS]

    folder = ROOT / "results"
    (folder / f"4_{key}.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    (folder / f"4_{key}_samples.json").write_text(
        json.dumps({"prompts": PROMPTS, **samples}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print("BEFORE:", samples["untuned"][0], "\n\nAFTER:", samples["lora"][0], "\n")
    return {"validation": result["val_loss"], "test": result["test_loss"]}
