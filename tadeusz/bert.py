"""Guess the poet of a passage with HerBERT, a Polish BERT model, fine-tuned on our poets.

It runs on a Colab GPU, from classifier.ipynb. The tests run the same code on a tiny random model.
"""

import copy
import json
import random
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from tadeusz.classify import score
from tadeusz.data import ROOT
from tadeusz.poets import POETS, load_split_texts

HERBERT = "allegro/herbert-base-cased"
HERBERT_REVISION = "50e33e0567be0c0b313832314c586e3df0dc2297"  # the exact files, checked 2027-01-01
NAMES = list(POETS)


@dataclass(frozen=True)
class BertConfig:
    """The settings of one fine-tuning run. Fixed before the first run."""

    lr: float = 2e-5
    epochs: int = 5
    batch_size: int = 16
    max_tokens: int = 256
    seed: int = 0


def load_herbert(seed: int):
    """Load HerBERT with a new, random last layer: 768 numbers -> one score per poet."""
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(HERBERT, revision=HERBERT_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        HERBERT, revision=HERBERT_REVISION, num_labels=len(NAMES)
    )
    return model.to("cuda"), tokenizer


def class_weights(poets: list[str]) -> Tensor:
    """A mistake on a poet with few passages costs more, as in the TF-IDF classifier."""
    return torch.tensor([len(poets) / (len(NAMES) * poets.count(name)) for name in NAMES])


def to_batch(tokenizer, texts: list[str], max_tokens: int, device: torch.device) -> dict[str, Tensor]:
    """Turn passages into token IDs of equal length. The mask tells the model what is only padding."""
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_tokens, return_tensors="pt")
    return {key: batch[key].to(device) for key in ("input_ids", "attention_mask")}  # (batch, time)


@torch.no_grad()
def guess(model, tokenizer, texts: list[str], config: BertConfig) -> list[str]:
    """The most likely poet of each passage."""
    model.eval()
    guesses = []
    for i in range(0, len(texts), config.batch_size):
        batch = to_batch(tokenizer, texts[i : i + config.batch_size], config.max_tokens, model.device)
        logits = model(**batch).logits  # (batch, poets)
        guesses += [NAMES[j] for j in logits.argmax(dim=1).tolist()]
    return guesses


def fine_tune(
    model,
    tokenizer,
    train: tuple[list[str], list[str]],
    val: tuple[list[str], list[str]],
    config: BertConfig,
    max_steps: int | None = None,
) -> dict:
    """Train all weights in place, and keep those from the epoch with the best validation macro F1."""
    texts, poets = train
    device = model.device
    weights = class_weights(poets).to(device)
    labels = torch.tensor([NAMES.index(poet) for poet in poets], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    on_gpu = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=on_gpu)  # keeps tiny float16 gradients above zero
    shuffle = random.Random(config.seed)

    history, best_f1, best = [], -1.0, {}
    step, start = 0, time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = list(range(len(texts)))
        shuffle.shuffle(order)
        total = 0.0
        for i in range(0, len(order), config.batch_size):
            rows = order[i : i + config.batch_size]
            batch = to_batch(tokenizer, [texts[row] for row in rows], config.max_tokens, device)
            optimizer.zero_grad()
            with torch.autocast(device.type, dtype=torch.float16, enabled=on_gpu):
                logits = model(**batch).logits  # (batch, poets)
            loss = F.cross_entropy(logits.float(), labels[rows], weight=weights)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(rows)
            step += 1
            if step == max_steps:
                return {"steps": step, "seconds_per_step": (time.perf_counter() - start) / step}

        val_f1 = score(val[1], guess(model, tokenizer, val[0], config))["macro_f1"]
        history.append({"epoch": epoch, "train_loss": round(total / len(texts), 4), "val_macro_f1": val_f1})
        print(f"epoch {epoch}: training loss {total / len(texts):.3f}, validation macro F1 {val_f1:.3f}")
        if val_f1 > best_f1:
            best_f1, best = val_f1, copy.deepcopy(model.state_dict())

    model.load_state_dict(best)
    return {"config": asdict(config), "seconds": round(time.perf_counter() - start), "history": history}


def run(seed: int, hidden_names: bool) -> dict:
    """Fine-tune HerBERT once, measure it, and save the scores and every guess to results/."""
    splits = load_split_texts(hidden_names)
    model, tokenizer = load_herbert(seed)
    config = BertConfig(seed=seed)
    result = fine_tune(model, tokenizer, splits["train"], splits["val"], config)
    for split in ("val", "test"):
        texts, poets = splits[split]
        guesses = guess(model, tokenizer, texts, config)
        result[split] = score(poets, guesses) | {"guesses": guesses}

    name = f"herbert{'_hidden_names' if hidden_names else ''}_seed{seed}"
    path = ROOT / "results" / f"5_{name}.json"
    path.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    if seed == 0 and not hidden_names:  # the one the demo and Phase 6 will use
        model.half().save_pretrained(ROOT / "checkpoints" / name)
        tokenizer.save_pretrained(ROOT / "checkpoints" / name)
    return result
