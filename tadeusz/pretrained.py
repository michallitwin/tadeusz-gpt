"""Adapt a pretrained model to a poet with the PEFT library, and measure it before and after.

It runs on a Colab GPU, from bielik.ipynb. The tests run the same code on a tiny random model.
"""

import random
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BIELIK = "speakleash/Bielik-1.5B-v3"
BIELIK_REVISION = (
    "4b25049621bf3952a1fc9314c89773102eda0333"  # the exact version of the files, checked 2026-12-30
)

IGNORE = -100  # cross_entropy skips targets with this value

# Fixed before any training. Written for this project, so they are not lines from a poem.
PROMPTS = [
    "Nad stepem wschodził księżyc, a w starym dworze",
    "Rycerz zatrzymał konia i spojrzał na",
    "O moja młodości, gdzie jesteś? Czy jeszcze",
    "Panna stała przy oknie, a w ręku trzymała",
    "Szlachta zjechała się na ucztę i zaraz",
    "Morze było spokojne, tylko jeden żagiel",
    "Stary sługa otworzył bramę i rzekł:",
    "Kiedy umilkły działa, nad polem",
    "Poeto, po co piszesz, skoro nikt",
    "Jesienny wiatr przyniósł z daleka",
]


@dataclass(frozen=True)
class TuneConfig:
    """The settings of one LoRA run."""

    r: int = 16
    alpha: int = 32
    lr: float = 2e-4
    epochs: int = 3
    batch_size: int = 4
    block_size: int = 256  # tokens
    seed: int = 0
    micro_batch: int = 4  # blocks read at once; fewer need less memory and give the same training


def compute_dtype() -> torch.dtype:
    """The 16-bit format the GPU is fast at. The free Colab GPU, a T4, has no bfloat16."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def load_pretrained(name: str = BIELIK, revision: str | None = BIELIK_REVISION, bits: int = 16):
    """Load a model on the GPU in 16, 8 or 4 bits, with its tokenizer."""
    dtype = compute_dtype()
    quantization = {
        16: None,
        8: BitsAndBytesConfig(load_in_8bit=True),
        4: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype),
    }[bits]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=dtype, device_map={"": 0}, quantization_config=quantization
    )
    return model.eval(), tokenizer


def to_ids(tokenizer, text: str) -> list[int]:
    """Turn text into token IDs, without the special tokens."""
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def start_id(tokenizer) -> int:
    """The token that opens a text. Some models have no BOS token, so they get EOS."""
    return tokenizer.eos_token_id if tokenizer.bos_token_id is None else tokenizer.bos_token_id


def cut_passages(text: str, length: int = 1000) -> list[str]:
    """Cut a text into passages of whole lines, each of at least `length` characters except the last."""
    passages, current = [], ""
    for line in text.splitlines(keepends=True):
        current += line
        if len(current) >= length:
            passages.append(current)
            current = ""
    return passages + [current] if current.strip() else passages


def next_token_loss(logits: Tensor, targets: Tensor, reduction: str) -> Tensor:
    """Compare the prediction at each position with the token that comes after it."""
    logits = logits[:, :-1].float()  # (batch, time - 1, vocab)
    return F.cross_entropy(
        logits.flatten(0, 1), targets[:, 1:].flatten(), ignore_index=IGNORE, reduction=reduction
    )


@torch.no_grad()
def loss_per_character(
    model, tokenizer, passages: list[str], examples: str = "", batch_size: int = 4
) -> float:
    """The total loss on the passages, divided by their number of characters.

    Models cut text into different tokens, so the loss per token can't be compared between them.
    The examples are only read: the model sees them before each passage, but they don't count.
    """
    was_training = model.training
    model.eval()
    before = [start_id(tokenizer), *(to_ids(tokenizer, examples) if examples else [])]
    total = 0.0
    for i in range(0, len(passages), batch_size):
        rows = [to_ids(tokenizer, passage) for passage in passages[i : i + batch_size]]
        longest = max(len(row) for row in rows)
        x = torch.tensor([before + row + [0] * (longest - len(row)) for row in rows], device=model.device)
        targets = torch.tensor(
            [[IGNORE] * len(before) + row + [IGNORE] * (longest - len(row)) for row in rows],
            device=model.device,
        )
        # The padding is on the right, so no real token ever looks at it and no attention mask is needed.
        total += next_token_loss(model(input_ids=x).logits, targets, "sum").item()
    model.train(was_training)
    return total / sum(len(passage) for passage in passages)


def add_lora(model, config: TuneConfig):
    """The same idea as tadeusz/lora.py: freeze the model and train A and B next to q and v."""
    torch.manual_seed(config.seed)  # A starts random
    lora = LoraConfig(
        r=config.r, lora_alpha=config.alpha, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    )
    return get_peft_model(model, lora)


def cut_blocks(tokenizer, text: str, block_size: int) -> Tensor:
    """Cut the text into blocks of the same number of tokens, each with the start token in front."""
    ids = to_ids(tokenizer, text)
    n = len(ids) // block_size
    blocks = torch.tensor(ids[: n * block_size]).view(n, block_size)  # (blocks, block_size)
    start = torch.full((n, 1), start_id(tokenizer))
    return torch.cat([start, blocks], dim=1)  # (blocks, block_size + 1)


def tune(
    model,
    tokenizer,
    train_text: str,
    val_passages: list[str],
    config: TuneConfig,
    max_steps: int | None = None,
) -> dict:
    """Train A and B in place, and keep them from the epoch with the lowest validation loss."""
    blocks = cut_blocks(tokenizer, train_text, config.block_size)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=config.lr)
    device = model.device.type
    # Tiny float16 gradients would round to zero, so the scaler enlarges them in the backward pass.
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda" and model.dtype == torch.float16)
    shuffle = random.Random(config.seed)

    history, best_loss, best = [], float("inf"), {}
    step, start = 0, time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = list(range(len(blocks)))
        shuffle.shuffle(order)
        total, batches = 0.0, 0
        for i in range(0, len(order), config.batch_size):
            x = blocks[order[i : i + config.batch_size]].to(device)  # (batch, block_size + 1)
            optimizer.zero_grad()
            # The gradients of the parts add up to the gradient of the whole batch.
            for part in x.split(config.micro_batch):
                with torch.autocast(device, dtype=model.dtype, enabled=device == "cuda"):
                    logits = model(input_ids=part).logits
                loss = next_token_loss(logits, part, "mean") * len(part) / len(x)
                scaler.scale(loss).backward()
                total += loss.item()
            scaler.step(optimizer)
            scaler.update()
            batches, step = batches + 1, step + 1
            if step == max_steps:
                return {"steps": step, "seconds_per_step": (time.perf_counter() - start) / step}

        val_loss = loss_per_character(model, tokenizer, val_passages)
        history.append({"epoch": epoch, "train_loss_per_token": total / batches, "val_loss": val_loss})
        print(f"epoch {epoch}: training {total / batches:.3f} per token, validation {val_loss:.4f} per char")
        if val_loss < best_loss:
            best_loss, best = val_loss, {name: p.detach().clone() for name, p in trainable.items()}

    with torch.no_grad():
        for name, p in trainable.items():
            p.copy_(best[name])
    model.eval()
    return {
        "trainable": sum(p.numel() for p in trainable.values()),
        "steps": step,
        "seconds": round(time.perf_counter() - start),
        "history": history,
    }


@torch.no_grad()
def write(model, tokenizer, prompt: str, examples: str = "", new_tokens: int = 100, seed: int = 0) -> str:
    """Continue a prompt. The sampling settings are the same for every version."""
    torch.manual_seed(seed)
    model.eval()
    ids = [start_id(tokenizer), *to_ids(tokenizer, examples + prompt)]
    x = torch.tensor([ids], device=model.device)
    output = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        max_new_tokens=new_tokens,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )
    # Decoding only the new tokens would lose the space before the first word, so decode all and cut.
    read = tokenizer.decode(ids, skip_special_tokens=True)
    return prompt + tokenizer.decode(output[0], skip_special_tokens=True)[len(read) :]


def tokens_per_second(model, tokenizer, new_tokens: int = 100, rounds: int = 3) -> list[float]:
    """The speed of writing exactly `new_tokens` tokens, measured a few times after one warm-up."""
    x = torch.tensor([[start_id(tokenizer), *to_ids(tokenizer, PROMPTS[0])]], device=model.device)
    speeds = []
    for _ in range(rounds + 1):
        start = time.perf_counter()
        model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            min_new_tokens=new_tokens,
            max_new_tokens=new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        speeds.append(new_tokens / (time.perf_counter() - start))
    return speeds[1:]
