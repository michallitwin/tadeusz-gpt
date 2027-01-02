"""Does generated text sound like Słowacki? Write passages, then score their style and check for copying.

The passages of Bielik are written on a Colab GPU, from style.ipynb, and those of Gemini by tadeusz/gemini.py.
The scoring runs on any computer and uses every file of passages that exists:

uv run python -m tadeusz.style
"""

import json
import re

import torch
from peft import PeftModel
from sklearn.pipeline import Pipeline

from tadeusz.beniowski import TEST_CANTOS, load_cantos, load_splits
from tadeusz.classify import TfidfConfig, build_classifier
from tadeusz.compare import CANDIDATES
from tadeusz.data import ROOT
from tadeusz.poets import cut_passages, even_out, load_split_texts
from tadeusz.pretrained import PROMPTS, load_pretrained, start_id, to_ids
from tadeusz.pretrained import cut_passages as cut_long_passages

TARGET_POET = "Słowacki"
ADAPTER = "majkelo33/bielik-4.5b-beniowski-lora"
ADAPTER_REVISION = "9a135dcbb33947e253f684c11017263793fbbe07"

# Fixed before any passage was written.
PER_PROMPT = 10  # with ten prompts, 100 passages per version
NEW_TOKENS = 200
MIN_CHARS, MAX_CHARS = 400, 640  # the lengths the classifier was trained on
RUN = 5  # this many words in a row that are also in Beniowski count as copied


def load_examples() -> str:
    """The same 2,000 characters of Beniowski that Phase 4 put in front of the prompt."""
    return "".join(cut_long_passages(load_splits(only_known=False)["train"])[:2])


def take_passage(text: str) -> str:
    """Cut generated text to the length of the classifier's passages, after a whole verse if it can."""
    text = text.strip()
    end = text.find("\n", MIN_CHARS)
    if end == -1 or end > MAX_CHARS:  # prose has no verses, so it ends after a whole word
        end = len(text) if len(text) <= MAX_CHARS else text.rfind(" ", 0, MAX_CHARS)
    return text[:end].strip()


@torch.no_grad()
def write_many(model, tokenizer, prompt: str, examples: str = "", count: int = PER_PROMPT, seed: int = 0):
    """Continue one prompt several times. Return only the new text, without the prompt."""
    torch.manual_seed(seed)
    ids = [start_id(tokenizer), *to_ids(tokenizer, examples + prompt)]
    read = len(tokenizer.decode(ids, skip_special_tokens=True))
    x = torch.tensor([ids], device=model.device)
    texts = []
    for _ in range(0, count, 5):  # five at a time fit in the memory of the free GPU
        output = model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            min_new_tokens=NEW_TOKENS,  # otherwise some texts end after a few words
            max_new_tokens=NEW_TOKENS,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            num_return_sequences=5,
            pad_token_id=tokenizer.eos_token_id,
        )
        texts += [tokenizer.decode(row, skip_special_tokens=True)[read:] for row in output]
    return texts[:count]


def save_samples(version: str, samples: list[dict]) -> None:
    """Keep the whole texts, so the scoring can be repeated without the model."""
    path = ROOT / "results" / f"6_samples_{version}.json"
    path.write_text(json.dumps(samples, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def write_bielik() -> None:
    """Write 100 texts with each version of Bielik 4.5B: untuned, with examples, and with LoRA."""
    base = CANDIDATES["bielik_4.5b"]
    model, tokenizer = load_pretrained(base.name, base.revision)

    def write_version(version: str, writer, examples: str = "") -> None:
        samples = []
        for i, prompt in enumerate(PROMPTS):
            texts = write_many(writer, tokenizer, prompt, examples, seed=i)
            samples += [{"prompt": prompt, "text": text} for text in texts]
            print(f"{version}: {len(samples)} texts", flush=True)
        save_samples(version, samples)

    write_version("untuned", model)
    write_version("examples", model, load_examples())
    tuned = PeftModel.from_pretrained(model, ADAPTER, revision=ADAPTER_REVISION).eval()
    write_version("lora", tuned)


def to_words(text: str) -> list[str]:
    """Lowercase words without punctuation, so a changed comma doesn't hide a copy."""
    return re.findall(r"\w+", text.lower())


def find_runs(text: str) -> set[tuple[str, ...]]:
    """Every sequence of RUN words in the text."""
    words = to_words(text)
    return {tuple(words[i : i + RUN]) for i in range(len(words) - RUN + 1)}


def copied_share(text: str, source: set[tuple[str, ...]]) -> float:
    """The share of words that are inside a sequence of RUN words found in the source."""
    words = to_words(text)
    copied = set()
    for i in range(len(words) - RUN + 1):
        if tuple(words[i : i + RUN]) in source:
            copied.update(range(i, i + RUN))
    return len(copied) / max(len(words), 1)


def train_classifier() -> Pipeline:
    """The classifier of Phase 5, trained again. It takes about a second."""
    chosen = json.loads((ROOT / "results" / "5_tfidf_val.json").read_text(encoding="utf-8"))["best"]
    config = TfidfConfig(**chosen | {"ngrams": tuple(chosen["ngrams"])})
    return build_classifier(config).fit(*load_split_texts()["train"])


def score_style(classifier, passages: list[str]) -> dict:
    """How many passages the classifier gives to each poet."""
    guesses = list(classifier.predict([even_out(p) for p in passages]))
    return {
        "passages": len(passages),
        "taken_for_target": round(guesses.count(TARGET_POET) / len(passages), 4),
        "guesses": {str(poet): guesses.count(poet) for poet in classifier.classes_},
    }


def main() -> None:
    classifier = train_classifier()
    cantos = load_cantos(only_known=False)
    everything = set().union(*(find_runs(text) for text in cantos.values()))
    without_test = set().union(*(find_runs(t) for n, t in cantos.items() if n not in TEST_CANTOS))

    # Real verses by Słowacki from Beniowski, which the classifier has never seen.
    versions = {"real": [p for n in TEST_CANTOS for p in cut_passages(cantos[n])]}
    for version in ("untuned", "examples", "lora", "gemini"):
        path = ROOT / "results" / f"6_samples_{version}.json"
        if path.exists():
            samples = json.loads(path.read_text(encoding="utf-8"))
            passages = [take_passage(sample["text"]) for sample in samples]
            versions[version] = [p for p in passages if p]  # Gemini sometimes returned nothing

    result = {}
    print(f"{'':10}{'passages':>9}{'Słowacki':>10}{'copied':>9}{'most copied':>13}")
    for version, passages in versions.items():
        # A real canto is always in the whole poem, so it is compared with the other cantos.
        source = without_test if version == "real" else everything
        copied = [copied_share(p, source) for p in passages]
        scores = score_style(classifier, passages)
        scores |= {
            "copied": round(sum(copied) / len(copied), 4),
            "most_copied": round(max(copied), 4),
        }
        result[version] = scores
        print(
            f"{version:10}{scores['passages']:>9}{scores['taken_for_target']:>10.0%}"
            f"{scores['copied']:>9.1%}{scores['most_copied']:>13.1%}"
        )
    path = ROOT / "results" / "6_style.json"
    path.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
