"""Ask Gemini for the same passages as Bielik, as an upper reference. It costs API credits.

The key is read from GEMINI_API_KEY in .env, which git ignores. Start with one request to see the cost:

uv run python -m tadeusz.gemini --model MODEL --count 1
"""

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from tadeusz.data import ROOT
from tadeusz.pretrained import PROMPTS
from tadeusz.style import PER_PROMPT, load_examples, save_samples

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Bielik only continues a text. Gemini is a chat model, so it has to be told what to do.
TASK = """Oto fragment „Beniowskiego” Juliusza Słowackiego:

{examples}

Napisz własny, nowy fragment w tym samym stylu, około 16 wersów. Nie przepisuj wersów Słowackiego.
Zacznij dokładnie od słów: „{prompt}”. Odpowiedz samym wierszem, bez tytułu i komentarza."""


def read_key() -> str:
    """Find the key in .env."""
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "GEMINI_API_KEY":
            return value.strip().strip("\"'")
    raise SystemExit("There is no GEMINI_API_KEY in .env")


def read_answer(answer: dict, prompt: str) -> dict:
    """Take the text without the prompt, and the number of tokens that are paid for."""
    parts = answer["candidates"][0]["content"]["parts"]
    text = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
    usage = answer["usageMetadata"]
    return {
        "prompt": prompt,
        "text": text.removeprefix(prompt),
        "input_tokens": usage["promptTokenCount"],
        "output_tokens": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
    }


def ask(model: str, key: str, prompt: str, examples: str) -> dict:
    """Send one request. Newer Gemini models ignore the temperature, so none is set."""
    task = TASK.format(examples=examples, prompt=prompt)
    body = {
        "contents": [{"role": "user", "parts": [{"text": task}]}],
        "generationConfig": {"maxOutputTokens": 4000, "thinkingConfig": {"thinkingLevel": "LOW"}},
    }
    request = urllib.request.Request(
        URL.format(model=model),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return read_answer(json.load(response), prompt) | {"model": model}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write passages with Gemini.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--count", type=int, default=len(PROMPTS) * PER_PROMPT)
    args = parser.parse_args()

    key, examples = read_key(), load_examples()
    version = "gemini" if args.count > 1 else "gemini_trial"
    path = ROOT / "results" / f"6_samples_{version}.json"
    # Saved after every ten requests, so a run that stops can go on without paying twice.
    samples = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    with ThreadPoolExecutor(len(PROMPTS)) as pool:
        while len(samples) < args.count:
            prompts = PROMPTS[: args.count - len(samples)]
            samples += pool.map(lambda prompt: ask(args.model, key, prompt, examples), prompts)
            save_samples(version, samples)
            print(f"{len(samples)} texts", flush=True)
    tokens = {side: sum(s[f"{side}_tokens"] for s in samples) for side in ("input", "output")}
    print(samples[-1]["text"], "\n", tokens)


if __name__ == "__main__":
    main()
