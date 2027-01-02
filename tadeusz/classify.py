"""Guess the poet of a passage with TF-IDF and logistic regression.

Tries a few settings and compares them on the validation set. With --test it measures only the chosen
one, on the test set. Run that once, after every setting is fixed.

uv run python -m tadeusz.classify
"""

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from tadeusz.data import ROOT
from tadeusz.poets import POETS, even_out, load_split_texts


@dataclass(frozen=True)
class TfidfConfig:
    """The settings of one classifier."""

    analyzer: str  # "word" counts words, "char_wb" counts pieces of words
    ngrams: tuple[int, int]  # the shortest and the longest sequence that is counted
    alpha: float  # lower means the model may trust single words more
    min_df: int = 2  # a word found in only one passage can't help with other passages


CONFIGS = [
    TfidfConfig(analyzer, ngrams, alpha)
    for analyzer, ngrams in (("word", (1, 1)), ("word", (1, 2)), ("char_wb", (2, 5)))
    for alpha in (1.0, 0.1, 0.01)
]


def build_classifier(config: TfidfConfig) -> Pipeline:
    """Text -> one weight per word -> one probability per poet."""
    tfidf = TfidfVectorizer(
        analyzer=config.analyzer,
        ngram_range=config.ngrams,
        min_df=config.min_df,
        sublinear_tf=True,  # a word used ten times is not ten times as important
    )
    if config.analyzer == "word":
        # The default drops one-letter words, and Polish has many: i, w, z, o.
        tfidf.set_params(token_pattern=r"\b\w+\b")
    # "balanced" makes a mistake on a poet with few passages cost more.
    regression = LogisticRegression(alpha=config.alpha, class_weight="balanced", max_iter=2000)
    return Pipeline([("tfidf", tfidf), ("regression", regression)])


def chosen_config() -> TfidfConfig:
    """The settings that were best on the validation set."""
    chosen = json.loads((ROOT / "results" / "5_tfidf_val.json").read_text(encoding="utf-8"))["best"]
    return TfidfConfig(**chosen | {"ngrams": tuple(chosen["ngrams"])})


def train_classifier() -> Pipeline:
    """Train the chosen classifier on the training passages. It takes a second or two."""
    return build_classifier(chosen_config()).fit(*load_split_texts()["train"])


def guess_poet(classifier: Pipeline, text: str) -> dict[str, float]:
    """The probability of each poet, the likeliest first."""
    chances = classifier.predict_proba([even_out(text)])[0]  # (poets,)
    pairs = zip(classifier.classes_, chances, strict=True)
    return {str(poet): float(chance) for poet, chance in sorted(pairs, key=lambda pair: -pair[1])}


def score(true: list[str], guessed: list[str]) -> dict:
    """Macro F1, accuracy, F1 of each poet, and the confusion matrix (rows: true, columns: guessed)."""
    names = list(POETS)
    table = confusion_matrix(true, guessed, labels=names)  # (true poet, guessed poet)
    # F1 = 2 * right guesses / (passages by the poet + passages given to the poet)
    per_poet = 2 * table.diagonal() / np.maximum(table.sum(axis=1) + table.sum(axis=0), 1)
    return {
        "macro_f1": round(float(per_poet.mean()), 4),
        "accuracy": round(float(table.trace() / table.sum()), 4),
        "f1": {name: round(float(f1), 4) for name, f1 in zip(names, per_poet, strict=True)},
        "confusion": table.tolist(),
    }


def strongest_words(classifier: Pipeline, count: int = 12) -> dict[str, list[str]]:
    """The words that speak most for each poet."""
    words = classifier.named_steps["tfidf"].get_feature_names_out()
    regression = classifier.named_steps["regression"]
    return {
        str(poet): [str(words[i]) for i in np.argsort(-weights)[:count]]
        for poet, weights in zip(regression.classes_, regression.coef_, strict=True)
    }


def measure_test() -> None:
    """Train the settings chosen on the validation set again, and save their scores and guesses."""
    config = chosen_config()
    result: dict = {"config": asdict(config)}
    for name, hidden_names in (("names_shown", False), ("names_hidden", True)):
        splits = load_split_texts(hidden_names)
        classifier = build_classifier(config).fit(*splits["train"])
        result[name] = {}
        for split in ("val", "test"):
            texts, poets = splits[split]
            guesses = [str(poet) for poet in classifier.predict(texts)]
            result[name][split] = score(poets, guesses) | {"guesses": guesses}
        print(f"{name}: test macro F1 {result[name]['test']['macro_f1']:.3f}")
    path = ROOT / "results" / "5_tfidf_test.json"
    path.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")


def compare_settings() -> None:
    """Measure every setting on the validation set, and the best one also with hidden names."""
    splits = load_split_texts()
    texts = {s: splits[s][0] for s in ("train", "val")}
    poets = {s: splits[s][1] for s in ("train", "val")}

    most_common = max(POETS, key=poets["train"].count)
    result = {"always_" + most_common: score(poets["val"], [most_common] * len(poets["val"])), "runs": []}
    print(f"always {most_common}: {result['always_' + most_common]['macro_f1']:.3f}")
    for config in CONFIGS:
        classifier = build_classifier(config).fit(texts["train"], poets["train"])
        scores = {s: score(poets[s], list(classifier.predict(texts[s]))) for s in ("train", "val")}
        run = {"config": asdict(config), "train_macro_f1": scores["train"]["macro_f1"], "val": scores["val"]}
        if config.analyzer == "word":
            run["strongest"] = strongest_words(classifier)
        result["runs"].append(run)
        print(f"{config}: train {run['train_macro_f1']:.3f}, validation {run['val']['macro_f1']:.3f}")

    # How much of the best score came from names of heroes and places?
    best = max(range(len(CONFIGS)), key=lambda i: result["runs"][i]["val"]["macro_f1"])
    hidden = load_split_texts(hidden_names=True)
    classifier = build_classifier(CONFIGS[best]).fit(*hidden["train"])
    result["best"] = asdict(CONFIGS[best])
    result["best_with_hidden_names"] = score(hidden["val"][1], list(classifier.predict(hidden["val"][0])))
    print(f"the best one with hidden names: {result['best_with_hidden_names']['macro_f1']:.3f}")

    path = ROOT / "results" / "5_tfidf_val.json"
    path.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the TF-IDF classifier.")
    parser.add_argument("--test", action="store_true", help="measure the chosen settings on the test set")
    if parser.parse_args().test:
        measure_test()
    else:
        compare_settings()


if __name__ == "__main__":
    main()
