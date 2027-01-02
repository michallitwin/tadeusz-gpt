from tadeusz.gemini import read_answer
from tadeusz.pretrained import PROMPTS
from tadeusz.style import (
    MAX_CHARS,
    MIN_CHARS,
    copied_share,
    find_runs,
    load_examples,
    take_passage,
    write_many,
)

VERSE = "Za panowania króla Stanisława\n"  # 30 characters


def test_a_passage_ends_with_a_whole_verse():
    passage = take_passage(VERSE * 30)
    assert MIN_CHARS <= len(passage) <= MAX_CHARS
    assert passage.endswith("Stanisława")


def test_prose_is_cut_after_a_whole_word():
    passage = take_passage("słowo " * 200)
    assert len(passage) <= MAX_CHARS
    assert set(passage.split()) == {"słowo"}


def test_copied_share_finds_a_copy_despite_punctuation():
    source = find_runs("Mieszkał ubogi szlachcic na Podolu, wysoko potem")
    assert copied_share("mieszkał ubogi, szlachcic na podolu", source) == 1
    assert copied_share("raz dwa trzy cztery pięć mieszkał ubogi szlachcic na Podolu", source) == 0.5
    assert copied_share("ubogi szlachcic mieszkał na Podolu", source) == 0
    assert copied_share("", source) == 0


def test_write_many_returns_only_new_text(model, tokenizer):
    texts = write_many(model, tokenizer, "Szumiał gaj", examples="A nad gajem wrony.\n", count=7)
    assert len(texts) == 7
    assert len(set(texts)) > 1
    assert not any(text.startswith("A nad gajem wrony.\nSzumiał gaj") for text in texts)


def test_examples_are_the_ones_of_phase_4():
    assert 2000 <= len(load_examples()) < 2200
    assert not any(prompt in load_examples() for prompt in PROMPTS)


def test_read_answer_skips_thoughts_but_counts_their_tokens():
    answer = {
        "candidates": [
            {"content": {"parts": [{"text": "hm", "thought": True}, {"text": "Morze było\nciche"}]}}
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 20},
    }
    sample = read_answer(answer, "Morze było")
    assert sample["text"] == "\nciche"
    assert (sample["input_tokens"], sample["output_tokens"]) == (10, 25)
