import pytest
import torch

from tadeusz.data import build_vocab, clean_text, decode, encode, get_batch, load_text, make_splits


def test_clean_text_removes_header_and_footer():
    raw = "Title\nISBN\n\nLitwo! Ojczyzno moja! ty\n-----\njesteś\n-----\nLicense"
    assert clean_text(raw) == "Litwo! Ojczyzno moja! ty\n-----\njesteś"


def test_clean_text_fails_on_a_different_text():
    with pytest.raises(ValueError):
        clean_text("Not the poem\n-----")


def test_poem_has_the_vocabulary_of_the_saved_weights():
    text = load_text()
    assert text.startswith("Litwo! Ojczyzno moja!")
    assert "ISBN" not in text
    assert len(build_vocab(text)[0]) == 87


def test_encode_and_decode_are_inverse():
    text = "Zażółć gęślą jaźń"
    stoi, itos = build_vocab(text)
    assert decode(encode(text, stoi), itos) == text


def test_splits_keep_the_order_and_every_character():
    text = "abcdefghij"
    train, val = make_splits(text, build_vocab(text)[0])
    assert torch.cat([train, val]).tolist() == list(range(10))
    assert len(val) == 1


def test_targets_are_the_inputs_one_character_later():
    x, y = get_batch(torch.arange(100), block_size=8, batch_size=4)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)
