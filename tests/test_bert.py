import pytest
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import BertConfig as Shape
from transformers import BertForSequenceClassification, PreTrainedTokenizerFast

from tadeusz.bert import NAMES, BertConfig, class_weights, fine_tune, guess

TEXTS = ["Szumiał gaj zielony", "Kot wlazł na płotek"] * 8
TRUE = ["Mickiewicz", "Konopnicka"] * 8
OTHERS = (["Bór", "Duch", "Tatry"], ["Syrokomla", "Słowacki", "Tetmajer"])
TRAIN = (TEXTS + OTHERS[0], TRUE + OTHERS[1])


@pytest.fixture
def small_bert():
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(TRAIN[0], vocab_size=300, special_tokens=["<pad>"], show_progress=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, pad_token="<pad>")
    torch.manual_seed(0)
    shape = Shape(
        vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
        pad_token_id=0,
    )  # fmt: skip
    shape.num_labels = len(NAMES)
    return BertForSequenceClassification(shape), tokenizer


def test_a_rare_poet_gets_a_larger_weight():
    weights = class_weights(["Mickiewicz"] * 6 + ["Słowacki", "Syrokomla", "Konopnicka", "Tetmajer"])
    assert weights[NAMES.index("Słowacki")] == 6 * weights[NAMES.index("Mickiewicz")]


def test_padding_does_not_change_the_guess(small_bert):
    model, tokenizer = small_bert
    texts = [*TRAIN[0], "Kot " * 40]
    together = guess(model, tokenizer, texts, BertConfig(batch_size=len(texts)))
    assert together == guess(model, tokenizer, texts, BertConfig(batch_size=1))


def test_fine_tuning_learns_and_keeps_the_best_epoch(small_bert):
    model, tokenizer = small_bert
    config = BertConfig(lr=0.005, epochs=8, batch_size=8)
    result = fine_tune(model, tokenizer, TRAIN, (TEXTS, TRUE), config)
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    assert guess(model, tokenizer, TEXTS[:2], config) == TRUE[:2]
