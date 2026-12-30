import copy
from dataclasses import replace

import pytest
import torch

from tadeusz.pretrained import (
    TuneConfig,
    add_lora,
    cut_blocks,
    cut_passages,
    loss_per_character,
    tokens_per_second,
    tune,
    write,
)
from tests.conftest import TEXT

CONFIG = TuneConfig(r=2, alpha=4, lr=0.01, epochs=2, batch_size=4, block_size=16)


def test_passages_keep_every_character_and_whole_lines():
    passages = cut_passages(TEXT, 100)
    assert "".join(passages) == TEXT
    assert all(p.endswith("\n") for p in passages)


def test_blocks_start_with_the_start_token(tokenizer):
    blocks = cut_blocks(tokenizer, TEXT, 16)
    assert blocks.shape[1] == 17
    assert (blocks[:, 0] == tokenizer.bos_token_id).all()


def test_loss_does_not_depend_on_the_batch_size(model, tokenizer):
    passages = ["Szumiał gaj", "A nad gajem wrony.\nSzumiał gaj zielony,\n", "wrony"]
    one_by_one = loss_per_character(model, tokenizer, passages, batch_size=1)
    assert loss_per_character(model, tokenizer, passages, batch_size=3) == pytest.approx(one_by_one, rel=1e-4)


def test_examples_are_read_but_not_counted(model, tokenizer):
    with_examples = loss_per_character(model, tokenizer, ["A nad gajem"], examples=TEXT[:200])
    without = loss_per_character(model, tokenizer, ["A nad gajem"])
    assert with_examples != without
    assert with_examples == pytest.approx(
        without, rel=0.5
    )  # counting the examples would make it many times larger


def test_tuning_lowers_the_loss_and_leaves_the_old_weights_alone(model, tokenizer):
    passages = cut_passages(TEXT, 100)[:4]
    before = loss_per_character(model, tokenizer, passages)
    tuned = add_lora(model, CONFIG)
    assert loss_per_character(tuned, tokenizer, passages) == pytest.approx(before)

    frozen = {name: p.clone() for name, p in tuned.named_parameters() if not p.requires_grad}
    result = tune(tuned, tokenizer, TEXT, passages, CONFIG)

    after = loss_per_character(tuned, tokenizer, passages)
    assert after < before
    assert after == pytest.approx(min(epoch["val_loss"] for epoch in result["history"]))
    assert all(torch.equal(p, frozen[name]) for name, p in tuned.named_parameters() if name in frozen)
    with tuned.disable_adapter():
        assert loss_per_character(tuned, tokenizer, passages) == pytest.approx(before)


def test_a_trial_run_stops_early(model, tokenizer):
    result = tune(add_lora(model, CONFIG), tokenizer, TEXT, [TEXT[:100]], CONFIG, max_steps=3)
    assert result["steps"] == 3


def test_writing_keeps_the_prompt_and_repeats_with_the_same_seed(model, tokenizer):
    first = write(model, tokenizer, "Szumiał", new_tokens=5)
    assert first.startswith("Szumiał")
    assert first == write(model, tokenizer, "Szumiał", new_tokens=5)
    assert len(tokens_per_second(model, tokenizer, new_tokens=5, rounds=2)) == 2


def test_smaller_parts_of_a_batch_give_the_same_training(model, tokenizer):
    losses = []
    for micro_batch in (4, 1):
        config = replace(CONFIG, micro_batch=micro_batch)
        tuned = add_lora(copy.deepcopy(model), config)
        losses.append(tune(tuned, tokenizer, TEXT, [TEXT[:100]], config)["history"][-1]["val_loss"])
    assert losses[0] == pytest.approx(losses[1], rel=1e-3)
