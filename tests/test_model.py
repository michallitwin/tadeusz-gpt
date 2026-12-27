import pytest
import torch

from tadeusz.data import build_vocab, load_text, make_splits
from tadeusz.evaluate import whole_set_loss, whole_set_scores
from tadeusz.model import BigramModel, GPTConfig, MiniGPT, load_model

TINY = GPTConfig(vocab_size=11, d=8, n_heads=2, n_blocks=2, block_size=16)


def test_a_later_character_does_not_change_earlier_predictions():
    torch.manual_seed(0)
    model = MiniGPT(TINY).eval()
    x = torch.randint(0, TINY.vocab_size, (1, 16))
    changed = x.clone()
    changed[0, 10] = (changed[0, 10] + 1) % TINY.vocab_size

    before, after = model(x), model(changed)

    assert torch.equal(before[:, :10], after[:, :10])
    assert not torch.allclose(before[:, 10:], after[:, 10:])


def test_saved_weights_load():
    assert sum(p.numel() for p in load_model().parameters()) == 164_823


def test_saved_weights_reach_the_reported_loss():
    text = load_text()
    _, val_data = make_splits(text, build_vocab(text)[0])
    assert whole_set_loss(load_model(), val_data) == pytest.approx(1.9215, abs=0.001)


def test_whole_set_loss_of_equal_scores_is_the_log_of_the_vocabulary():
    model = BigramModel(11)
    torch.nn.init.zeros_(model.table.weight)
    data = torch.randint(0, 11, (1000,))
    assert whole_set_loss(model, data, window=16) == pytest.approx(torch.tensor(11.0).log().item(), abs=1e-5)


def test_whole_set_loss_restores_training_mode():
    model = MiniGPT(TINY).train()
    whole_set_loss(model, torch.randint(0, 11, (100,)), window=16)
    assert model.training


def test_accuracy_counts_the_right_guesses():
    model = BigramModel(2)
    model.table.weight.data = torch.tensor([[0.0, 1.0], [0.0, 1.0]])  # always guesses 1
    data = torch.tensor([0, 1, 0, 1, 0])
    assert whole_set_scores(model, data, window=4)[1] == 0.5
