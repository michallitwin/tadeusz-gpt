import torch
import torch.nn.functional as F

from tadeusz.lora import add_lora, count_trainable, merge_lora
from tadeusz.model import GPTConfig, MiniGPT, load_model


def tiny_model() -> MiniGPT:
    torch.manual_seed(0)
    return MiniGPT(GPTConfig(vocab_size=10, d=16, n_heads=2, n_blocks=2, block_size=8, dropout=0.0))


def train_a_little(model: MiniGPT) -> None:
    x, y = torch.randint(10, (4, 8)), torch.randint(10, (4, 8))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    for _ in range(5):
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def test_adding_lora_does_not_change_the_output():
    model = load_model()
    x = torch.randint(87, (2, 32))
    before = model(x)
    add_lora(model)
    assert torch.equal(model(x), before)


def test_number_of_trainable_parameters():
    model = load_model()
    add_lora(model, r=4)
    assert count_trainable(model) == 15_360


def test_training_changes_only_a_and_b():
    model = tiny_model()
    add_lora(model)
    before = {name: p.clone() for name, p in model.named_parameters()}
    train_a_little(model)
    for name, p in model.named_parameters():
        is_lora = ".A." in name or ".B." in name
        assert torch.equal(p, before[name]) != is_lora, name


def test_merging_gives_the_same_output_and_the_old_layer_names():
    model = tiny_model()
    names = set(model.state_dict())
    x = torch.randint(10, (2, 8))
    original = model(x)
    add_lora(model)
    train_a_little(model)
    tuned = model(x)
    assert not torch.allclose(tuned, original, atol=1e-3)  # otherwise the next check proves nothing
    merge_lora(model)
    assert torch.allclose(model(x), tuned, atol=1e-5)
    assert set(model.state_dict()) == names
