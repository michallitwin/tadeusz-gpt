import torch

from tadeusz.evaluate import whole_set_loss
from tadeusz.generate import generate
from tadeusz.model import BigramModel, GPTConfig, MiniGPT
from tadeusz.train import TrainConfig, learning_rate, train_model

TINY = GPTConfig(vocab_size=5, d=16, n_heads=2, n_blocks=1, block_size=8)


def test_training_learns_a_repeating_pattern():
    torch.manual_seed(0)
    data = torch.arange(5).repeat(100)
    model = MiniGPT(TINY)
    before = whole_set_loss(model, data, window=8)

    config = TrainConfig(model="minigpt", steps=100, lr=1e-2, block_size=8, eval_every=50)
    history = train_model(model, data[:400], data[400:], config)

    assert whole_set_loss(model, data, window=8) < before / 4
    assert [step for step, _ in history] == [0, 50]


def test_same_seed_generates_the_same_text():
    model = MiniGPT(TINY)

    def sample(seed: int) -> list[int]:
        torch.manual_seed(seed)
        return generate(model, [0, 1], max_new_tokens=40, top_k=None)

    assert sample(1) == sample(1)
    assert sample(1) != sample(2)


def test_generation_keeps_the_prompt_and_goes_past_the_context():
    ids = generate(MiniGPT(TINY), [0, 1, 2], max_new_tokens=20, top_k=3)
    assert ids[:3] == [0, 1, 2]
    assert len(ids) == 23


def test_the_bigram_can_generate_too():
    assert len(generate(BigramModel(5), [0, 1], max_new_tokens=20, top_k=3)) == 22


def test_top_k_of_one_always_takes_the_likeliest_character():
    model = MiniGPT(TINY).eval()
    likeliest = model(torch.tensor([[0, 1]]))[0, -1].argmax().item()
    assert generate(model, [0, 1], max_new_tokens=1, top_k=1)[-1] == likeliest


def test_cosine_rate_falls_to_a_tenth():
    config = TrainConfig(model="minigpt", steps=100, lr=1.0, block_size=8, cosine=True)
    rates = [learning_rate(step, config) for step in range(101)]
    assert rates[0] == 1.0
    assert abs(rates[100] - 0.1) < 1e-9
    assert rates == sorted(rates, reverse=True)
