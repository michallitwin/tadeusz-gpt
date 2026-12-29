import pytest
import torch
import torch.nn as nn

from tadeusz.model import GPTConfig, MiniGPT
from tadeusz.quantize import QuantLinear, quantize, quantize_model, weight_bytes


@pytest.mark.parametrize("per_row", [False, True])
def test_rounding_error_is_at_most_half_a_step(per_row):
    torch.manual_seed(0)
    weight = torch.randn(32, 128) * torch.logspace(-3, 1, 32).unsqueeze(1)  # rows of very different size
    stored, scale = quantize(weight, per_row)
    assert stored.dtype == torch.int8
    error = (stored * scale - weight).abs()
    assert (error <= scale / 2 * 1.001).all()  # the last bit of a float32 needs a little room


def test_quantize_by_hand():
    stored, scale = quantize(torch.tensor([[1.27, 0.034], [-0.5, 0.0]]), per_row=False)
    assert scale.item() == pytest.approx(0.01)
    assert stored.tolist() == [[127, 3], [-50, 0]]


def test_a_row_of_zeros_stays_zero():
    stored, scale = quantize(torch.zeros(2, 3), per_row=True)
    assert torch.equal(stored * scale, torch.zeros(2, 3))


@pytest.mark.parametrize("per_row", [False, True])
def test_quantized_model_is_smaller_and_close_to_the_original(per_row):
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig(vocab_size=11, d=16, n_heads=2, n_blocks=2, block_size=8)).eval()
    x = torch.randint(11, (2, 8))
    before, size = model(x), weight_bytes(model)
    quantize_model(model, per_row)
    assert not any(isinstance(m, nn.Linear) for m in model.modules())
    assert sum(isinstance(m, QuantLinear) for m in model.modules()) == 2 * (2 * 3 + 1 + 2) + 1
    assert weight_bytes(model) < size / 2
    assert torch.allclose(model(x), before, atol=0.1)
