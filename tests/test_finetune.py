import pytest
import torch

from tadeusz.finetune import FinetuneConfig, finetune
from tadeusz.model import GPTConfig, MiniGPT


@pytest.mark.parametrize("method", ["none", "lora", "full"])
def test_finetune_changes_the_model_only_when_it_trains(method):
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig(vocab_size=10, d=16, n_heads=2, n_blocks=1, block_size=8))
    before = {name: p.clone() for name, p in model.state_dict().items()}
    text = torch.randint(10, (200,))
    config = FinetuneConfig(method, steps=5, lr=0.01, seed=0, r=2, alpha=4)
    finetune(model, {"beniowski_train": text, "beniowski_val": text}, config)

    changed = {name for name, p in model.state_dict().items() if not torch.equal(p, before[name])}
    if method == "none":
        assert not changed
    elif method == "lora":
        assert changed == {f"blocks.0.sa.heads.{h}.{layer}.weight" for h in (0, 1) for layer in ("q", "v")}
    else:
        assert "tok_emb.weight" in changed
