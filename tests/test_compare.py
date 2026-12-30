import json

from tadeusz import compare
from tests.conftest import TEXT


def test_a_run_saves_the_scores_the_texts_and_the_adapter(model, tokenizer, tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(compare, "ROOT", tmp_path)
    monkeypatch.setattr(compare, "load_pretrained", lambda name, revision: (model, tokenizer))
    monkeypatch.setattr(compare, "PROMPTS", ["Szumiał", "A nad"])

    losses = compare.run("bielik_4.5b", {"train": TEXT * 10, "val": TEXT[:300], "test": TEXT[300:600]})

    saved = json.loads((tmp_path / "results" / "4_bielik_4.5b.json").read_text(encoding="utf-8"))
    samples = json.loads((tmp_path / "results" / "4_bielik_4.5b_samples.json").read_text(encoding="utf-8"))
    assert saved["test_loss"] == losses["test"]
    assert losses["test"]["lora"] < losses["test"]["untuned"]
    assert len(samples["untuned"]) == len(samples["lora"]) == 2
    assert (tmp_path / "checkpoints" / "bielik_4.5b_beniowski" / "adapter_model.safetensors").exists()
