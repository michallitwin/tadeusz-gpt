# Status

Last updated: 2026-12-31. Phases 1 to 4 of `docs/PLAN.md` are done; Phase 4 was closed without the Gemini reference and a full rerun of `bielik.ipynb`. The demo of Phase 7 is at https://tadeusz-gpt.streamlit.app and follows `main`. Next: Phase 5, the classifier.

## What exists

- `tadeusz/`: `data.py`, `model.py`, `train.py`, `evaluate.py` and `generate.py`
- `tadeusz/lora.py`, `finetune.py` and `final_test.py`: LoRA from scratch, the fine-tuning runs and their test
- `tadeusz/quantize.py`: int8 weights from scratch, and their size, loss and speed
- `tadeusz/pretrained.py` and `bielik.ipynb`: LoRA on Bielik 1.5B with PEFT, for a Colab GPU
- `tadeusz/compare.py` and `compare.ipynb`: the same measurements for Qwen3 1.7B and Bielik 4.5B
- `app.py` and `.streamlit/config.toml`: the demo. The texts of the pretrained models are saved ones; only the small model writes live
- `tests/` and a GitHub Actions workflow with the same checks
- `mini_gpt.ipynb`: the original notebook, kept as the learning record
- `results.ipynb`: the results of all phases with their outputs, and sample texts
- `tadeusz/charts.py`: draws the charts of the README into `docs/charts/`
- `tadeusz_gpt_v2.pt`: the best weights so far, 632,663 parameters, and the base for Phase 2
- `tadeusz_gpt_beniowski.pt`: v2 with LoRA on *Beniowski* (r = 4, seed 0), used by the demo
- `minigpt_pan_tadeusz.pt`: the original weights, 164,823 parameters
- `pan_tadeusz.txt`: the poem, from Wolne Lektury
- `docs/MODEL_CARD.md`: the description of the Bielik 4.5B adapter on the [Hugging Face Hub](https://huggingface.co/majkelo33/bielik-4.5b-beniowski-lora), published on 2026-12-30
- `data/`: Słowacki's *Beniowski*, its source and its splits, loaded by `tadeusz/beniowski.py`
- `results/`: the settings and scores of each training run

TadeuszGPT v2 has a validation loss of 1.68, the mean of three seeds. The original has 1.92 on the whole validation set. A new run of the same training with the modules gives 1.93. The bigram baseline has 2.56 with three seeds. The 2.59 printed in the notebook is the loss of one training batch, not a validation loss.

Adapted to *Beniowski*, v2 goes from a test loss of 2.22 to 1.81 with LoRA (r = 4) and 1.70 with full fine-tuning.

With int8 weights, v2 takes 0.73 MB instead of 2.53 MB with almost the same loss, but writes about 20% slower.

Bielik 1.5B goes from a test loss of 1.274 per character on *Beniowski* to 1.190 with LoRA. The adapter is 10 MB. It is in `checkpoints/`, which git ignores.

Bielik 4.5B is the best model so far: 1.165 before LoRA and 1.080 after it. Qwen3 1.7B goes from 1.511 to 1.381. Their adapters are 25 MB and 13 MB, also in `checkpoints/`.

## What does not exist yet

A classifier, its guess in the demo, and anything with scans.

## Commands

- `uv sync`: installs the dependencies
- `uv run lefthook install`: turns on the checks before each commit, once per clone
- `uv run python -m tadeusz.generate "Litwo! Ojczyzno"`: writes text
- `uv run python -m tadeusz.evaluate`: measures the v2 weights, or others with `--checkpoint`
- `uv run python -m tadeusz.train --model minigpt --seed 0`: trains the model, one to three minutes on the MacBook. Add `--device mps` to use its GPU
- `uv run python -m tadeusz.train --model bigram --seed 0`: trains the baseline, a few seconds
- `uv run python -m tadeusz.train --name v2 --d 128 --block-size 128 --steps 15000 --cosine --device mps`: trains v2 again, about four minutes
- `uv run python -m tadeusz.finetune --method lora --r 4 --seed 0 --device mps`: adapts v2 to *Beniowski*, about a minute. For full fine-tuning use `--method full --lr 0.0001`
- `uv run python -m tadeusz.final_test --device mps`: measures the tuned models on the test cantos. It needs their weights in `checkpoints/`
- `uv run streamlit run app.py`: opens the demo
- `uv run python -m tadeusz.quantize`: compares float32 with int8, a few seconds

Training saves scores to `results/` and weights to `checkpoints/`, which git ignores. The original weights are never overwritten by these commands. Running the whole notebook does overwrite them; restore them with `git restore minigpt_pan_tadeusz.pt`.

The checks are in `docs/PROCESS.md`.

## Known limits

- The model sees only 128 characters and has learned the look of the verse, not its meaning.
- There is no test set for *Pan Tadeusz*.
- The model knows only the 87 characters found in *Pan Tadeusz*.
- The notebook is not linted or tested.
