# Status

Last updated: 2026-12-27. Phase 1 of `docs/PLAN.md` is built. CI has not run yet. Next: Phase 2, LoRA from scratch.

## What exists

- `tadeusz/`: `data.py`, `model.py`, `train.py`, `evaluate.py` and `generate.py`
- `tests/` and a GitHub Actions workflow with the same checks
- `mini_gpt.ipynb`: the original notebook, kept as the learning record
- `minigpt_pan_tadeusz.pt`: the original weights, 164,823 parameters
- `pan_tadeusz.txt`: the poem, from Wolne Lektury
- `results/`: the settings and scores of each training run

TadeuszGPT has a validation loss of 1.92 on the whole validation set. A new run of the same training with the modules gives 1.93. The bigram baseline has 2.56 with three seeds. The 2.59 printed in the notebook is the loss of one training batch, not a validation loss.

## What does not exist yet

LoRA, quantization, a pretrained model, a classifier, a demo and anything with scans.

## Commands

- `uv sync`: installs the dependencies
- `uv run python -m tadeusz.generate "Litwo! Ojczyzno"`: writes text
- `uv run python -m tadeusz.evaluate`: measures the original weights, or others with `--checkpoint`
- `uv run python -m tadeusz.train --model minigpt --seed 0`: trains the model, about two to three minutes on the MacBook
- `uv run python -m tadeusz.train --model bigram --seed 0`: trains the baseline, a few seconds

Training saves scores to `results/` and weights to `checkpoints/`, which git ignores. The original weights are never overwritten by these commands. Running the whole notebook does overwrite them; restore them with `git restore minigpt_pan_tadeusz.pt`.

The checks are in `docs/PROCESS.md`.

## Known limits

- The model sees only 64 characters and has learned the look of the verse, not its meaning.
- There is no test set for *Pan Tadeusz*.
- The model knows only the 87 characters found in *Pan Tadeusz*.
- The notebook is not linted or tested.
