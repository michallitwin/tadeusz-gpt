# Status

Last updated: 2026-12-27. No phase of `docs/PLAN.md` has started.

## What exists

- `mini_gpt.ipynb`: attention by hand, a tokenizer, a bigram baseline, MiniGPT, training and text generation
- `minigpt_pan_tadeusz.pt`: the trained weights, 164,823 parameters
- `pan_tadeusz.txt`: the poem, from Wolne Lektury

TadeuszGPT has a validation loss of 1.92 on the whole validation set. The bigram baseline has 2.56, the same in three runs. The 2.59 printed in the notebook is the loss of one training batch, not a validation loss.

## What does not exist yet

Python modules, tests, CI, LoRA, quantization, a pretrained model, a classifier, a demo and anything with scans.

## Commands

- `uv sync`: installs the dependencies
- Open `mini_gpt.ipynb` and run all cells to train the model again. This overwrites `minigpt_pan_tadeusz.pt`, so restore it with `git restore minigpt_pan_tadeusz.pt`

The commands in `docs/PROCESS.md` under "Checks" work from Phase 1.

## Known limits

- The model sees only 64 characters and has learned the look of the verse, not its meaning.
- There is one training run and no test set for *Pan Tadeusz*.
- The model knows only the 87 characters found in *Pan Tadeusz*.
