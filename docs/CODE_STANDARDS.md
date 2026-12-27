# Code standards

## General

1. Choose the simplest code that works. No abstraction until it is needed twice.
2. Write short functions with type hints and a one-line docstring.
3. Comment on why, not on what.
4. Handle an error only when there is something useful to do about it.
5. Run everything through `uv run`.
6. No emojis.

## Machine learning

1. Set the random seed in one place and record it with the result.
2. Write the tensor shape next to any line that changes it, such as `# (batch, time, d)`.
3. Keep the settings of a run in one dataclass. No numbers hidden in the code.
4. Choose the device once and pass it in. The code must also run on a CPU.
5. Use `model.eval()` and `torch.no_grad()` for every measurement.
6. Load weights with `weights_only=True`.
7. Notebooks show results and call functions. Reusable code lives in `tadeusz/`.
8. A training run saves its settings, seed and scores to `results/` as JSON.
