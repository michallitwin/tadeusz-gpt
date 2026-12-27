# TadeuszGPT

A small character-level GPT, built from scratch in PyTorch and trained on Adam Mickiewicz's *Pan Tadeusz*. It reads up to 64 characters and predicts the next one.

I wrote it to understand what happens inside a transformer: the tokenizer, causal self-attention, multi-head attention, transformer blocks, training and sampling are all in one notebook, [`mini_gpt.ipynb`](mini_gpt.ipynb).

## Results

| Model | Validation loss |
|---|---|
| Bigram baseline (sees one character) | 2.59 |
| **MiniGPT** (sees up to 64 characters) | **1.92** |

The last 10% of the poem is the validation set. The MiniGPT score was checked on the whole validation set with the saved weights.

| Setting | Value |
|---|---|
| Parameters | 164,823 |
| Blocks / heads / vector size | 3 / 4 / 64 |
| Context | 64 characters |
| Vocabulary | 87 characters |
| Training | 5,000 steps, AdamW, batch size 32 |

A sample for the prompt "Litwo! Ojczyzno" (temperature 0.8, top-k 10):

```
Stalni ochadując nogi. Telimena z słowiem siekieniu,
I na za szlachtu z pod pod na samie sławo siegł,
```

It has learned the look of the verse, the punctuation and some real words and names, but not meaning. That is expected for a model and a dataset this small.

## Run it

```bash
uv sync
```

Then open `mini_gpt.ipynb` and run all cells. The notebook has two parts:

- **Part A:** attention by hand, then learned query, key and value on a small memory task
- **Part B:** the tokenizer, a bigram baseline, the causal mask, multi-head attention, transformer blocks, training and text generation

## Files

| File | What it is |
|---|---|
| `mini_gpt.ipynb` | The whole project, step by step |
| `minigpt_pan_tadeusz.pt` | The trained weights |
| `pan_tadeusz.txt` | The poem, from [Wolne Lektury](https://wolnelektury.pl) |

## Planned

Not built yet:

- [ ] Move the model, training and sampling from the notebook into Python modules with tests
- [ ] LoRA written from scratch: adapt the model to another Polish poet and compare it with full fine-tuning
- [ ] int8 quantization: compare size, speed and validation loss
- [ ] LoRA on a small pretrained open model, compared with the same model without fine-tuning
