# TadeuszGPT

A small character-level GPT, built from scratch in PyTorch and trained on Adam Mickiewicz's *Pan Tadeusz*. It reads up to 128 characters and predicts the next one.

**[Try the demo](https://tadeusz-gpt.streamlit.app)**: the small model writes live, next to larger models before and after LoRA.

I wrote it to understand what happens inside a transformer: the tokenizer, causal self-attention, multi-head attention, transformer blocks, training and sampling are all in one notebook, [`mini_gpt.ipynb`](mini_gpt.ipynb).

## In short

The question: can a language model learn a poet's style?

- **A small GPT from scratch** learned *Pan Tadeusz*, then a second poet, with LoRA and int8 quantization also written from scratch.
- **Three pretrained models** were tuned on Juliusz Słowacki's *Beniowski* with the same settings. The best, Bielik 4.5B, went from a test loss of 1.165 to 1.080 per character.
- **Knowing Polish mattered more than tuning:** Bielik 1.5B before tuning beat Qwen3 1.7B after it.
- **What did not work:** int8 made the small model smaller but slower, 4 bits cost Bielik 1.5B most of its gain, and even the best verses often lack sense.

## Results

| Model | Validation loss |
|---|---|
| Bigram baseline (sees one character) | 2.56 |
| First version (165k parameters, sees 64 characters) | 1.92 |
| **Version 2** (633k parameters, sees 128 characters) | **1.68** |

The last 10% of the poem is the validation set. All scores are for the whole validation set. The bigram and version 2 scores are the mean of three runs. Version 2 was chosen from nine sets of settings; [what helped and what didn't](docs/EVALUATION.md#phase-1b-what-lowered-the-loss) is in the docs.

| Version 2 | Value |
|---|---|
| Parameters | 632,663 |
| Blocks / heads / vector size | 3 / 4 / 128 |
| Context | 128 characters |
| Vocabulary | 87 characters |
| Training | 15,000 steps, AdamW, batch size 32, falling learning rate |

A sample for the prompt "Litwo! Ojczyzno" (temperature 0.8, top-k 10):

```
Bóg wrócili i dla ogromna z trzęsem pierścinnie,
Ale stojąc różnie wyszlify się z gościanku
```

It has learned the look of the verse, the punctuation and some real words and names, but not meaning. That is expected for a model and a dataset this small.

### A second poet with LoRA

Version 2 adapted to Juliusz Słowacki's *Beniowski*, with [LoRA written from scratch](tadeusz/lora.py). Lower loss is better.

| Version | Trained parameters | *Beniowski*, test loss | *Pan Tadeusz*, validation loss |
|---|---|---|---|
| No tuning | 0 | 2.22 | 1.68 |
| LoRA, r = 4 | 15,360 | 1.81 | 1.77 |
| Full fine-tuning | 632,663 | 1.70 | 1.79 |

LoRA gets 78% of the improvement with 2.4% of the parameters. On a model this small, full fine-tuning is still better, and LoRA forgets *Pan Tadeusz* only slightly less. [All the runs](docs/EVALUATION.md#phase-2-lora-against-full-fine-tuning) are in the docs.

### Smaller with int8

The weights of version 2 stored as int8, with [quantization written from scratch](tadeusz/quantize.py). Mean of three models.

| Weights | Size | Validation loss | Characters per second, on a laptop CPU |
|---|---|---|---|
| float32 | 2.53 MB | 1.6835 | 367 |
| int8, one scale per layer | 0.73 MB | 1.6839 | 295 |
| int8, one scale per row | 0.74 MB | 1.6838 | 294 |

int8 made the model 3.5 times smaller, but **not faster**: it is about 20% slower, because the weights are turned back into floats every time they are used. [The details](docs/EVALUATION.md#phase-3-int8-weights) are in the docs.

### A pretrained Polish model

[Bielik 1.5B](https://huggingface.co/speakleash/Bielik-1.5B-v3), adapted to *Beniowski* with the PEFT library on a free Colab GPU: [`bielik.ipynb`](bielik.ipynb).

| Version | Test loss per character |
|---|---|
| Untuned | 1.274 |
| Verses of *Beniowski* in the prompt | 1.224 |
| **LoRA**, 0.16% of the parameters trained | **1.190** |

![LoRA lowered the test loss by 0.084, verses in the prompt by 0.050](docs/charts/bielik_lora.svg)

The first of ten fixed prompts, "Nad stepem wschodził księżyc, a w starym dworze". Both texts are generated and cut to their first lines. The space missing after the prompt is a fixed bug in our code, not the model's mistake.

Before:

```
Nad stepem wschodził księżyc, a w starym dworzena łące, nad którą leżała wioska, leżała jakaś postać, podobna do dziewczyny. W blasku księżyca widać było, że jest to postać kobieca, ale nie podobna do żadnej z tych, które tu mieszkają.

- A cóż to za dziwo? - spytał głos.

- To jakaś zjawa, moja dobra przyjaciółko! - odparł drugi głos, a postać zbiegła z łąki i weszła do dworu.

```

After:

```
Nad stepem wschodził księżyc, a w starym dworze
  W oknie pochodnię trzymał i nasłuchiwał.
Wtem nagle się w oknie uchylił róg,
  A z okna wyszedł mu młody mężczyzna —
Zęby miał tak białe, że jak by były z lodu,
W oknie stał, jak ptak, co się wychylił,
```

It switched from prose to verse, but the sense is weak and it repeats itself.

![Memory, added loss and speed in 16, 8 and 4 bits](docs/charts/bielik_bits.svg)

In 8 bits the model takes half the memory with almost the same loss, but runs 3.5 times slower. In 4 bits it loses most of what LoRA gained. [The details](docs/EVALUATION.md#phase-4-bielik-15b) are in the docs.

### Which model learns the poet best?

Two more models with the same texts and LoRA settings: [`compare.ipynb`](compare.ipynb). Test loss per character, one run each:

| Model | Untuned | LoRA |
|---|---|---|
| Qwen3 1.7B | 1.511 | 1.381 |
| Bielik 1.5B | 1.274 | 1.190 |
| **Bielik 4.5B** | 1.165 | **1.080** |

The Polish model beat a general one of similar size: Bielik 1.5B was better before tuning than Qwen after it. The larger Bielik was the best, but needs three times the memory. Its adapter is on the [Hugging Face Hub](https://huggingface.co/majkelo33/bielik-4.5b-beniowski-lora). It continued the same prompt like this (generated, first lines):

```
Nad stepem wschodził księżyc, a w starym dworze
  W oknie stała panienka w czarnej sukni,
Oczy miała podkrążone, a usta
  Na wpół otwarte, i jak gdyby płakały.
Ona jedną z tych jest, co się nie śmieją,
  A za to płaczą z powodu rzeczy,
Które się nigdy nie spełnią, ani staną,
Lecz w niej, jak w kokoszy, są jaja czarne.
```

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python and the packages:

```bash
git clone https://github.com/michallitwin/tadeusz-gpt.git
cd tadeusz-gpt
uv sync
```

Write some verse, or measure the saved weights:

```bash
uv run python -m tadeusz.generate "Litwo! Ojczyzno"
uv run python -m tadeusz.evaluate
```

Open the demo in the browser. It shows the saved texts of the three pretrained models before and after LoRA, and the small model writes live:

```bash
uv run streamlit run app.py
```

To follow how the model is built, open `mini_gpt.ipynb`. It has two parts:

- **Part A:** attention by hand, then learned query, key and value on a small memory task
- **Part B:** the tokenizer, a bigram baseline, the causal mask, multi-head attention, transformer blocks, training and text generation

## Files

| File | What it is |
|---|---|
| `mini_gpt.ipynb` | How the model is built, step by step |
| `results.ipynb` | All the results with their outputs: scores, charts and sample texts |
| `bielik.ipynb` | The Colab notebook that tunes and measures Bielik |
| `compare.ipynb` | The same measurements for two more models |
| `app.py` | The demo |
| `tadeusz/` | The same model as Python modules, with training, evaluation and generation |
| `data/` | *Beniowski*, with its source and splits |
| `tests/` | The tests |
| `results/` | Settings and scores of the training runs |
| `tadeusz_gpt_v2.pt` | The weights of version 2 |
| `tadeusz_gpt_beniowski.pt` | Version 2 adapted to *Beniowski* with LoRA, r = 4 |
| `minigpt_pan_tadeusz.pt` | The weights of the first version, trained in the notebook |
| `pan_tadeusz.txt` | The poem, from [Wolne Lektury](https://wolnelektury.pl) |

## Next

Not built yet: a comparison with Gemini, and a classifier that guesses the poet. The phases are in [`docs/PLAN.md`](docs/PLAN.md) and the current state in [`docs/STATUS.md`](docs/STATUS.md).

## License

The code is under the [MIT license](LICENSE). It does not cover `pan_tadeusz.txt` or the texts in `data/`: the terms for those editions are at the end of each file.
