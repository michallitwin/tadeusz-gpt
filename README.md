# TadeuszGPT

Can a language model learn a poet's style? This project starts with a small GPT built from scratch in PyTorch and trained on *Pan Tadeusz*, and ends with a 4.5B Polish model tuned to write like Juliusz Słowacki.

**[Demo](https://tadeusz-gpt.streamlit.app)** · **[Tuned model](https://huggingface.co/majkelo33/bielik-4.5b-beniowski-lora)** · **[All results](results.ipynb)**

## Large models

Three models, tuned with LoRA on Słowacki's *Beniowski* on a free Colab GPU. The score is the loss per character on cantos they were not trained on. Lower is better.

| Model | Before | Verses in the prompt | LoRA |
|---|---|---|---|
| Qwen3 1.7B | 1.511 | 1.453 | 1.381 |
| Bielik 1.5B | 1.274 | 1.224 | 1.190 |
| **Bielik 4.5B** | 1.165 | 1.114 | **1.080** |

Bielik 1.5B, a Polish model, was better before tuning than Qwen after it.

Bielik 4.5B continuing "Nad stepem wschodził księżyc, a w starym dworze":

```
  W oknie stała panienka w czarnej sukni,
Oczy miała podkrążone, a usta
  Na wpół otwarte, i jak gdyby płakały.
```

A few lines later it compares her to a hen with black eggs, so the sense is still weak.

![Memory, added loss and speed in 16, 8 and 4 bits](docs/charts/bielik_bits.svg)

## The small GPT

633 thousand parameters, one character at a time. LoRA and int8 quantization are written from scratch too, in [`lora.py`](tadeusz/lora.py) and [`quantize.py`](tadeusz/quantize.py).

| Version | *Pan Tadeusz*, validation | *Beniowski*, test |
|---|---|---|
| Trained on *Pan Tadeusz* | 1.68 | 2.22 |
| + LoRA on *Beniowski*, 2.4% of the parameters | 1.77 | 1.81 |
| + full fine-tuning on *Beniowski* | 1.79 | 1.70 |

int8 makes the model 3.5 times smaller with almost the same loss.

These losses can't be compared with the table above: the small model reads shorter pieces of a slightly changed text. How everything was measured is in [`docs/EVALUATION.md`](docs/EVALUATION.md).

## Who wrote it?

A classifier reads about a dozen verses and guesses which of five poets wrote them: Mickiewicz, Słowacki, Syrokomla, Konopnicka or Tetmajer. It is tested on works it has never seen.

| Model | Macro F1, test |
|---|---|
| **TF-IDF with logistic regression** | **0.77** |
| HerBERT, a Polish BERT, fine-tuned | 0.66 |

With the names of heroes and places hidden, the simple model still gets 0.74, so it does not just recognize the characters.

## Does it sound like Słowacki?

The same classifier read about 100 new passages from each model and guessed the author.

| Who wrote it | Taken for Słowacki |
|---|---|
| Bielik 4.5B, untuned | 15% |
| Bielik 4.5B, verses in the prompt | 21% |
| **Bielik 4.5B with LoRA** | **39%** |
| Gemini, verses in the prompt | 47% |
| Real *Beniowski* | 63% |

LoRA more than doubled the score without copying the poem: no run of five words in its passages comes from *Beniowski*. The gap to Gemini is too small to call with this many texts. No person rated the passages, so this measures what the classifier sees, not how good the poems are.

## What did not work

- **LoRA did not protect the old style.** I expected it to forget much less of *Pan Tadeusz* than full fine-tuning. It forgot only slightly less, and on the small model full fine-tuning also learned *Beniowski* better.
- **int8 did not make the small model faster.** It writes about 20% slower, because the weights are turned back into floats every time a layer runs.
- **4 bits cost too much quality.** Bielik 1.5B went from a validation loss of 1.152 to 1.224 and lost most of what LoRA had gained.
- **BERT lost to a much simpler model.** 1,367 training passages were probably too few for it, and its settings were not tuned.
- **The classifier partly learns subjects, not style.** It takes Słowacki's poem about Teutonic Knights for Mickiewicz.
- **More threads made the service slower.** With eight requests at once each text took 14 seconds. Now three are written at a time, the others wait, and it takes 4.
- **The sense is still weak.** The small model learned what verse looks like, not what it means, and the tuned Bielik models lose the thread after a few lines.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/michallitwin/tadeusz-gpt.git
cd tadeusz-gpt
uv sync
uv run streamlit run app.py
```

Without the browser: `uv run python -m tadeusz.generate "Litwo! Ojczyzno"`. The other commands are in [`docs/STATUS.md`](docs/STATUS.md).

### Run the service

The small model and the classifier are also an API. With [Docker](https://docs.docker.com/get-started/get-docker/), from the same folder:

```bash
docker build -t tadeusz-gpt .
docker run --rm -p 8000:8000 tadeusz-gpt
```

Then, in another terminal:

```bash
curl localhost:8000/health
curl localhost:8000/write -H "Content-Type: application/json" -d '{"prompt": "Litwo! Ojczyzno", "length": 200}'
```

`/classify` takes `{"text": "..."}` with 200 to 3,000 characters and returns the probability of each poet. All the options are at http://localhost:8000/docs.

Writing 300 characters takes about one second, and a guess about 3 ms, on a MacBook with an M2 Pro.

## Where to look

- [`mini_gpt.ipynb`](mini_gpt.ipynb): the first version, from attention by hand to a working GPT
- [`tadeusz/`](tadeusz): the code
- [`bielik.ipynb`](bielik.ipynb) and [`compare.ipynb`](compare.ipynb): tuning the large models in Colab
- [`classifier.ipynb`](classifier.ipynb): fine-tuning HerBERT in Colab
- [`style.ipynb`](style.ipynb): writing the passages for the style score in Colab

The plan is in [`docs/PLAN.md`](docs/PLAN.md).

## License

[MIT](LICENSE) for the code. The terms for the poems are at the end of each text file.
