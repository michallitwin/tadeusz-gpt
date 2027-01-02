# Evaluation

How we measure, so that the numbers can be trusted.

## Data splits

- **Training set:** the model learns from it.
- **Validation set:** we choose settings with it.
- **Test set:** used once per version, at the end of a phase. Nothing is changed because of it.

Split by whole work, never by random lines or passages. For one long poem, split by whole cantos. Otherwise parts of the same text end up on both sides and the score is too high.

Remove headers, footers, footnotes and repeated passages before splitting. Record the source, the edition and the number of characters.

*Pan Tadeusz* is an exception: the original model used the first 90% for training and the last 10% for validation, with no test set. Keep that split and call its score a validation loss.

## Metrics

| Part | Metric |
|---|---|
| TadeuszGPT | Cross-entropy loss per character, on the whole set, not on random batches |
| Pretrained models | Loss per character, on the same texts before and after |
| Quantization | Size of the weights, characters or tokens per second, loss |
| Classifier | Macro F1 and a confusion matrix |
| Generated style | Share of passages the classifier gives to the target poet |
| Copying | Share of generated text found word for word in the training data |
| Reading scans | Character error rate |

Loss per token can't be compared between models that cut text into different tokens. To compare them, divide the total loss on a text by its number of characters, and use the same texts and the same amount of context for every model.

## What each phase is compared with

A phase is worth keeping only if it beats its baseline, or if the result explains why it doesn't.

| Phase | Baseline | New version | Better means |
|---|---|---|---|
| 1 | Bigram | TadeuszGPT | Lower loss |
| 2 | The model without tuning, and full fine-tuning | LoRA | Loss on the new poet close to full fine-tuning, with far fewer trained parameters and less forgotten |
| 3 | float32 weights | int8 weights | Much smaller, with almost the same loss |
| 4 | The untuned model, and the same model with examples in the prompt | LoRA | Lower loss on the test texts |
| 5 | TF-IDF with logistic regression | Fine-tuned BERT | Higher macro F1 |
| 6 | Text from the untuned model | Text from the LoRA model | More often taken for the target poet, without copying |
| 8 | An OCR engine | A vision-language model | Lower character error rate |

## The comparison with Gemini

Every version continued the same ten prompts, ten times each.

| Version | Trained by us | Taken for the target poet | Copied text |
|---|---|---|---|
| Bielik 4.5B, untuned | No | 15% | 0.1% |
| Bielik 4.5B, examples in the prompt | No | 21% | 0.7% |
| Bielik 4.5B with LoRA | Yes | 39% | 0.0% |
| Gemini, examples in the prompt | No | 47% | 0.0% |
| Real passages by the poet | - | 63% | 0.0% |

No person rated these texts. A blind rating of 50 passages was planned and skipped, so the style score rests on the classifier alone. The details are under Phase 6 below.

Loss is not in this table. We can't measure Gemini's loss on our texts in the same way, so for our own models it is reported separately, per character.

## Reading the loss

The loss says how surprised the model is by the real next character. Lower is better, and 0 would be perfect. `e` to the power of the loss is roughly the number of characters the model is still choosing between.

All four on the *Pan Tadeusz* validation set:

| Model | Loss | Choosing between | Next character right |
|---|---|---|---|
| Blind guess among 87 characters | 4.47 | 87 | 1% |
| Always the most common character | 3.39 | 30 | 14% |
| Bigram | 2.56 | 13 | 24% |
| TadeuszGPT | 1.92 | 7 | 42% |

Loss is the main metric. Accuracy is only a help for the reader: in a poem several next characters can be correct, and accuracy doesn't see how sure the model was.

## Rules

1. Compare versions on the same data, prompts and sampling settings.
2. Run small models with three seeds and report the mean and the range. If a model is too costly to run three times, say that it is one run.
3. For the style score, also report real passages from the target poet as the upper reference and the untuned model as the lower one.
4. Fix the prompts and the number of samples before looking at the output. Don't pick the best samples for the README without saying so.
5. A pretrained model may have seen these poems already. Say so next to its results.
6. Keep failed experiments, with the reason.
7. Gemini is a reference, not a baseline to beat. Record the model name, the date and the cost.

## Results

| Date | Phase | Version | Data | Metric | Result | Runs |
|---|---|---|---|---|---|---|
| 2026-12-27 | 0 | Bigram baseline | *Pan Tadeusz*, whole validation set | Loss | 2.56 | 3 |
| 2026-12-27 | 0 | TadeuszGPT, original weights | *Pan Tadeusz*, whole validation set | Loss | 1.92 | 1 |
| 2026-12-27 | 1 | TadeuszGPT, trained again with the modules, seed 0 | *Pan Tadeusz*, whole validation set | Loss | 1.93 | 1 |
| 2026-12-27 | 1b | TadeuszGPT v2 settings | *Pan Tadeusz*, whole validation set | Loss | 1.68 | 3 |
| 2026-12-29 | 2 | v2 without tuning | *Beniowski*, test set | Loss | 2.22 | 1 |
| 2026-12-29 | 2 | v2 with LoRA, r = 4 | *Beniowski*, test set | Loss | 1.81 | 3 |
| 2026-12-29 | 2 | v2 with full fine-tuning | *Beniowski*, test set | Loss | 1.70 | 3 |
| 2026-12-29 | 3 | v2, float32 | *Pan Tadeusz*, whole validation set | Loss | 1.6835 | 3 |
| 2026-12-29 | 3 | v2, int8 per layer | *Pan Tadeusz*, whole validation set | Loss | 1.6839 | 3 |
| 2026-12-29 | 3 | v2, int8 per row | *Pan Tadeusz*, whole validation set | Loss | 1.6838 | 3 |
| 2026-12-30 | 4 | Bielik 1.5B, untuned | *Beniowski*, test set | Loss per character | 1.274 | 1 |
| 2026-12-30 | 4 | Bielik 1.5B, examples in the prompt | *Beniowski*, test set | Loss per character | 1.224 | 1 |
| 2026-12-30 | 4 | Bielik 1.5B with LoRA | *Beniowski*, test set | Loss per character | 1.190 | 1 |
| 2026-12-30 | 4 | Qwen3 1.7B, untuned | *Beniowski*, test set | Loss per character | 1.511 | 1 |
| 2026-12-30 | 4 | Qwen3 1.7B with LoRA | *Beniowski*, test set | Loss per character | 1.381 | 1 |
| 2026-12-30 | 4 | Bielik 4.5B, untuned | *Beniowski*, test set | Loss per character | 1.165 | 1 |
| 2026-12-30 | 4 | Bielik 4.5B with LoRA | *Beniowski*, test set | Loss per character | 1.080 | 1 |
| 2027-01-01 | 5 | Always "Słowacki" | Five poets, validation set | Macro F1 | 0.085 | 1 |
| 2027-01-01 | 5 | TF-IDF with logistic regression | Five poets, test set | Macro F1 | 0.766 | 1 |
| 2027-01-01 | 5 | HerBERT, fine-tuned | Five poets, test set | Macro F1 | 0.664 | 3 |
| 2027-01-02 | 6 | Real *Beniowski* | 82 passages of the test cantos | Taken for Słowacki | 63% | 1 |
| 2027-01-02 | 6 | Bielik 4.5B, untuned | 99 generated passages | Taken for Słowacki | 15% | 1 |
| 2027-01-02 | 6 | Bielik 4.5B, examples in the prompt | 100 generated passages | Taken for Słowacki | 21% | 1 |
| 2027-01-02 | 6 | Bielik 4.5B with LoRA | 100 generated passages | Taken for Słowacki | 39% | 1 |
| 2027-01-02 | 6 | Gemini, examples in the prompt | 92 generated passages | Taken for Słowacki | 47% | 1 |

## Phase 1b: what lowered the loss

Mean of three seeds, with the range of the validation loss. All ran on the Mac's GPU.

| Version | Steps | Training loss | Validation loss | Range | Next character right |
|---|---|---|---|---|---|
| Original settings | 5,000 | 1.86 | 1.92 | 1.91 to 1.93 | 42% |
| Falling learning rate | 5,000 | 1.96 | 2.00 | 1.99 to 2.01 | 40% |
| Longer context, 128 | 5,000 | 1.90 | 1.96 | 1.94 to 1.97 | 41% |
| Longer training | 15,000 | 1.67 | 1.78 | 1.78 to 1.79 | 46% |
| Wider, d = 128 | 5,000 | 1.61 | 1.76 | 1.76 to 1.76 | 47% |
| Wider and longer training | 15,000 | 1.39 | 1.73 | 1.72 to 1.74 | 48% |
| The same, longer context | 15,000 | 1.29 | 1.71 | 1.70 to 1.72 | 49% |
| The same, falling learning rate | 15,000 | 1.39 | 1.70 | 1.70 to 1.70 | 49% |
| **All four changes (v2)** | 15,000 | 1.31 | **1.68** | 1.68 to 1.69 | 50% |

- A wider model and longer training helped most.
- A longer context and a falling learning rate made a short run worse, but helped the wider model in a long run.
- The model now overfits: its training loss is 0.37 lower than its validation loss, against 0.07 before. More steps alone won't help. More text might.
- The versions were chosen with the validation set, and there is no test set, so 1.68 may be slightly too good.
- The saved v2 weights are from seed 0, which is the first run, not the best of the three.

## Phase 2: LoRA against full fine-tuning

TadeuszGPT v2 adapted to Słowacki's *Beniowski*: 3,000 steps, mean of three seeds, with the range of the *Beniowski* validation loss. The splits are in `data/README.md`.

| Version | Trained parameters | *Beniowski*, validation | Range | *Beniowski*, test | *Pan Tadeusz*, validation |
|---|---|---|---|---|---|
| No tuning | 0 | 2.15 | one model | 2.22 | 1.68 |
| LoRA, r = 2 | 7,680 | 1.77 | 1.77 to 1.77 | 1.83 | 1.76 |
| LoRA, r = 4 | 15,360 | 1.75 | 1.75 to 1.75 | 1.81 | 1.77 |
| LoRA, r = 8 | 30,720 | 1.74 | 1.74 to 1.74 | 1.79 | 1.79 |
| Full fine-tuning | 632,663 | 1.64 | 1.64 to 1.64 | 1.70 | 1.79 |

- LoRA with r = 4 trains 2.4% of the parameters and gets 78% of the improvement of full fine-tuning on the test set.
- LoRA was expected to forget much less of *Pan Tadeusz*. It forgets only a little less, and with r = 8 about the same.
- Full fine-tuning with a smaller learning rate (0.00003) was better than every LoRA version on both poets: 1.67 and 1.73 on the validation sets. This is one run.
- LoRA was not faster: about 50 seconds a run, against 45. At this size there is little to save.

### Choosing the learning rate

One run each, seed 0, r = 4 for LoRA. The lowest *Beniowski* validation loss was chosen.

| Method | Learning rate | *Beniowski*, validation | *Pan Tadeusz*, validation |
|---|---|---|---|
| LoRA | 0.0003 | 1.77 | 1.76 |
| **LoRA** | 0.001 | **1.75** | 1.77 |
| LoRA | 0.003 | 1.76 | 1.78 |
| LoRA | 0.01 | 1.77 | 1.79 |
| Full | 0.00003 | 1.67 | 1.73 |
| **Full** | 0.0001 | **1.64** | 1.79 |
| Full | 0.0003 | 1.65 | 1.86 |
| Full | 0.001 | 1.70 | 2.00 |

The learning rate was not tuned again for r = 2 and r = 8. `alpha` stayed at 8, so the correction is multiplied by 4, 2 and 1 for r = 2, 4 and 8.

### Why B starts at zero, and why not both

The correction is `(alpha / r) * B(A(x))`. With `B` at zero it is zero, so training starts from exactly the old model.

If `A` were zero too, nothing would ever be learned. The gradient of `A` is multiplied by `B`, and the gradient of `B` by `A`, so both would stay at zero. With a random `A`, `B` moves in the first step, and `A` from the second.

## Phase 3: int8 weights

The three seeds of TadeuszGPT v2, with the weights of every linear layer stored as int8. Nothing was trained. The loss is on the whole *Pan Tadeusz* validation set. The speed is for writing 500 characters on the CPU of a MacBook with an M2 Pro: the median of five rounds, in which the versions take turns.

| Version | Size of the weights | Validation loss | Change, by seed | Characters per second |
|---|---|---|---|---|
| float32 | 2.53 MB | 1.6835 | - | 367 |
| int8, one scale per layer | 0.73 MB | 1.6839 | +0.0003, +0.0004, +0.0004 | 295 |
| int8, one scale per row | 0.74 MB | 1.6838 | +0.0005, +0.0004, -0.0002 | 294 |

- The weights are 3.5 times smaller, and the loss is almost the same. The three seeds of v2 differ from each other by 0.013, far more than int8 changes any of them.
- It is not 4 times smaller, because the embeddings, layer norms, biases and scales stay float32. They are 5% of the parameters.
- int8 made the model about 20% slower. The weights are turned back into floats every time a layer runs, which is extra work. A faster version would need to multiply the int8 numbers directly.
- One scale per row makes the average rounding error of a weight smaller, 0.0006 against 0.0010, but the loss doesn't show a clear difference. One scale per layer is already precise enough for this model.

## Phase 4: Bielik 1.5B

`speakleash/Bielik-1.5B-v3`, a Polish model with 1.6 billion parameters, adapted to *Beniowski* with PEFT LoRA on `q` and `v`: r = 16, alpha = 32, learning rate 0.0002. It ran in `bielik.ipynb` on a free Colab T4. These were the first settings tried; nothing else was tuned. The loss is per character, on passages of about 1,000 characters.

| Version | Trained parameters | *Beniowski*, validation | *Beniowski*, test |
|---|---|---|---|
| Untuned | 0 | 1.241 | 1.274 |
| About 2,000 characters of *Beniowski* in the prompt | 0 | 1.188 | 1.224 |
| LoRA | 2,490,368 | 1.152 | 1.190 |

- LoRA beat both baselines while training 0.16% of the parameters. Training took two minutes.
- Three seeds gave validation losses of 1.1519, 1.1525 and 1.1519. The test is one run, seed 0.
- The second of three epochs was the best with every seed. In the third the training loss still fell and the validation loss rose slightly.
- Before tuning the model continued the ten fixed prompts with prose. After it, it writes in verse, but the sense is weak and it often repeats itself. All the texts are in `results/4_bielik_1.5b_samples.json`. Some of them miss the space after the prompt: our code dropped it when it turned tokens back into text. This is fixed for later runs.
- *Beniowski* is a well-known text, so Bielik may have seen it before we did anything.
- The losses of TadeuszGPT are not directly comparable: it reads other lengths of text and a version with some characters replaced.

### 16, 8 and 4 bits

The tuned model loaded with bitsandbytes on the same T4. The loss is on the validation cantos, and the speed is the median of three runs.

| Weights | Memory | Validation loss | Tokens per second |
|---|---|---|---|
| 16-bit | 3.20 GB | 1.152 | 17.7 |
| 8-bit | 1.71 GB | 1.157 | 5.1 |
| 4-bit (nf4) | 0.96 GB | 1.224 | 12.4 |

8 bits cost almost no quality but ran 3.5 times slower. 4 bits lost most of what LoRA had gained: the result is worse than the untuned 16-bit model with examples in the prompt. LoRA was trained next to 16-bit weights; training it next to 4-bit weights was not tried. The 16-bit version is the one to use when the memory allows it.

### Three models

`compare.ipynb` measured two more models on the same T4 type, with the same texts, prompts and LoRA settings, in 16 bits. The settings are those of Bielik 1.5B and were not tuned for the new models. One run each, seed 0, test loss per character:

| Model | Memory | Untuned | Examples in the prompt | LoRA | LoRA's gain |
|---|---|---|---|---|---|
| Qwen3 1.7B | 3.44 GB | 1.511 | 1.453 | 1.381 | 0.130 |
| Bielik 1.5B | 3.20 GB | 1.274 | 1.224 | 1.190 | 0.084 |
| Bielik 4.5B | 9.51 GB | 1.165 | 1.114 | 1.080 | 0.086 |

- Untuned Bielik 1.5B beat tuned Qwen3 1.7B, a slightly larger model that is not made for Polish. Without tuning Qwen sometimes switched to English.
- Bielik 4.5B was the best in every column. Untuned, it already beat the tuned Bielik 1.5B. It needs three times the memory, and training took 423 seconds instead of 119.
- The order was the same for all three models: LoRA, then examples, then no tuning.
- The differences between the models are over 100 times larger than those between the three seeds of Bielik 1.5B (0.0006). The new models have one seed.
- Qwen's validation loss was still falling in the third and last epoch, so longer training might help it. The best epoch of both Bieliks was the second.
- One difference in settings: Bielik 4.5B read the four blocks of a batch one at a time, to fit in memory. The gradients add up to the same update, apart from rounding.

## Phase 5: who wrote it?

Passages of about 400 characters by five poets, split by whole work. The data is described in `data/README.md`. HerBERT is the mean of three seeds, with the range. TF-IDF has no randomness, so it has one run.

| Version | Validation | Test | Test, names hidden |
|---|---|---|---|
| **TF-IDF with logistic regression** | 0.711 | **0.766** | 0.739 |
| HerBERT, fine-tuned | 0.625 (0.562 to 0.659) | 0.664 (0.633 to 0.682) | 0.658 (0.651 to 0.666) |

- The simple model won, with every seed of HerBERT. HerBERT has over 100 million weights and only 1,367 training passages.
- HerBERT may have stopped too early: in 4 of 6 runs its last epoch was the best. Its settings were fixed before the first run and were not tuned, while TF-IDF was chosen from nine settings on the validation set. Longer training was not tried after the test scores were known.
- Pieces of words (2 to 5 characters) gave 0.711 on the validation set, and whole words 0.577. Polish has many endings, and pieces see what the forms of a word have in common.
- **Shortcut tested:** 1,167 names of heroes and places were replaced with X, in training too. TF-IDF lost 0.027, so names help a little but are not the main clue.
- The test set is small, 43 to 81 passages per poet, and passages from one work are alike. Differences of a few hundredths mean little.

TF-IDF on the test set. Rows: who wrote it. Columns: the guess.

| Written by | Mickiewicz | Słowacki | Syrokomla | Konopnicka | Tetmajer |
|---|---|---|---|---|---|
| Mickiewicz | **59** | 4 | 2 | 0 | 1 |
| Słowacki | 17 | **55** | 2 | 5 | 2 |
| Syrokomla | 5 | 0 | **41** | 0 | 0 |
| Konopnicka | 2 | 4 | 6 | **27** | 4 |
| Tetmajer | 3 | 6 | 4 | 0 | **37** |

HerBERT on the test set, seed 0:

| Written by | Mickiewicz | Słowacki | Syrokomla | Konopnicka | Tetmajer |
|---|---|---|---|---|---|
| Mickiewicz | **60** | 2 | 2 | 1 | 1 |
| Słowacki | 21 | **36** | 11 | 5 | 8 |
| Syrokomla | 11 | 0 | **35** | 0 | 0 |
| Konopnicka | 3 | 2 | 6 | **23** | 9 |
| Tetmajer | 5 | 2 | 2 | 0 | **41** |

### The mistakes

TF-IDF made 67 mistakes in 286 passages. The coding agent read 36 of them and sorted them by the likely cause. The positions are in `results/5_mistakes.json`.

| Likely cause | Mistakes | Example |
|---|---|---|
| A subject or setting typical of another poet | 19 | Słowacki's *Hugo*, about Teutonic Knights and Lithuania, taken for Mickiewicz |
| A solemn, religious or patriotic tone | 9 | Konopnicka's text for a mass, taken for Syrokomla |
| No clear cause | 8 | |

- *Hugo* alone gives 12 of Słowacki's 26 mistakes.
- About three quarters of Konopnicka's training passages are for children. In the test set her two solemn works have 12 mistakes in 17 passages, and *O Janku Wędrowniczku*, for children, has 3 in 20. The model learned her children's poems more than her style.
- All three HerBERT runs were also wrong on 33 of the 67, so about half of these passages are hard for both.
- For Phase 6: real Słowacki is recognized in 55 of 81 passages, 68%. Generated text should be compared with that, not with 100%.

## Phase 6: does it sound like Słowacki?

The classifier of Phase 5 (TF-IDF) guessed the author of each generated passage. It was not trained on *Beniowski*. Each text was cut to 400 to 640 characters, like the classifier's own passages. A word counts as copied if it is inside a run of five or more words that is also in *Beniowski*. Real cantos were compared with the other cantos.

| Version | Passages | Taken for Słowacki | 95% interval | Copied words | Most copied in one passage |
|---|---|---|---|---|---|
| Bielik 4.5B, untuned | 99 | 15% | 9 to 22% | 0.1% | 5.1% |
| Bielik 4.5B, examples in the prompt | 100 | 21% | 14 to 29% | 0.7% | 37.7% |
| **Bielik 4.5B with LoRA** | 100 | **39%** | 24 to 54% | 0.0% | 0.0% |
| Gemini, examples in the prompt | 92 | 47% | 31 to 62% | 0.0% | 0.0% |
| Real *Beniowski*, test cantos | 82 | 63% | - | 0.0% | 0.0% |

The intervals come from drawing the ten prompts again with replacement, because passages from one prompt are alike.

- **LoRA beat both baselines.** It is 12 to 37 points above the untuned model and 7 to 29 above the examples in the prompt.
- **LoRA and Gemini can't be told apart.** The difference is between 5 points for LoRA and 22 for Gemini.
- LoRA copied nothing. The examples tempted the model to copy: its longest copies come mostly from the verses in its own prompt.
- Part of the gain is form. All 100 LoRA texts have at least six line breaks, and 52 of the 99 untuned ones.
- Generated text is still taken for Słowacki less often than real Słowacki, which gets 63% and not 100%.

What limits this result:

- The classifier partly learned subjects, so a high score does not mean a good poem. No person rated the texts.
- The conditions are not identical. Bielik continued the text with temperature 0.8 and top-p 0.9. Gemini got an instruction to write in Słowacki's style, and no temperature was set.
- Gemini is `gemini-4-carbon`, asked on 2027-01-02 for $1.42. Eight of its 100 answers reached the token limit and came back empty. They were left out, not replaced. One untuned Bielik text was empty too.
- One run per version. *Beniowski* is well known, so Bielik and Gemini may have seen it before.

## Phase 10: response time

The Docker image on a MacBook with an M2 Pro, with the requests sent from the same computer. `/write` wrote 300 characters, and `/classify` read one passage of the test set. Each row is 24 requests, or 40 without the limit. The first request of each kind was not counted.

| Endpoint | Requests at once | Median | 95% were faster than | Answers per second |
|---|---|---|---|---|
| `/write`, no limit | 1 | 1,038 ms | 1,054 ms | 1.0 |
| `/write`, no limit | 4 | 2,112 ms | 2,179 ms | 1.9 |
| `/write`, no limit | 8 | 14,016 ms | 14,132 ms | 0.6 |
| `/write`, three at a time | 1 | 1,108 ms | 1,199 ms | 0.9 |
| `/write`, three at a time | 4 | 1,668 ms | 3,322 ms | 1.8 |
| **`/write`, three at a time** | 8 | **4,002 ms** | 4,808 ms | 1.9 |
| `/classify` | 1 | 3 ms | 4 ms | 360 |
| `/classify` | 4 | 7 ms | 8 ms | 541 |
| `/classify` | 8 | 15 ms | 18 ms | 495 |

- The model writes one character at a time, so most of the work is many short steps in Python, and Python runs one thread at a time. That is the likely reason why eight threads were slower than one; it was not profiled.
- Limits of 1, 2, 3 and 4 were tried once each. With eight requests at once the medians were 8.4, 4.9, 3.9 and 4.4 seconds. Three and four are close.
- At first a waiting request held one of the server's 40 threads, so with 45 texts requested at once even `/health` took 1.2 seconds. Now waiting takes no thread: in the same test `/health` took 2 ms and `/classify` 4 ms.
- A real server with fewer or slower cores will give other numbers.
