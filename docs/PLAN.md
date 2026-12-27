# Plan

Eight phases. Each one ends with something that works and can be shown. Phases 1 to 7 are the project; Phase 8 is optional.

| Phase | Result | Shows |
|---|---|---|
| 1. Foundation | Modules, tests and CI | Engineering |
| 2. LoRA from scratch | TadeuszGPT adapted to a second poet | How LoRA works |
| 3. Quantization from scratch | An int8 TadeuszGPT | How quantization works |
| 4. Pretrained model | A small Polish-capable LLM tuned with LoRA | Practical GenAI |
| 5. Poet classifier | A baseline and a fine-tuned BERT | NLP |
| 6. Scoring generated text | A style score and a copying check | LLM evaluation |
| 7. Demo | A public app and a finished README | Delivery |
| 8. Scans (optional) | Reading an old edition | Computer vision |

## Phase 1: Foundation

**Who:** the coding agent. Michał reviews.

1. Move the code from Part B of the notebook into `tadeusz/`: `data.py`, `model.py`, `train.py` and `generate.py`. Keep the names of the layers, so the saved weights still load.
2. Add ruff, pyright, pytest and a GitHub Actions workflow.
3. Add `tadeusz/evaluate.py`, which measures loss on a whole set, and use it for both the model and the bigram baseline.

- [x] The original checkpoint loads and has 164,823 parameters
- [x] Its loss on the whole validation set is 1.92, and the bigram baseline has 2.56
- [x] A test shows that changing a later character does not change the predictions for earlier ones
- [x] The same seed generates the same text
- [x] All the checks pass locally
- [ ] All the checks pass in CI

## Phase 2: LoRA from scratch

**Who:** Michał writes `tadeusz/lora.py` and the training run. The agent prepares the data and the tests.

1. Prepare the second poet's text, starting with Słowacki's *Beniowski*, split by canto. Keep the 87-character vocabulary and record how many characters had to be replaced or removed.
2. Write `LoRALinear`: the frozen layer plus `(alpha / r) * B(A(x))`, with `A` small and random and `B` zero.
3. Load the saved weights, then replace `q` and `v` in every head. Freeze everything else.
4. Train with `r = 4`, then try `r = 2` and `r = 8`.
5. Compare no tuning, LoRA and full fine-tuning on the second poet and on *Pan Tadeusz*.

- [ ] Right after the replacement, the output is the same as before
- [ ] With `r = 4` on `q` and `v`, 7,680 parameters are trainable
- [ ] After training, the frozen weights have not changed
- [ ] Merging `A` and `B` into the original layer gives the same output, within rounding
- [ ] The results table has all three versions, on both poets, with three seeds
- [ ] Michał can explain why `B` starts at zero and why not both

## Phase 3: Quantization from scratch

**Who:** Michał writes `tadeusz/quantize.py`. The agent writes the tests and the benchmark.

1. Turn the weights of each linear layer into int8 with one scale per layer, then turn them back when the layer runs.
2. Try one scale per output row and compare.
3. Measure the size of the weights, the speed and the loss.

- [ ] A test checks that the rounding error of each weight is at most half a step
- [ ] The table shows float32, int8 per layer and int8 per row
- [ ] The README says plainly whether int8 made the model faster. It may not, because the weights are turned back into floats

## Phase 4: A pretrained model

**Who:** Michał writes the training loop. The agent prepares the data and the Colab notebook.

1. Choose the model with the rules in `docs/TECH_STACK.md`.
2. Fix the prompts, the sampling settings and the test texts before training.
3. Measure the model without tuning, including a version with example verses in the prompt.
4. Train with PEFT LoRA on the target poet.
5. Load the tuned model in full precision, 8-bit and 4-bit, and compare.

- [ ] The model, its license and the reason for the choice are recorded
- [ ] Loss on the test texts is measured before and after tuning
- [ ] Prompting with examples is compared with LoRA
- [ ] Memory, speed and loss are measured for all three precisions on the same GPU
- [ ] The notebook runs from start to finish in a new Colab session

## Phase 5: Poet classifier

**Who:** Michał writes the training loop. The agent prepares the data.

1. Collect works by four or five poets. Cut them into passages of similar length and split them by whole work.
2. Remove titles, names of authors and footnotes, which would give the answer away.
3. Train TF-IDF with logistic regression, then fine-tune a Polish BERT model.
4. Read the mistakes and look for shortcuts, such as old spelling or characters' names.

- [ ] A test shows that no work is in more than one split
- [ ] Macro F1 and a confusion matrix are reported for both models on the test set
- [ ] At least 20 mistakes are read and sorted by cause
- [ ] One shortcut is tested, for example by hiding proper names

## Phase 6: Scoring generated text

**Who:** together.

1. Generate the same number of passages from the untuned model, the prompted model and the LoRA model.
2. Score them with the classifier, next to real passages by the target poet.
3. Look for long word-for-word matches with the training data.
4. Michał rates 50 passages without knowing which model wrote them, and we compare that with the classifier.

- [ ] The style score is reported for all versions and for real passages
- [ ] The copying check is reported for all versions
- [ ] The agreement between Michał's ratings and the classifier is reported

## Phase 7: Demo

**Who:** the agent. Michał reviews.

1. Build a Streamlit app: choose a poet, write a prompt, see the text and the classifier's guess.
2. Finish the README: the problem, the results, what did not work, and how to run it.
3. Deploy the app when Michał asks.

- [ ] The app works in a private browser window, on a computer and on a phone
- [ ] Generated text is marked as generated
- [ ] A new reader can run the project from the README alone

## Phase 8: Scans (optional)

**Who:** Michał transcribes. The agent builds the comparison.

1. Choose public-domain scans and transcribe 50 to 100 lines by hand, keeping the old spelling.
2. Compare an OCR engine with a vision-language model.

- [ ] Character error rate is reported for both on the same lines
- [ ] The five worst lines are shown with the reason

## When to stop

After Phase 4 the project already shows LoRA and quantization on a real model. If time is short, go straight to Phase 7 and leave 5, 6 and 8 for later.
