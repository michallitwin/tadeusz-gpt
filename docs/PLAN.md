# Plan

Eleven phases. Each one ends with something that works and can be shown. Phases 8 and 11 are optional. The order from here is 5, 6, 9, 10, then 11 or 8. The coding agent writes the code. Michał reviews it and has to understand it before the next phase starts.

| Phase | Result | Shows |
|---|---|---|
| 1. Foundation | Modules, tests and CI | Engineering |
| 1b. Lower the loss | A table of what helped, and a better base model | Experiments |
| 2. LoRA from scratch | TadeuszGPT adapted to a second poet | How LoRA works |
| 3. Quantization from scratch | An int8 TadeuszGPT | How quantization works |
| 4. Pretrained model | A small Polish-capable LLM tuned with LoRA | Practical GenAI |
| 5. Poet classifier | A baseline and a fine-tuned BERT | NLP |
| 6. Scoring generated text | A style score and a copying check | LLM evaluation |
| 7. Demo | A public app and a finished README | Delivery |
| 8. Scans (optional) | Reading an old edition | Computer vision |
| 9. Faster writing | A KV cache from scratch | How inference works |
| 10. API and Docker | The models as a service | Deployment |
| 11. Learning from preferences (optional) | Bielik tuned on Michał's choices | Alignment |

## Phase 1: Foundation

1. Move the code from Part B of the notebook into `tadeusz/`: `data.py`, `model.py`, `train.py` and `generate.py`. Keep the names of the layers, so the saved weights still load.
2. Add ruff, pyright, pytest and a GitHub Actions workflow.
3. Add `tadeusz/evaluate.py`, which measures loss on a whole set, and use it for both the model and the bigram baseline.

- [x] The original checkpoint loads and has 164,823 parameters
- [x] Its loss on the whole validation set is 1.92, and the bigram baseline has 2.56
- [x] A test shows that changing a later character does not change the predictions for earlier ones
- [x] The same seed generates the same text
- [x] All the checks pass locally
- [x] All the checks pass in CI

## Phase 1b: Lower the loss

1. Change one thing at a time from the original settings: longer training, a falling learning rate, a wider model, a longer context.
2. Run each version with three seeds on the same device.
3. Combine what helped and watch for overfitting: training loss falls while validation loss rises.

- [x] The table shows every version with the mean and range of three seeds, including those that didn't help
- [x] The training loss is shown next to the validation loss
- [x] The base model for Phase 2 is chosen, with the reason

## Phase 2: LoRA from scratch

1. Prepare the second poet's text, starting with Słowacki's *Beniowski*, split by canto. Keep the 87-character vocabulary and record how many characters had to be replaced or removed.
2. Write `LoRALinear`: the frozen layer plus `(alpha / r) * B(A(x))`, with `A` small and random and `B` zero.
3. Load `tadeusz_gpt_v2.pt`, then replace `q` and `v` in every head. Freeze everything else.
4. Train with `r = 4`, then try `r = 2` and `r = 8`.
5. Compare no tuning, LoRA and full fine-tuning on the second poet and on *Pan Tadeusz*.

- [x] Right after the replacement, the output is the same as before
- [x] With `r = 4` on `q` and `v`, 15,360 parameters are trainable
- [x] After training, the frozen weights have not changed
- [x] Merging `A` and `B` into the original layer gives the same output, within rounding
- [x] The results table has all three versions, on both poets, with three seeds
- [x] The docs explain why `B` starts at zero and why not both

## Phase 3: Quantization from scratch

1. Turn the weights of each linear layer into int8 with one scale per layer, then turn them back when the layer runs.
2. Try one scale per output row and compare.
3. Measure the size of the weights, the speed and the loss.

- [x] A test checks that the rounding error of each weight is at most half a step
- [x] The table shows float32, int8 per layer and int8 per row
- [x] The README says plainly whether int8 made the model faster. It may not, because the weights are turned back into floats

## Phase 4: A pretrained model

1. Give the three candidates the same ten prompts and check them against the rules in `docs/TECH_STACK.md`:

   | Model | Parameters | Question it answers |
   |---|---|---|
   | `speakleash/Bielik-1.5B-v3` | 1.6B | The main candidate |
   | `Qwen/Qwen3-1.7B-Base` | 1.7B | Does a Polish model beat a general one of similar size? |
   | `speakleash/Bielik-4.5B-v3` | 4.8B | Does a larger model of the same family do better? |

   All three have the Apache 2.0 license (checked on 2026-12-27). Bielik needs a Hugging Face account and accepted terms. Do the whole phase with Bielik 1.5B first, then add the other two.
2. Fix the prompts, the sampling settings and the test texts before training.
3. Measure the model without tuning, including a version with example verses in the prompt.
4. Train with PEFT LoRA on the target poet.
5. Give the same prompts to a large Gemini model, as an upper reference. It is not trained.
6. Load the tuned model in full precision, 8-bit and 4-bit, and compare.

- [x] The three models are compared with the same texts, prompts and LoRA settings, and any difference in settings is recorded
- [x] Loss on the test texts is measured before and after tuning
- [x] Prompting with examples is compared with LoRA
- [x] Memory, speed and loss are measured for all three precisions on the same GPU
- [ ] The notebook runs from start to finish in a new Colab session

Closed on 2026-12-31 without two things, by Michał's choice: the full rerun of `bielik.ipynb`, so its box stays empty, and the Gemini reference of step 5. `compare.ipynb` was run in a new session.

## Phase 5: Poet classifier

1. Collect works by four or five poets. Cut them into passages of similar length and split them by whole work.
2. Remove titles, names of authors and footnotes, which would give the answer away.
3. Train TF-IDF with logistic regression, then fine-tune a Polish BERT model.
4. Read the mistakes and look for shortcuts, such as old spelling or characters' names.

- [x] A test shows that no work is in more than one split
- [x] Macro F1 and a confusion matrix are reported for both models on the test set
- [x] At least 20 mistakes are read and sorted by cause
- [x] One shortcut is tested, for example by hiding proper names

## Phase 6: Scoring generated text

1. Generate the same number of passages from the untuned model, the prompted model, the LoRA model and Gemini.
2. Score them with the classifier, next to real passages by the target poet.
3. Look for long word-for-word matches with the training data.
4. Skipped: Michał, not the agent, rates 50 passages without knowing which model wrote them, and we compare that with the classifier.

- [x] The style score is reported for all versions and for real passages
- [x] The copying check is reported for all versions
- [ ] The agreement between Michał's ratings and the classifier is reported. Skipped on 2027-01-02 for lack of time

## Phase 7: Demo

1. Build a Streamlit app: choose a poet, write a prompt, see the text and the classifier's guess.
2. Finish the README: the problem, the results, what did not work, and how to run it.
3. Deploy the app when Michał asks.

- [x] The app works in a private browser window, on a computer and on a phone
- [x] Generated text is marked as generated
- [x] A new reader can run the project from the README alone

## Phase 8: Scans (optional)

1. Choose public-domain scans. Michał transcribes 50 to 100 lines by hand, keeping the old spelling, because a model must not write its own answer key.
2. Compare an OCR engine with a vision-language model, such as Gemini.

- [ ] Character error rate is reported for both on the same lines
- [ ] The five worst lines are shown with the reason

## Phase 9: Faster writing

1. Give each attention head a cache of the keys and values it has already computed, so writing one more character needs only one new row.
2. Handle the end of the context. TadeuszGPT learned a vector for each of its 128 positions, so once the window slides, every position changes and the old cache is no longer valid.
3. Measure the speed with and without the cache, for texts of different lengths.

- [ ] A test shows that the cached and the plain version give the same logits, within rounding
- [ ] The same seed writes the same text with and without the cache
- [ ] The speed is reported below and above 128 characters, even if the cache doesn't help there

## Phase 10: API and Docker

1. Build a small FastAPI service: one endpoint writes with TadeuszGPT, one asks the classifier from Phase 5 who wrote a passage.
2. Check the input, limit its length and log the time of each request, but not the text.
3. Pack it in a Docker image that CI builds and tests.

- [ ] Tests cover a good request, an empty one and one that is too long
- [ ] The image starts from the README alone and answers a health check
- [ ] The response time is measured with several requests at once

## Phase 11: Learning from preferences (optional)

1. Show Michał pairs of continuations of the same prompt. He picks the better one, without knowing which settings wrote it. The agent and the classifier don't pick.
2. Tune the LoRA adapter on these pairs with DPO, which makes the chosen text more likely and the rejected one less likely.
3. Compare the versions before and after on prompts that were not used for training.

- [ ] The number of pairs is fixed before training, and some prompts are held out
- [ ] Michał compares the two versions blind, and the result is reported even if DPO did not help
- [ ] The test loss and the copying check of Phase 6 are reported again, to see what got worse

## When to stop

After Phase 4 the project already shows LoRA and quantization on a real model. If time is short, do 5, 6 and 10: they add a classifier, a real evaluation and a service.
