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
| Pretrained model | Loss per token, on the same texts before and after |
| Quantization | Size of the weights, characters or tokens per second, loss |
| Classifier | Macro F1 and a confusion matrix |
| Generated style | Share of passages the classifier gives to the target poet |
| Copying | Share of generated text found word for word in the training data |
| Reading scans | Character error rate |

Losses of a character model and a token model can't be compared with each other.

## Rules

1. Compare versions on the same data, prompts and sampling settings.
2. Run small models with three seeds and report the mean and the range. If a model is too costly to run three times, say that it is one run.
3. For the style score, also report real passages from the target poet as the upper reference and the untuned model as the lower one.
4. Fix the prompts and the number of samples before looking at the output. Don't pick the best samples for the README without saying so.
5. A pretrained model may have seen these poems already. Say so next to its results.
6. Keep failed experiments, with the reason.

## Results

| Date | Phase | Version | Data | Metric | Result | Runs |
|---|---|---|---|---|---|---|
| 2026-12-27 | 0 | Bigram baseline | *Pan Tadeusz*, whole validation set | Loss | 2.56 | 3 |
| 2026-12-27 | 0 | TadeuszGPT, original weights | *Pan Tadeusz*, whole validation set | Loss | 1.92 | 1 |
| 2026-12-27 | 1 | TadeuszGPT, trained again with the modules, seed 0 | *Pan Tadeusz*, whole validation set | Loss | 1.93 | 1 |
