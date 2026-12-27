# Specification

## Goal

Show, on one theme, how a language model is built, adapted, compressed and measured. The theme is Polish poetry.

The reader is an engineer or a recruiter hiring for a junior AI or ML role. In two minutes they should see what was built, what the results are and what did not work.

## Three questions

### 1. Can a model learn a poet's style? (generative AI)

- Adapt TadeuszGPT to a second poet with LoRA written from scratch, and compare it with no tuning and with full fine-tuning.
- Measure what the model forgets about *Pan Tadeusz*.
- Quantize TadeuszGPT to int8 by hand.
- Adapt a small pretrained model that knows Polish, using a standard LoRA library, and compare it before and after.

### 2. Can a model tell who wrote a passage? (NLP)

- Classify passages by poet with a simple baseline and a fine-tuned Polish BERT model.
- Use the classifier to score generated text: how often is it taken for the target poet, before and after LoRA?
- Check that generated text is not copied from the training data.

### 3. Can a model read an old edition? (computer vision, optional)

- Transcribe lines from public-domain scans and compare two ways of reading them.

## Demo

One small public app. The user picks a poet and a prompt, sees the model's text and the classifier's guess. If part 3 is built, the user can also upload a scan.

## Requirements

- Every result can be reproduced from the repo with a command or a notebook.
- Every comparison has a baseline and uses the same data for each version.
- Texts are in the public domain. Their source is recorded.
- The README has a results table and a section on what did not work.

## Not in scope

- Training a large model from scratch
- Paid APIs in the demo or in the tests. A paid model may be used only as a reference in an experiment
- User accounts or a database
- Claims that the model understands poetry
