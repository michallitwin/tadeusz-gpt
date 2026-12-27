# TadeuszGPT

Instructions for coding agents working in this repo.

## The project

TadeuszGPT is a character-level GPT built from scratch in PyTorch and trained on *Pan Tadeusz*. It is growing into a study of Polish poetry with three questions: can a model learn a poet's style, can another model tell who wrote a passage, and can a model read an old edition?

It is a learning and portfolio project. Michał must be able to explain every line in a job interview.

## Start here

Before you plan, build or change anything, read these files in full:

1. `docs/SPEC.md`: what we are building and why
2. `docs/TECH_STACK.md`: the technology choices
3. `docs/CODE_STANDARDS.md`: how to write the code
4. `docs/PROCESS.md`: how to plan, build and check the work
5. `docs/EVALUATION.md`: how to measure results honestly
6. `docs/STATUS.md`: what exists today and how to run it
7. `docs/PLAN.md`: the phases, in order

Read `docs/BRAND.md` before you make a chart or change the demo.

If the documents and the code disagree, say so and ask. Don't guess.

## Who writes what

| Michał writes | You write |
|---|---|
| `LoRALinear` and the LoRA training run | Modules moved from the notebook |
| The int8 quantization | Tests and CI |
| The training loops for the pretrained model and the classifier | Data loading, charts and the demo |

For the parts Michał writes:

- Explain the idea, give hints and ask questions. Don't write the solution, not even in a test or an example, unless he asks for it.
- When he shows you code, check it against the phase's criteria. Say what is wrong and why, then let him fix it.
- You may write the tests first, so he has something to build against.

Explain things in simple Polish when he writes in Polish. Code, comments, commits and documents are in English.

## Always

- Work on one phase at a time, in the order of `docs/PLAN.md`. Don't build ahead.
- Report only numbers that a run in this repo produced. If a result is bad, report it as it is.
- Keep the original checkpoint, `minigpt_pan_tadeusz.pt`, unchanged. New weights get new names.
- Ask before you download a model or a dataset, start a training run longer than about 10 minutes, or use anything that costs money.
- Never push, publish a model or deploy the demo unless Michał asks.
