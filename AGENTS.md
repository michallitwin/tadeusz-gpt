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

## How we work

You write all the code. Michał directs the work, reviews it and must understand it.

- Before you write code, explain the idea in a few sentences.
- After each phase, walk him through the important lines: what goes in, what comes out, and why it is done this way.
- Then ask him two or three questions, like those in an interview. If an answer is wrong, explain it another way.
- Prefer code that is easy to explain over code that is clever.

Explain things in simple Polish when he writes in Polish. Code, comments, commits and documents are in English.

## Always

- Work on one phase at a time, in the order of `docs/PLAN.md`. Don't build ahead.
- Report only numbers that a run in this repo produced. If a result is bad, report it as it is.
- Keep the original checkpoint, `minigpt_pan_tadeusz.pt`, unchanged. New weights get new names.
- Ask before you download a model or a dataset, start a training run longer than about 10 minutes, or use anything that costs money, including API credits.
- Never push, publish a model or deploy the demo unless Michał asks.
