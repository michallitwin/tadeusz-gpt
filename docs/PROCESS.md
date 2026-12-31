# Process

## Before a phase

1. Read `docs/STATUS.md` and the phase in `docs/PLAN.md`.
2. Say in a few sentences what will change, which files, and what the result will be compared with.
3. Wait for Michał's approval.

## During a phase

1. Work in small steps. Add a test with each piece of code.
2. Before a long training run, do a short one, about 50 steps, to check that the loss falls and nothing crashes.

## Finishing a phase

1. Check every criterion in the plan by running something. Tick it only if it passed.
2. Add the results to the table in `docs/EVALUATION.md`.
3. Update `docs/STATUS.md`, and the README if a reader would notice the change.
4. Commit with a short message that says what changed.
5. Walk Michał through the code. Don't start the next phase until it is clear.

## Checks

From Phase 1, these must pass before every commit:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

- Tests take less than a minute in total. They download nothing and use tiny models.
- CI runs the same checks. It never trains a model.
- `lefthook.yml` runs them on every commit that changes a Python file. Turn it on once per clone with `uv run lefthook install`.

## Rules

- Never invent, round up or leave out a result.
- Never weaken a test, a rule or a criterion to make it pass. If it looks wrong, stop and ask.
- Never tune anything on a test set.
- Never use `git commit --no-verify`.
- Never push unless Michał asks.
