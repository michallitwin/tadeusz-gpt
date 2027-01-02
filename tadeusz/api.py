"""The service: TadeuszGPT writes, and the classifier guesses who wrote a passage.

uv run uvicorn tadeusz.api:app
"""

import logging
import time
from asyncio import Semaphore
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, StringConstraints

from tadeusz.beniowski import clean_prompt
from tadeusz.classify import guess_poet, train_classifier
from tadeusz.data import ROOT, build_vocab, decode, encode, load_text
from tadeusz.generate import generate
from tadeusz.model import CHECKPOINT, load_model
from tadeusz.poets import MIN_CHARS

WEIGHTS = {"Mickiewicz": CHECKPOINT, "Słowacki": ROOT / "tadeusz_gpt_beniowski.pt"}
# Texts written at the same time; the other requests wait for their turn. Without a limit the threads get in
# each other's way, and eight requests at once took 14 seconds each.
WRITERS = 3
writers = Semaphore(WRITERS)
log = logging.getLogger("uvicorn.error")  # the server's own log, which is already set up
tools = {}  # the models, filled once when the service starts


class WriteRequest(BaseModel):
    """What TadeuszGPT should continue, and how."""

    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    poet: Literal["Mickiewicz", "Słowacki"] = "Mickiewicz"
    length: int = Field(300, ge=1, le=500)  # characters
    temperature: float = Field(0.8, ge=0.3, le=1.2)


class PassageRequest(BaseModel):
    """The passage whose author should be guessed."""

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=MIN_CHARS, max_length=3000)]


@asynccontextmanager
async def prepare(app: FastAPI):
    """Load everything before the first request, so that no visitor waits for it."""
    torch.set_num_threads(1)  # the model is so small that sharing the work between cores slows it down
    tools["vocab"] = build_vocab(load_text())
    tools["models"] = {poet: load_model(path) for poet, path in WEIGHTS.items()}
    tools["classifier"] = train_classifier()
    yield


app = FastAPI(title="TadeuszGPT", lifespan=prepare)


@app.middleware("http")
async def log_time(request: Request, call_next):
    """Log how long each request took, but never its text."""
    start = time.perf_counter()
    response = await call_next(request)
    milliseconds = (time.perf_counter() - start) * 1000
    log.info("%s %s %d %.0f ms", request.method, request.url.path, response.status_code, milliseconds)
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    """Answer only when the models are loaded."""
    return {"status": "ok"}


@app.post("/write")
async def write(request: WriteRequest) -> dict:
    """Continue the prompt with the small model."""
    stoi, itos = tools["vocab"]
    prompt, skipped = clean_prompt(request.prompt, stoi)
    if not prompt:
        raise HTTPException(422, "The prompt has no characters that the model knows.")
    model, start = tools["models"][request.poet], encode(prompt, stoi)
    # Writing runs in a thread, so the service can answer others. Waiting for a turn takes no thread.
    async with writers:
        ids = await run_in_threadpool(generate, model, start, request.length, request.temperature)
    return {"text": decode(ids, itos), "skipped": skipped, "generated": True}


@app.post("/classify")
def classify(request: PassageRequest) -> dict:
    """Guess which of the five poets wrote the passage."""
    chances = guess_poet(tools["classifier"], request.text)
    return {"poet": next(iter(chances)), "probabilities": {p: round(c, 4) for p, c in chances.items()}}
