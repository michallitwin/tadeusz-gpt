import logging

import pytest
from fastapi.testclient import TestClient

from tadeusz.api import app
from tadeusz.poets import POETS, load_split_texts


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:  # "with" runs the start of the service too
        yield client


@pytest.fixture(scope="module")
def passage():
    return load_split_texts()["test"][0][0]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("poet", ["Mickiewicz", "Słowacki"])
def test_write_continues_the_prompt(client, poet):
    answer = client.post("/write", json={"prompt": "Litwo", "poet": poet, "length": 20}).json()
    assert answer["text"].startswith("Litwo")
    assert len(answer["text"]) == len("Litwo") + 20
    assert answer["generated"]


def test_write_reports_skipped_characters(client):
    assert client.post("/write", json={"prompt": "Hej 7", "length": 5}).json()["skipped"] == ["7"]


def test_classify_returns_a_probability_for_every_poet(client, passage):
    answer = client.post("/classify", json={"text": passage}).json()
    assert set(answer["probabilities"]) == set(POETS)
    assert sum(answer["probabilities"].values()) == pytest.approx(1, abs=0.001)
    assert answer["probabilities"][answer["poet"]] == max(answer["probabilities"].values())


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/write", {"prompt": ""}),
        ("/write", {"prompt": "   "}),
        ("/write", {"prompt": "777"}),
        ("/write", {"prompt": "a" * 101}),
        ("/write", {"prompt": "Litwo", "length": 501}),
        ("/classify", {"text": ""}),
        ("/classify", {"text": " " * 300}),
        ("/classify", {"text": "a" * 3001}),
    ],
)
def test_bad_input_is_refused(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_the_log_has_the_time_but_not_the_text(client, caplog):
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        client.post("/write", json={"prompt": "Litwo", "length": 5})
    messages = [r.getMessage() for r in caplog.records if r.name == "uvicorn.error"]
    assert len(messages) == 1
    assert messages[0].startswith("POST /write 200 ")
    assert "Litwo" not in messages[0]
