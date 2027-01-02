"""How long does the service take to answer when several requests come at once?

Start the service first, for example in Docker, then:

uv run python -m tadeusz.load_test
"""

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from tadeusz.data import ROOT
from tadeusz.poets import load_split_texts

AT_ONCE = (1, 4, 8)
REQUESTS = 24  # for each endpoint and each number of requests at once


def ask(url: str, body: dict) -> float:
    """Send one request and return the seconds until the whole answer is here."""
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()
    return time.perf_counter() - start


def measure(url: str, body: dict, at_once: int) -> dict:
    """Keep this many requests running until all are answered."""
    start = time.perf_counter()
    with ThreadPoolExecutor(at_once) as pool:
        seconds = sorted(pool.map(lambda _: ask(url, body), range(REQUESTS)))
    total = time.perf_counter() - start
    return {
        "at_once": at_once,
        "median_ms": round(statistics.median(seconds) * 1000),
        "p95_ms": round(seconds[int(0.95 * REQUESTS) - 1] * 1000),  # 95% of the answers were faster
        "per_second": round(REQUESTS / total, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the response time of the service.")
    parser.add_argument("--url", default="http://localhost:8000")
    url = parser.parse_args().url

    bodies = {
        "write": {"prompt": "Litwo! Ojczyzno", "length": 300},
        "classify": {"text": load_split_texts()["test"][0][0]},
    }
    result: dict = {"requests": REQUESTS}
    for name, body in bodies.items():
        ask(f"{url}/{name}", body)  # the first request is slower, so it is not counted
        result[name] = [measure(f"{url}/{name}", body, at_once) for at_once in AT_ONCE]
        for row in result[name]:
            print(name, row)
    path = ROOT / "results" / "10_response_time.json"
    path.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
