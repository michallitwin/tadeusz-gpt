# The service of tadeusz/api.py. See "Run the service" in README.md.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /bin/uv
WORKDIR /app

# The libraries come first: they change rarely, so Docker can reuse this layer after a change in the code.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --only-group service --no-cache

COPY tadeusz tadeusz
COPY data data
COPY results/5_tfidf_val.json results/
COPY pan_tadeusz.txt tadeusz_gpt_v2.pt tadeusz_gpt_beniowski.pt ./

# The service needs no rights to change its own files.
USER nobody
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
HEALTHCHECK --start-period=30s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health')"]
CMD ["uvicorn", "tadeusz.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
