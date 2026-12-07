FROM python:3.12.7-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_VERSION=2.5.1 \
    POETRY_VIRTUALENVS_CREATE=false \
    CONFIG_PATH=/app/configs/config.yaml \
    MODEL_DIR=/app/model

WORKDIR /app

RUN pip install --no-cache-dir "poetry==${POETRY_VERSION}"

COPY pyproject.toml poetry.lock README.md ./
RUN poetry install --only main --no-root --no-interaction --no-ansi

COPY configs ./configs
COPY src ./src
RUN poetry install --only main --only-root --no-interaction --no-ansi

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/model && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "emotion_ml.api:app", "--host", "0.0.0.0", "--port", "8000"]

