# Классификация эмоций по английскому тексту

MLOps-проект по определению эмоции английского текста (6 классов: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`). Проект включает версионирование данных и учёт экспериментов в ClearML, обучение и выбор модели, HTTP-сервис на FastAPI, упаковку в Docker, интерфейс на Streamlit и CI в GitHub Actions.

## Требования к окружению

- Python `3.12` (`>=3.12,<3.13`)
- Poetry `2.5.1` (или совместимая версия 2.x)
- Docker (для сборки и запуска контейнера)

## Восстановление зависимостей

```bash
git clone https://github.com/Ilush1k/mlops_curs.git
cd mlops_curs
git checkout v1.0.0
poetry install
```

Все зависимости зафиксированы в `pyproject.toml` и `poetry.lock`.

## Конфигурация и переменные окружения

Настройки хранятся в YAML-файле `configs/config.yaml` и разделены на секции `clearml`, `train` и `inference`. Обязательные параметры проверяются при запуске через Pydantic (`src/emotion_ml/config.py`).

Для значений, зависящих от среды запуска (пути, адрес API, ключи ClearML), используются переменные окружения. Шаблон лежит в `.env.example` (без реальных секретов):

```bash
cp .env.example .env
```

После копирования при работе с ClearML нужно заполнить `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY` и `CLEARML_MODEL_ID` (`71cca6b45c944bc491d92d50a85ea6b3`). Файл `.env` добавлен в `.gitignore` и `.dockerignore`.

## Получение данных и модели

### Вариант 1 — скачать итоговую модель из ClearML

При заполненных ключах ClearML в `.env` (или переменных окружения):

```bash
poetry run python -m emotion_ml.download_model --model-id 71cca6b45c944bc491d92d50a85ea6b3
```

Файлы `model.joblib` и `metadata.json` сохранятся в `models/current/`.

### Вариант 2 — воспроизвести данные и модель локально без ClearML

Скрипт скачает исходный датасет `dair-ai/emotion` с HuggingFace, проверит его SHA-256, подготовит версии `v1` и `v2` и обучит те же 3 модели с фиксированным `random_state=42`:

```bash
poetry run python -m emotion_ml.data --no-upload
poetry run python -m emotion_ml.train --no-clearml
```

Итоговая модель сохранится в `models/current/`.

## Запуск тестов

```bash
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest --cov=emotion_ml --cov-fail-under=75
```

## Обучение и воспроизведение экспериментов в ClearML

1. Подготовка и загрузка двух версий датасета (`v1` и `v2`) в ClearML:

```bash
poetry run python -m emotion_ml.data
```

2. Запуск трёх сравнимых экспериментов на версии `v2` (`MultinomialNB`, `ComplementNB`, `LogisticRegression`) и регистрация лучшей модели по validation Macro-F1:

```bash
poetry run python -m emotion_ml.train --dataset-id 25f886794c0142f6bd40335beed444b1
```

Подробности по данным и метрикам — в `DATASET_CARD.md` и `MODEL_CARD.md`.

## Сборка и запуск Docker

Сборка образа (базовый образ `python:3.12.7-slim`, запуск под непривилегированным пользователем `appuser`):

```bash
docker build -t emotion-ml:1.0.0 .
```

Запуск сервиса одной командой (предварительно модель должна лежать в `models/current/`):

PowerShell:
```powershell
docker run --rm -p 8000:8000 -v "${PWD}/models/current:/app/model:ro" emotion-ml:1.0.0
```

Bash:
```bash
docker run --rm -p 8000:8000 -v "$(pwd)/models/current:/app/model:ro" emotion-ml:1.0.0
```

Автоматическая smoke-проверка запущенного контейнера:

```bash
poetry run python scripts/smoke_test.py --url http://127.0.0.1:8000
```

Локальный запуск API без Docker:

```bash
poetry run uvicorn emotion_ml.api:app --host 127.0.0.1 --port 8000
```

## Примеры запросов к API

Документация OpenAPI доступна по адресу `http://127.0.0.1:8000/docs`.

Проверка готовности (`GET /health`):

```bash
curl http://127.0.0.1:8000/health
```

Пример ответа:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "v1.0.0-tfidf_logistic_regression"
}
```

Корректный запрос предсказания (`POST /predict`):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so happy to see you again!"}'
```

Пример ответа:

```json
{
  "emotion": "joy",
  "confidence": 0.6335,
  "model_version": "v1.0.0-tfidf_logistic_regression"
}
```

Пример ошибочного запроса (пустой текст возвращает `422`):

```bash
curl -i -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "   "}'
```

## Пользовательский интерфейс (Streamlit)

UI не содержит собственной копии модели и работает только через HTTP API (`GET /health` и `POST /predict`). Адрес сервиса задаётся через переменную `API_URL` (по умолчанию `http://127.0.0.1:8000`).

Запуск при работающем FastAPI-сервисе:

```bash
poetry run streamlit run src/emotion_ml/ui.py
```

Интерфейс открывается на `http://localhost:8501`, показывает текущую версию модели из `/health`, принимает текст, выводит предсказание и уверенность модели либо сообщение об ошибке сервиса.

## Схема ML-процесса и инференса

```mermaid
flowchart LR
    Raw["HuggingFace Parquet<br/>(dair-ai/emotion)"] --> Data["emotion_ml.data<br/>очистка + split 80/10/10"]
    Data --> ClearMLData["ClearML Dataset<br/>v1 (3 000) и v2 (10 000)"]
    ClearMLData --> Train["emotion_ml.train<br/>TF-IDF + 3 модели"]
    Train --> ClearMLExp["ClearML Experiments<br/>сравнение по val Macro-F1"]
    ClearMLExp --> ClearMLModel["ClearML Model Registry<br/>model.joblib + metadata.json"]
    ClearMLModel --> Download["emotion_ml.download_model"]
    Download --> API["FastAPI в Docker<br/>/health, /predict, /docs"]
    UI["Streamlit UI"] -->|HTTP| API
```

## Схема CI-пайплайна

```mermaid
flowchart LR
    Trigger["Push в main / tag v* /<br/>Pull Request в main"] --> Test["Job: test<br/>ruff check + ruff format<br/>pytest + coverage >= 75%"]
    Test --> Artifacts["Upload artifacts<br/>junit.xml + coverage.xml"]
    Test --> Docker["Job: docker<br/>docker build (tag = commit SHA)"]
    Docker --> Model["Скачивание модели<br/>из ClearML по секретам"]
    Model --> Smoke["Запуск контейнера<br/>проверка /health и /predict"]
    Smoke --> Cleanup["Удаление временного<br/>контейнера (if: always)"]
```

## Структура репозитория

```text
.
├── .github/workflows/ci.yml      # CI-пайплайн GitHub Actions
├── configs/config.yaml           # Конфигурация clearml, train и inference
├── scripts/smoke_test.py         # Smoke-проверка запущенного API/контейнера
├── src/emotion_ml/
│   ├── api.py                    # FastAPI-сервис (/health, /predict, /docs)
│   ├── config.py                 # Загрузка и валидация конфигурации
│   ├── data.py                   # Подготовка v1/v2 и загрузка в ClearML Dataset
│   ├── download_model.py         # Скачивание итоговой модели из ClearML
│   ├── model.py                  # Загрузка model.joblib и инференс
│   ├── preprocessing.py          # Очистка текста (единая для train и inference)
│   ├── train.py                  # Обучение 3 моделей и логирование в ClearML
│   └── ui.py                     # Пользовательский интерфейс Streamlit
├── tests/                        # Автоматические тесты (pytest)
├── Dockerfile                    # Сборка контейнера инференс-сервиса
├── .dockerignore
├── .env.example                  # Шаблон переменных окружения без секретов
├── pyproject.toml                # Описание проекта и зависимостей
├── poetry.lock                   # Зафиксированные версии зависимостей
├── DATASET_CARD.md               # Описание датасета и версий данных
├── MODEL_CARD.md                 # Описание итоговой модели и метрик
├── REPORT.md                     # Ссылки, идентификаторы и отчёт проверки
└── README.md
```