# Отчёт по курсовому проекту

## Основные ссылки и версии

- Репозиторий: https://github.com/Ilush1k/mlops_curs
- Основная ветка: `main`
- Итоговый Git tag: `v1.0.0`
- Итоговый commit SHA: определяется по тегу `v1.0.0` (`git rev-parse v1.0.0`)
- GitHub Actions CI: https://github.com/Ilush1k/mlops_curs/actions

## ClearML: данные, эксперименты и итоговая модель

| Сущность | Идентификатор | Ссылка |
|---|---|---|
| Dataset `v1` (3 000 строк) | `1e4e76ea42454e9aba32a4419c0f27e6` | https://app.clear.ml/datasets/simple/0bb9f6e74e5e4dc78109fe189d4856f9/experiments/1e4e76ea42454e9aba32a4419c0f27e6 |
| Dataset `v2` (10 000 строк) | `25f886794c0142f6bd40335beed444b1` | https://app.clear.ml/datasets/simple/0bb9f6e74e5e4dc78109fe189d4856f9/experiments/25f886794c0142f6bd40335beed444b1 |
| Эксперимент 1: `tfidf_multinomial_nb` | `30dd9c26d58a44388482a373f51cce85` | https://app.clear.ml/projects/762a14e00c8f49949b6851b6d8e7f1b8/tasks/30dd9c26d58a44388482a373f51cce85/output/log |
| Эксперимент 2: `tfidf_complement_nb` | `6147b37d58fb462aad23530889a486f0` | https://app.clear.ml/projects/762a14e00c8f49949b6851b6d8e7f1b8/tasks/6147b37d58fb462aad23530889a486f0/output/log |
| Эксперимент 3 (итоговый): `tfidf_logistic_regression` | `a7e66a6f73fb4f6880580e2ceff4e001` | https://app.clear.ml/projects/762a14e00c8f49949b6851b6d8e7f1b8/tasks/a7e66a6f73fb4f6880580e2ceff4e001/output/log |
| Итоговая модель (`v1.0.0-tfidf_logistic_regression`) | `71cca6b45c944bc491d92d50a85ea6b3` | https://app.clear.ml/projects/762a14e00c8f49949b6851b6d8e7f1b8/models/71cca6b45c944bc491d92d50a85ea6b3/general |

- Commit SHA, на котором обучены финальные эксперименты: `0583b9aa9aaad73b7ca22a801706b6c8fdd888b9`
- Итоговые метрики на `test`: `Macro-F1 = 0.8828`, `Accuracy = 0.8910`, `Weighted-F1 = 0.8911`

## Выполненные дополнительные компоненты

1. **Continuous Integration (GitHub Actions):** `.github/workflows/ci.yml` — проверка форматирования и качества (`ruff`), тесты (`pytest`), порог покрытия `>= 75%`, загрузка артефактов `junit.xml` и `coverage.xml`, сборка Docker-образа с тегом `${{ github.sha }}` после успешных тестов, скачивание итоговой модели из ClearML через GitHub Secrets, smoke-проверка `/health` и `/predict` и очистка временного контейнера.
2. **Пользовательский интерфейс (Streamlit):** `src/emotion_ml/ui.py` — обращается только к документированному FastAPI-сервису (`/health` и `/predict`), отображает предсказание, уверенность, версию модели и ошибки API.