# Model Card: Emotion Classification

## Назначение и ограничения модели

Модель предназначена для классификации коротких англоязычных текстов на 6 эмоциональных классов: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`.

Основные ограничения:
- работает только с английским языком;
- опирается на TF-IDF (униграммы и биграммы), поэтому слабо распознаёт сложный контекст, иронию и сарказм;
- обучена на подвыборке из 10 000 твитов, на текстах другого домена (новости, юридические документы, длинные статьи) качество будет ниже;
- тексты без буквенных токенов (только цифры, ссылки или пунктуация) не классифицируются и отклоняются сервисом с кодом `400`.

## Версия и происхождение артефакта

- Версия модели: `v1.0.0-tfidf_logistic_regression`
- Алгоритм: `TfidfVectorizer` (`max_features=50000`, `min_df=2`, `ngram_range=(1, 2)`, `sublinear_tf=True`) + `LogisticRegression` (`C=3.0`, `class_weight="balanced"`, `max_iter=1000`, `random_state=42`)
- Формат артефакта: `model.joblib` + `metadata.json`
- Commit SHA кода обучения: `0583b9aa9aaad73b7ca22a801706b6c8fdd888b9` (ветка `main`)
- ClearML Experiment ID: `a7e66a6f73fb4f6880580e2ceff4e001`
  Ссылка: https://app.clear.ml/projects/762a14e00c8f49949b6851b6d8e7f1b8/tasks/a7e66a6f73fb4f6880580e2ceff4e001/output/log
- ClearML Model ID: `71cca6b45c944bc491d92d50a85ea6b3`
  Ссылка на модель: https://app.clear.ml/projects/762a14e00c8f49949b6851b6d8e7f1b8/models/71cca6b45c944bc491d92d50a85ea6b3/general

## Используемые данные

- Версия датасета: `v2` (10 000 исходных строк, после предобработки и очистки дубликатов: `train` — 7 998, `validation` — 1 000, `test` — 1 000)
- ClearML Dataset ID: `25f886794c0142f6bd40335beed444b1`
  Ссылка: https://app.clear.ml/datasets/simple/0bb9f6e74e5e4dc78109fe189d4856f9/experiments/25f886794c0142f6bd40335beed444b1
- Подробное описание данных приведено в `DATASET_CARD.md`.

## Методика оценки и результаты

Все три модели обучались на одном и том же `train` сплите версии `v2` с одинаковым препроцессингом и TF-IDF признаками, а сравнивались на `validation`. Из-за дисбаланса классов в датасете основным критерием выбора модели выбрана метрика `Macro-F1` на `validation`. Тестовая выборка `test` при выборе модели не использовалась.

Сравнение экспериментов на `validation`:

| Эксперимент | Модель и параметры | Val Macro-F1 | Val Accuracy | ClearML Task ID |
|---|---|---:|---:|---|
| `tfidf_multinomial_nb` | `MultinomialNB(alpha=0.1)` | 0.5955 | 0.7390 | `30dd9c26d58a44388482a373f51cce85` |
| `tfidf_complement_nb` | `ComplementNB(alpha=0.3)` | 0.8736 | 0.8910 | `6147b37d58fb462aad23530889a486f0` |
| `tfidf_logistic_regression` | `LogisticRegression(C=3.0, class_weight="balanced")` | **0.8812** | 0.8860 | `a7e66a6f73fb4f6880580e2ceff4e001` |

Обоснование выбора: `tfidf_logistic_regression` показала наибольший `Macro-F1` на `validation` (`0.8812`), лучше справляясь с редкими классами эмоций за счёт `class_weight="balanced"`.

Итоговые метрики выбранной модели на отложенной выборке `test` (1 000 примеров):

| Метрика | Значение |
|---|---:|
| Macro-F1 | 0.8828 |
| Accuracy | 0.8910 |
| Weighted-F1 | 0.8911 |
| Macro-Precision | 0.8985 |
| Macro-Recall | 0.8697 |
