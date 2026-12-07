import json

import pandas as pd

from emotion_ml.config import load_config
from emotion_ml.data import prepare_version, sha256_file, split_dataframe
from emotion_ml.train import compute_metrics, train_all


def test_compute_metrics():
    metrics = compute_metrics(["joy", "sadness", "joy"], ["joy", "sadness", "joy"])
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_sha256_and_split_dataframe(tmp_path):
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("hello", encoding="utf-8")
    assert len(sha256_file(sample_file)) == 64

    rows = []
    for i in range(10):
        rows.append({"prepared_text": f"happy joy {i}", "emotion": "joy"})
        rows.append({"prepared_text": f"sad crying {i}", "emotion": "sadness"})
    df = pd.DataFrame(rows)

    splits = split_dataframe(df, test_size=0.2, val_ratio=0.5, random_state=42)
    assert len(splits["train"]) == 16
    assert len(splits["validation"]) == 2
    assert len(splits["test"]) == 2


def test_train_all_offline(tmp_path):
    config = load_config()
    version_dir = tmp_path / "versions" / "v2"
    version_dir.mkdir(parents=True)

    train_rows = []
    for i in range(12):
        train_rows.append({"source_row_id": i, "prepared_text": f"happy joy {i}", "emotion": "joy"})
        train_rows.append(
            {"source_row_id": i + 100, "prepared_text": f"sad tear {i}", "emotion": "sadness"}
        )
    eval_rows = [
        {"source_row_id": 200, "prepared_text": "happy joy day", "emotion": "joy"},
        {"source_row_id": 201, "prepared_text": "sad tear night", "emotion": "sadness"},
    ]

    pd.DataFrame(train_rows).to_csv(version_dir / "train.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(version_dir / "validation.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(version_dir / "test.csv", index=False)
    (version_dir / "manifest.json").write_text(
        json.dumps({"source_sha256": "abc"}),
        encoding="utf-8",
    )

    config.train.versions_dir = tmp_path / "versions"
    config.train.tfidf.min_df = 1
    config.inference.model_dir = tmp_path / "model"

    results, metadata = train_all(config, use_clearml=False)
    assert len(results) == 3
    assert (config.inference.model_dir / "model.joblib").is_file()
    assert (config.inference.model_dir / "metadata.json").is_file()
    assert metadata["dataset_version"] == "v2"


def test_prepare_version_offline(tmp_path):
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]
    items = [
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
    ]
    rows = []
    for label in range(6):
        for item in items:
            rows.append({"text": f"emotion {words[label]} word {item}", "label": label})
    raw_parquet = tmp_path / "emotion.parquet"
    pd.DataFrame(rows).to_parquet(raw_parquet, index=False)

    config = load_config()
    config.train.raw_parquet_path = raw_parquet
    config.train.expected_raw_sha256 = sha256_file(raw_parquet)
    config.train.versions_dir = tmp_path / "versions"
    config.train.sample_sizes = {"v1": 60}

    version_dir, dataset_id = prepare_version(config, version="v1", upload=False)
    assert dataset_id is None
    assert (version_dir / "train.csv").is_file()
    assert (version_dir / "validation.csv").is_file()
    assert (version_dir / "test.csv").is_file()
    assert (version_dir / "manifest.json").is_file()
