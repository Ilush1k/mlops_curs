import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from clearml import Dataset, OutputModel, Task
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB

from emotion_ml import __version__
from emotion_ml.config import load_config

MODELS = {
    "multinomial_nb": MultinomialNB,
    "complement_nb": ComplementNB,
    "logistic_regression": LogisticRegression,
}


def compute_metrics(y_true, y_pred):
    raw = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    return {name: round(float(value), 4) for name, value in raw.items()}


def load_splits(config, use_clearml, dataset_id=None):
    if use_clearml:
        if dataset_id:
            dataset = Dataset.get(dataset_id=dataset_id)
        else:
            dataset = Dataset.get(
                dataset_project=config.clearml.project_name,
                dataset_name=config.clearml.dataset_name,
                dataset_version=config.train.dataset_version,
            )
        dataset_id = dataset.id
        data_dir = Path(dataset.get_local_copy())
    else:
        data_dir = config.train.versions_dir / config.train.dataset_version

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "validation.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return train_df, val_df, test_df, manifest, dataset_id


def train_all(config, use_clearml=True, dataset_id=None):
    train_df, val_df, test_df, manifest, dataset_id = load_splits(
        config,
        use_clearml=use_clearml,
        dataset_id=dataset_id,
    )

    vectorizer = TfidfVectorizer(
        max_features=config.train.tfidf.max_features,
        min_df=config.train.tfidf.min_df,
        ngram_range=tuple(config.train.tfidf.ngram_range),
        sublinear_tf=config.train.tfidf.sublinear_tf,
        lowercase=False,
        token_pattern=r"(?u)\b[a-z]+(?:_[a-z]+)*\b",
        dtype=np.float32,
    )
    x_train = vectorizer.fit_transform(train_df["prepared_text"])
    x_val = vectorizer.transform(val_df["prepared_text"])

    results = []
    for exp in config.train.experiments:
        if exp.model_type not in MODELS:
            raise ValueError(f"Unsupported model_type: {exp.model_type}")
        classifier = MODELS[exp.model_type](**exp.params)
        classifier.fit(x_train, train_df["emotion"])
        val_metrics = compute_metrics(val_df["emotion"], classifier.predict(x_val))
        results.append(
            {
                "experiment": exp,
                "classifier": classifier,
                "val_metrics": val_metrics,
            }
        )

    best = max(results, key=lambda item: item["val_metrics"]["macro_f1"])
    x_test = vectorizer.transform(test_df["prepared_text"])
    test_metrics = compute_metrics(test_df["emotion"], best["classifier"].predict(x_test))

    model_version = f"v{__version__}-{best['experiment'].name}"
    output_dir = config.inference.model_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    metadata_path = output_dir / "metadata.json"

    bundle = {
        "vectorizer": vectorizer,
        "classifier": best["classifier"],
        "model_version": model_version,
    }
    metadata = {
        "model_version": model_version,
        "experiment_name": best["experiment"].name,
        "model_type": best["experiment"].model_type,
        "params": best["experiment"].params,
        "tfidf_params": config.train.tfidf.model_dump(),
        "dataset_version": config.train.dataset_version,
        "dataset_source_sha256": manifest.get("source_sha256"),
        "clearml_dataset_id": dataset_id,
        "clearml_task_id": None,
        "clearml_model_id": None,
        "val_metrics": best["val_metrics"],
        "test_metrics": test_metrics,
    }
    joblib.dump(bundle, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if use_clearml:
        for item in results:
            exp = item["experiment"]
            is_best = exp.name == best["experiment"].name
            task = Task.init(
                project_name=config.clearml.project_name,
                task_name=exp.name,
                reuse_last_task_id=False,
                output_uri=True,
            )
            task.connect(
                {
                    "dataset_version": config.train.dataset_version,
                    "clearml_dataset_id": dataset_id,
                    "model_type": exp.model_type,
                    "params": exp.params,
                    "tfidf": config.train.tfidf.model_dump(),
                    "random_state": config.train.random_state,
                    "is_best": is_best,
                }
            )
            logger = task.get_logger()
            for name, value in item["val_metrics"].items():
                logger.report_single_value(name=f"val_{name}", value=value)
            item["task_id"] = task.id

            if is_best:
                for name, value in test_metrics.items():
                    logger.report_single_value(name=f"test_{name}", value=value)
                metadata["clearml_task_id"] = task.id
                output_model = OutputModel(
                    task=task,
                    name=f"emotion-{model_version}",
                    framework="ScikitLearn",
                )
                output_model.update_weights(weights_filename=str(model_path))
                metadata["clearml_model_id"] = output_model.id
                metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                task.upload_artifact(name="model_bundle", artifact_object=str(model_path))
                task.upload_artifact(name="model_metadata", artifact_object=str(metadata_path))

            task.close()

    return results, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--no-clearml", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    results, metadata = train_all(
        config, use_clearml=not args.no_clearml, dataset_id=args.dataset_id
    )

    for item in results:
        name = item["experiment"].name
        metrics = item["val_metrics"]
        print(
            f"{name}: val_macro_f1={metrics['macro_f1']} val_accuracy={metrics['accuracy']} "
            f"task_id={item.get('task_id')}"
        )

    print(f"Best model: {metadata['model_version']}")
    print(f"Test metrics: {metadata['test_metrics']}")
    print(f"ClearML task_id={metadata['clearml_task_id']} model_id={metadata['clearml_model_id']}")


if __name__ == "__main__":
    main()
