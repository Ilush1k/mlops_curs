import argparse
import hashlib
import json

import httpx
import pandas as pd
from clearml import Dataset
from sklearn.model_selection import train_test_split

from emotion_ml.config import load_config
from emotion_ml.preprocessing import clean_source_rows, prepare_dataframe

EMOTIONS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
OUTPUT_COLUMNS = ["source_row_id", "prepared_text", "emotion"]


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_raw_dataset(config):
    raw_path = config.train.raw_parquet_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.is_file():
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            response = client.get(config.train.source_url)
            response.raise_for_status()
            raw_path.write_bytes(response.content)

    actual_sha256 = sha256_file(raw_path)
    if actual_sha256 != config.train.expected_raw_sha256:
        raise ValueError(f"SHA-256 mismatch for {raw_path}: {actual_sha256}")
    return raw_path


def split_dataframe(df, test_size, val_ratio, random_state):
    train_df, remainder = train_test_split(
        df,
        test_size=test_size,
        stratify=df["emotion"],
        random_state=random_state,
    )
    val_df, test_df = train_test_split(
        remainder,
        test_size=1.0 - val_ratio,
        stratify=remainder["emotion"],
        random_state=random_state,
    )
    splits = {"train": train_df, "validation": val_df, "test": test_df}
    expected_classes = set(df["emotion"])
    seen_texts = set()
    for name, part in splits.items():
        texts = set(part["prepared_text"])
        if seen_texts & texts:
            raise ValueError(f"Duplicate text in split {name}")
        seen_texts.update(texts)
        if set(part["emotion"]) != expected_classes:
            raise ValueError(f"Missing emotion classes in split {name}")
    return splits


def prepare_version(config, version, upload=True, parent_id=None):
    raw_path = ensure_raw_dataset(config)
    raw_df = pd.read_parquet(raw_path, columns=["text", "label"])
    raw_df["emotion"] = raw_df["label"].map(EMOTIONS)
    cleaned = clean_source_rows(raw_df)

    sample_size = config.train.sample_sizes[version]
    sample, _ = train_test_split(
        cleaned,
        train_size=sample_size,
        stratify=cleaned["emotion"],
        random_state=config.train.random_state,
    )
    sample = sample.copy()
    sample["source_row_id"] = sample.index
    prepared = prepare_dataframe(sample)

    splits = split_dataframe(
        prepared,
        test_size=config.train.test_size,
        val_ratio=config.train.val_ratio_in_remainder,
        random_state=config.train.random_state,
    )

    version_dir = config.train.versions_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)

    split_meta = {}
    for name, part in splits.items():
        split_path = version_dir / f"{name}.csv"
        part.to_csv(
            split_path,
            columns=OUTPUT_COLUMNS,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
        split_meta[name] = {"rows": len(part), "sha256": sha256_file(split_path)}

    manifest = {
        "version": version,
        "source_url": config.train.source_url,
        "source_sha256": config.train.expected_raw_sha256,
        "sample_size": sample_size,
        "random_state": config.train.random_state,
        "split_rule": "80/10/10 stratified by emotion",
        "splits": split_meta,
    }
    manifest_path = version_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    dataset_id = None
    if upload:
        dataset = Dataset.create(
            dataset_project=config.clearml.dataset_project,
            dataset_name=config.clearml.dataset_name,
            dataset_version=version,
            parent_datasets=[parent_id] if parent_id else None,
        )
        dataset.add_files(str(version_dir))
        dataset.upload()
        dataset.finalize()
        dataset_id = dataset.id
        manifest["clearml_dataset_id"] = dataset_id
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return version_dir, dataset_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    parent_id = None
    for version in config.train.sample_sizes:
        version_dir, dataset_id = prepare_version(
            config,
            version=version,
            upload=not args.no_upload,
            parent_id=parent_id,
        )
        parent_id = dataset_id
        print(f"Prepared {version} in {version_dir} | clearml_dataset_id={dataset_id}")


if __name__ == "__main__":
    main()
