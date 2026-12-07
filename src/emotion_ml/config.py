import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ClearMLConfig(BaseModel):
    project_name: str = Field(min_length=1)
    dataset_project: str = Field(min_length=1)
    dataset_name: str = Field(min_length=1)


class TfidfConfig(BaseModel):
    max_features: int = Field(gt=0)
    min_df: int = Field(ge=1)
    ngram_range: tuple[int, int]
    sublinear_tf: bool = True


class ExperimentConfig(BaseModel):
    name: str = Field(min_length=1)
    model_type: str = Field(min_length=1)
    params: dict = Field(default_factory=dict)


class TrainConfig(BaseModel):
    raw_parquet_path: Path
    source_url: str = Field(min_length=1)
    expected_raw_sha256: str = Field(min_length=1)
    versions_dir: Path
    models_dir: Path
    dataset_version: str = Field(min_length=1)
    sample_sizes: dict[str, int]
    test_size: float = Field(gt=0.0, lt=1.0)
    val_ratio_in_remainder: float = Field(gt=0.0, lt=1.0)
    random_state: int
    tfidf: TfidfConfig
    experiments: list[ExperimentConfig] = Field(min_length=1)


class InferenceConfig(BaseModel):
    model_dir: Path
    host: str = Field(min_length=1)
    port: int = Field(gt=0, lt=65536)
    max_text_length: int = Field(gt=0)


class AppConfig(BaseModel):
    clearml: ClearMLConfig
    train: TrainConfig
    inference: InferenceConfig


def load_env():
    env_file = Path(".env")
    if env_file.is_file():
        load_dotenv(env_file, override=True)


def load_config(config_path=None):
    load_env()
    path = Path(config_path or os.getenv("CONFIG_PATH", "configs/config.yaml"))
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        raw_data = yaml.safe_load(file)

    if not isinstance(raw_data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")

    config = AppConfig.model_validate(raw_data)
    env_model_dir = os.getenv("MODEL_DIR")
    if env_model_dir:
        config.inference.model_dir = Path(env_model_dir)
    return config
