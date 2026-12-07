import pytest
from pydantic import ValidationError

from emotion_ml.config import load_config
from emotion_ml.download_model import download_model


def test_load_default_config(monkeypatch):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.delenv("CONFIG_PATH", raising=False)
    config = load_config()
    assert config.train.dataset_version == "v2"
    assert config.inference.max_text_length == 2000


def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")


def test_load_config_missing_required_section(tmp_path):
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("train: {}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad_config)


def test_model_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    config = load_config()
    assert config.inference.model_dir == tmp_path


def test_download_model_requires_id(monkeypatch):
    monkeypatch.setenv("CLEARML_MODEL_ID", "")
    config = load_config()
    with pytest.raises(ValueError):
        download_model(config)
