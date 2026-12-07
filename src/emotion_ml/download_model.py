import argparse
import os
import shutil
from pathlib import Path

from clearml import Model, Task

from emotion_ml.config import load_config


def download_model(config, model_id=None):
    resolved_id = model_id or os.getenv("CLEARML_MODEL_ID")
    if not resolved_id:
        raise ValueError("Provide --model-id or set CLEARML_MODEL_ID")

    output_dir = config.inference.model_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Model(model_id=resolved_id)
    task = Task.get_task(task_id=model.task)
    model_src = model.get_local_copy() or task.artifacts["model_bundle"].get_local_copy()
    shutil.copy2(Path(model_src), output_dir / "model.joblib")
    if "model_metadata" in task.artifacts:
        shutil.copy2(
            Path(task.artifacts["model_metadata"].get_local_copy()),
            output_dir / "metadata.json",
        )
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--model-id", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = download_model(config, model_id=args.model_id)
    print(f"Model downloaded to {output_dir}")


if __name__ == "__main__":
    main()
