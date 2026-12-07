from pathlib import Path

import joblib

from emotion_ml.preprocessing import prepare_text


class EmotionModel:
    def __init__(self, model_dir):
        model_path = Path(model_dir) / "model.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        bundle = joblib.load(model_path)
        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]
        self.version = bundle.get("model_version", "unknown")

    def predict(self, text):
        prepared = prepare_text(text)
        if not prepared:
            raise ValueError("Text contains no valid words after preprocessing")

        features = self.vectorizer.transform([prepared])
        probabilities = self.classifier.predict_proba(features)[0]
        best_index = int(probabilities.argmax())
        emotion = str(self.classifier.classes_[best_index])
        confidence = round(float(probabilities[best_index]), 4)
        return emotion, confidence
