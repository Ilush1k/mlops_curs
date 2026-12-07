import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from emotion_ml.api import create_app
from emotion_ml.config import load_config
from emotion_ml.model import EmotionModel
from emotion_ml.preprocessing import prepare_text


@pytest.fixture
def client(tmp_path):
    texts = [
        "i am so happy and excited today",
        "wonderful joyful great day smiling face",
        "i feel very sad and lonely crying",
        "terrible heartbreak crying face",
        "i am furious and angry right now",
        "hate this mad angry feeling",
    ]
    labels = ["joy", "joy", "sadness", "sadness", "anger", "anger"]
    prepared = [prepare_text(text) for text in texts]

    vectorizer = TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b[a-z]+(?:_[a-z]+)*\b")
    x_train = vectorizer.fit_transform(prepared)
    classifier = LogisticRegression(random_state=42)
    classifier.fit(x_train, labels)

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": classifier,
            "model_version": "v1.0.0-test",
        },
        tmp_path / "model.joblib",
    )

    config = load_config()
    config.inference.model_dir = tmp_path
    config.inference.max_text_length = 200
    return TestClient(create_app(config=config))


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "v1.0.0-test",
    }


def test_docs_available(client):
    assert client.get("/docs").status_code == 200


def test_predict_positive_and_stateless(client):
    payload = {"text": "I am so happy and excited today!"}
    first = client.post("/predict", json=payload)
    second = client.post("/predict", json=payload)

    assert first.status_code == 200
    body = first.json()
    assert body["emotion"] == "joy"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["model_version"] == "v1.0.0-test"
    assert second.json() == body


def test_predict_negative_inputs(client):
    assert client.post("/predict", json={"text": "   "}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"text": 123}).status_code == 422
    assert client.post("/predict", json={"text": "a" * 201}).status_code == 422
    assert client.post("/predict", json={"text": "12345 !!!"}).status_code == 400


def test_service_without_model(tmp_path):
    config = load_config()
    config.inference.model_dir = tmp_path
    no_model_client = TestClient(create_app(config=config))

    health = no_model_client.get("/health")
    assert health.status_code == 503
    assert health.json()["model_loaded"] is False
    assert no_model_client.post("/predict", json={"text": "hello world"}).status_code == 503


def test_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        EmotionModel(tmp_path)
