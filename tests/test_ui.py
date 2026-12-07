import httpx

from emotion_ml.ui import fetch_health, format_error, request_prediction


class DummyResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_fetch_health_ok(monkeypatch):
    def fake_get(url, timeout):
        return DummyResponse(200, {"status": "ok", "model_version": "v1.0.0"})

    monkeypatch.setattr(httpx, "get", fake_get)
    ok, data = fetch_health("http://127.0.0.1:8000")
    assert ok is True
    assert data["model_version"] == "v1.0.0"


def test_fetch_health_connection_error(monkeypatch):
    def fake_get(url, timeout):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", fake_get)
    ok, data = fetch_health("http://127.0.0.1:8000")
    assert ok is False
    assert "connection refused" in data["detail"]


def test_request_prediction_ok_and_error(monkeypatch):
    def fake_post(url, json, timeout):
        return DummyResponse(
            200,
            {"emotion": "joy", "confidence": 0.9, "model_version": "v1.0.0"},
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    code, data = request_prediction("http://127.0.0.1:8000", "I am happy!")
    assert code == 200
    assert data["emotion"] == "joy"

    assert "API error (422)" in format_error(422, {"detail": "Text must not be empty"})
    assert "String should have at least 1 character" in format_error(
        422, {"detail": [{"msg": "String should have at least 1 character"}]}
    )
    assert "API unavailable" in format_error(0, {"detail": "timeout"})
