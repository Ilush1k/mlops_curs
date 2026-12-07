import argparse
import time

import httpx


def wait_for_health(base_url):
    for _ in range(30):
        try:
            response = httpx.get(f"{base_url}/health", timeout=5.0)
            if response.status_code == 200:
                return response.json()
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Service at {base_url} did not become healthy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    base_url = parser.parse_args().url.rstrip("/")

    health = wait_for_health(base_url)
    assert health["status"] == "ok" and health["model_loaded"] is True
    print("Health OK:", health)

    predict_res = httpx.post(
        f"{base_url}/predict",
        json={"text": "I am so happy to see you again!"},
        timeout=10.0,
    )
    assert predict_res.status_code == 200, predict_res.text
    prediction = predict_res.json()
    assert prediction["model_version"] == health["model_version"]
    print("Predict OK:", prediction)

    bad_res = httpx.post(f"{base_url}/predict", json={"text": "   "}, timeout=10.0)
    assert bad_res.status_code == 422, bad_res.text
    print("Negative check OK:", bad_res.status_code)


if __name__ == "__main__":
    main()
