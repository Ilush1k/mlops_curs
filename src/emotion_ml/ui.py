import os

import httpx
import streamlit as st

from emotion_ml.config import load_env


def get_api_url():
    load_env()
    return os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def fetch_health(api_url):
    try:
        response = httpx.get(f"{api_url}/health", timeout=5.0)
        data = response.json()
        return response.status_code == 200, data
    except httpx.HTTPError as error:
        return False, {"detail": str(error)}


def request_prediction(api_url, text):
    try:
        response = httpx.post(f"{api_url}/predict", json={"text": text}, timeout=10.0)
        return response.status_code, response.json()
    except httpx.HTTPError as error:
        return 0, {"detail": str(error)}


def format_error(status_code, data):
    detail = data.get("detail", "Unknown error")
    if isinstance(detail, list) and detail:
        detail = detail[0].get("msg", str(detail))
    if status_code == 0:
        return f"API unavailable: {detail}"
    return f"API error ({status_code}): {detail}"


def main():
    st.set_page_config(page_title="Emotion Classification")
    st.title("Emotion Classification")

    api_url = get_api_url()
    healthy, health_data = fetch_health(api_url)
    if healthy:
        st.caption(f"API: {api_url} | Model version: {health_data['model_version']}")
    else:
        st.warning(f"API is not ready ({api_url}): {health_data}")

    text = st.text_area("English text", placeholder="I am so happy to see you again!")
    if st.button("Predict"):
        status_code, result = request_prediction(api_url, text)
        if status_code == 200:
            st.success(f"Emotion: {result['emotion']} (confidence: {result['confidence']})")
            st.caption(f"Model version: {result['model_version']}")
        else:
            st.error(format_error(status_code, result))


if __name__ == "__main__":
    main()
