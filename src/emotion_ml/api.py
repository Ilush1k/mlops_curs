from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from emotion_ml.config import load_config
from emotion_ml.model import EmotionModel


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, examples=["I am so happy to see you again!"])


class PredictResponse(BaseModel):
    emotion: str
    confidence: float
    model_version: str


def create_app(config=None):
    config = config or load_config()
    model_path = config.inference.model_dir / "model.joblib"
    model = EmotionModel(config.inference.model_dir) if model_path.is_file() else None

    app = FastAPI(title="Emotion Classification API", version="1.0.0")

    @app.get("/health", response_model=HealthResponse)
    def health():
        if model is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "model_loaded": False,
                    "model_version": "none",
                },
            )
        return HealthResponse(status="ok", model_loaded=True, model_version=model.version)

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest):
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        text = request.text.strip()
        if not text:
            raise HTTPException(status_code=422, detail="Text must not be empty")

        max_length = config.inference.max_text_length
        if len(text) > max_length:
            raise HTTPException(
                status_code=422,
                detail=f"Text exceeds maximum length of {max_length} characters",
            )

        try:
            emotion, confidence = model.predict(text)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))

        return PredictResponse(
            emotion=emotion,
            confidence=confidence,
            model_version=model.version,
        )

    return app


app = create_app()
