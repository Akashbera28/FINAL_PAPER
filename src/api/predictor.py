from __future__ import annotations

from src.explainability.emotional_analysis import analyze_emotion
from src.training.inference import MentalHealthPredictor
from src.utils.config import ProjectConfig, load_config


class PredictionService:
    """Small service layer used by Streamlit, notebooks, or future APIs."""

    def __init__(self, config: ProjectConfig | None = None):
        self.config = config or load_config()
        self.predictor = MentalHealthPredictor(self.config)

    def analyze(self, text: str) -> dict[str, object]:
        prediction = self.predictor.predict(text)
        prediction["emotional_analysis"] = analyze_emotion(text)
        return prediction

