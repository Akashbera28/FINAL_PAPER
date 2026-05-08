from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap

from src.training.inference import MentalHealthPredictor
from src.utils.config import ProjectConfig, load_config
from src.utils.logger import get_logger


class ShapMentalHealthExplainer:
    """SHAP text explainer for transformer classifier outputs."""

    def __init__(self, config: ProjectConfig | None = None, predictor: MentalHealthPredictor | None = None):
        self.config = config or load_config()
        self.predictor = predictor or MentalHealthPredictor(self.config)
        self.masker = shap.maskers.Text(self.predictor.tokenizer)
        self.explainer = shap.Explainer(self.predictor.predict_proba, self.masker, output_names=self.config.labels)

    def explain(self, text: str, output_name: str = "shap_explanation") -> dict[str, object]:
        logger = get_logger(log_dir=self.config.resolve(self.config.outputs_dir))
        output_dir = self.config.resolve("outputs/shap")
        output_dir.mkdir(parents=True, exist_ok=True)

        shap_values = self.explainer([text])
        prediction = self.predictor.predict(text)
        pred_id = self.config.label2id[prediction["prediction"]]

        tokens = shap_values.data[0]
        values = shap_values.values[0, :, pred_id]
        ranked = sorted(zip(tokens, values), key=lambda item: abs(float(item[1])), reverse=True)
        important_words = [str(token).strip() for token, value in ranked if str(token).strip()][:10]

        plt.figure(figsize=(9, 5))
        top = ranked[:10]
        labels = [str(token) for token, _ in top]
        scores = [float(value) for _, value in top]
        colors = ["#54A24B" if score > 0 else "#E45756" for score in scores]
        plt.barh(labels[::-1], scores[::-1], color=colors[::-1])
        plt.title(f"SHAP Word Contributions: {prediction['prediction']}")
        plt.xlabel("SHAP value")
        plt.tight_layout()
        plot_path = output_dir / f"{output_name}.png"
        plt.savefig(plot_path, dpi=200, bbox_inches="tight")
        plt.close()

        html_path = output_dir / f"{output_name}.html"
        html = shap.plots.text(shap_values[:, :, pred_id], display=False)
        html_path.write_text(str(html), encoding="utf-8")

        logger.info("Saved SHAP explanation to %s and %s", html_path, plot_path)
        return {
            "prediction": prediction,
            "important_words": important_words,
            "plot_path": str(plot_path),
            "html_path": str(html_path),
        }

