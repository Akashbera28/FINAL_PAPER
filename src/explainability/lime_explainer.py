from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from lime.lime_text import LimeTextExplainer

from src.training.inference import MentalHealthPredictor
from src.utils.config import ProjectConfig, load_config
from src.utils.logger import get_logger


class LimeMentalHealthExplainer:
    """Generate local word-level LIME explanations for model predictions."""

    def __init__(self, config: ProjectConfig | None = None, predictor: MentalHealthPredictor | None = None):
        self.config = config or load_config()
        self.predictor = predictor or MentalHealthPredictor(self.config)
        self.explainer = LimeTextExplainer(class_names=self.config.labels)

    def explain(self, text: str, num_features: int = 10, output_name: str = "lime_explanation") -> dict[str, object]:
        logger = get_logger(log_dir=self.config.resolve(self.config.outputs_dir))
        explanation = self.explainer.explain_instance(
            text,
            self.predictor.predict_proba,
            num_features=num_features,
            labels=list(range(len(self.config.labels))),
        )
        pred = self.predictor.predict(text)
        pred_id = self.config.label2id[pred["prediction"]]
        weights = explanation.as_list(label=pred_id)

        output_dir = self.config.resolve("outputs/lime")
        output_dir.mkdir(parents=True, exist_ok=True)
        html_path = output_dir / f"{output_name}.html"
        explanation.save_to_file(str(html_path))

        words, scores = zip(*weights) if weights else ([], [])
        plt.figure(figsize=(8, 5))
        colors = ["#54A24B" if score > 0 else "#E45756" for score in scores]
        plt.barh(list(words)[::-1], list(scores)[::-1], color=colors[::-1])
        plt.title(f"LIME Explanation: {pred['prediction']}")
        plt.xlabel("Contribution")
        plt.tight_layout()
        plot_path = output_dir / f"{output_name}.png"
        plt.savefig(plot_path, dpi=200, bbox_inches="tight")
        plt.close()

        logger.info("Saved LIME explanation to %s and %s", html_path, plot_path)
        return {
            "prediction": pred,
            "important_words": [word for word, _ in weights],
            "weights": weights,
            "html_path": str(html_path),
            "plot_path": str(plot_path),
        }

