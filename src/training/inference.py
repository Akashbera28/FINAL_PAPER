from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocessing.text_cleaner import clean_text
from src.utils.config import ProjectConfig, load_config


class MentalHealthPredictor:
    """Reusable model loading and inference wrapper."""

    def __init__(self, config: ProjectConfig | None = None, model_dir: str | None = None):
        self.config = config or load_config()
        self.model_dir = self.config.resolve(model_dir or self.config.model_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
        self.model.eval()

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        cleaned = [clean_text(text) for text in texts]
        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            padding=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        return probs

    def predict(self, text: str) -> dict[str, object]:
        probs = self.predict_proba([text])[0]
        pred_id = int(np.argmax(probs))
        label = self.config.id2label[pred_id]
        return {
            "text": text,
            "clean_text": clean_text(text),
            "prediction": label,
            "confidence": float(probs[pred_id]),
            "probabilities": {self.config.id2label[i]: float(prob) for i, prob in enumerate(probs)},
        }


def predict_text(text: str, config: ProjectConfig | None = None) -> dict[str, object]:
    return MentalHealthPredictor(config=config).predict(text)


if __name__ == "__main__":
    sample = "I feel exhausted and hopeless, and I do not want to talk to anyone."
    print(predict_text(sample))

