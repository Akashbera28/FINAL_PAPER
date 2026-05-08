from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from src.preprocessing.preprocess import preprocess_dataset
from src.training.dataset import MentalHealthTextDataset
from src.training.train import create_splits
from src.utils.config import ProjectConfig, load_config
from src.utils.io import save_json
from src.utils.logger import get_logger


def evaluate_model(config: ProjectConfig | None = None) -> dict[str, object]:
    """Evaluate saved model on the held-out test set and export metrics/plots."""

    config = config or load_config()
    logger = get_logger(log_dir=config.resolve(config.outputs_dir))
    model_dir = config.resolve(config.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found. Train first: {model_dir}")

    test_path = config.resolve("dataset/test_split.csv")
    if test_path.exists():
        test_df = pd.read_csv(test_path)
    else:
        clean_path = config.resolve(config.clean_data_path)
        df = pd.read_csv(clean_path) if clean_path.exists() else preprocess_dataset(config)
        _, _, test_df = create_splits(df, config)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    dataset = MentalHealthTextDataset(
        test_df["clean_text"].astype(str).tolist(),
        test_df["label_id"].astype(int).tolist(),
        tokenizer,
        config.max_length,
    )
    trainer = Trainer(model=model)
    outputs = trainer.predict(dataset)
    y_true = test_df["label_id"].astype(int).to_numpy()
    y_pred = outputs.predictions.argmax(axis=1)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(config.labels))),
        target_names=config.labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(config.labels))))
    save_json(report, config.resolve("outputs/metrics/classification_report.json"))

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=config.labels, yticklabels=config.labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(config.resolve("outputs/plots/confusion_matrix.png"), dpi=200)
    plt.close()

    logger.info("Saved evaluation metrics and confusion matrix")
    return {"classification_report": report, "confusion_matrix": cm.tolist()}


if __name__ == "__main__":
    evaluate_model()
