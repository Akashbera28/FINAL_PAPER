from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_LABELS = ["Depression", "Anxiety", "Stress", "Bipolar", "Suicidal", "Normal"]


@dataclass
class ProjectConfig:
    """Central configuration object used by every pipeline stage."""

    project_name: str = "Explainable AI-Based Mental Health Detection System Using Transformer Models"
    model_name: str = "bert-base-uncased"
    text_column: str = "statement"
    label_column: str = "status"
    raw_data_path: str = "dataset/Combined Data.csv"
    clean_data_path: str = "dataset/cleaned_mental_health.csv"
    model_dir: str = "models/best_model"
    outputs_dir: str = "outputs"
    max_length: int = 128
    test_size: float = 0.15
    validation_size: float = 0.15
    random_state: int = 42
    num_train_epochs: int = 3
    learning_rate: float = 2e-5
    train_batch_size: int = 16
    eval_batch_size: int = 32
    weight_decay: float = 0.01
    early_stopping_patience: int = 2
    labels: list[str] = field(default_factory=lambda: DEFAULT_LABELS.copy())
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @property
    def label2id(self) -> dict[str, int]:
        return {label: idx for idx, label in enumerate(self.labels)}

    @property
    def id2label(self) -> dict[int, str]:
        return {idx: label for label, idx in self.label2id.items()}

    def resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.root_dir / path

    def ensure_directories(self) -> None:
        for rel in [
            "dataset",
            "models",
            "outputs/plots",
            "outputs/metrics",
            "outputs/shap",
            "outputs/lime",
        ]:
            self.resolve(rel).mkdir(parents=True, exist_ok=True)


def load_config(config_path: str | Path | None = None, **overrides: Any) -> ProjectConfig:
    """Load JSON config and apply environment/CLI overrides.

    The model can be switched to RoBERTa with:
    `MODEL_NAME=roberta-base python main.py train`
    """

    root_dir = Path(__file__).resolve().parents[2]
    config_path = Path(config_path) if config_path else root_dir / "config.json"
    data: dict[str, Any] = {}
    if config_path.exists():
        data = json.loads(config_path.read_text(encoding="utf-8"))

    env_model_name = os.getenv("MODEL_NAME")
    if env_model_name:
        data["model_name"] = env_model_name

    data.update({key: value for key, value in overrides.items() if value is not None})
    config = ProjectConfig(**data)
    config.root_dir = root_dir
    config.ensure_directories()
    return config

