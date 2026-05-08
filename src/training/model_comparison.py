from __future__ import annotations

import pandas as pd

from src.utils.config import load_config
from src.utils.io import save_json


def build_model_comparison_template() -> pd.DataFrame:
    """Create a comparison table researchers can fill after multiple runs."""

    rows = [
        {"model": "bert-base-uncased", "accuracy": None, "precision": None, "recall": None, "f1": None, "notes": ""},
        {"model": "roberta-base", "accuracy": None, "precision": None, "recall": None, "f1": None, "notes": ""},
    ]
    return pd.DataFrame(rows)


def export_model_comparison_template() -> str:
    config = load_config()
    path = config.resolve("outputs/metrics/model_comparison_template.csv")
    df = build_model_comparison_template()
    df.to_csv(path, index=False)
    save_json({"message": "Fill this table with metrics from repeated BERT/RoBERTa runs."}, config.resolve("outputs/metrics/model_comparison_notes.json"))
    return str(path)


if __name__ == "__main__":
    print(export_model_comparison_template())

