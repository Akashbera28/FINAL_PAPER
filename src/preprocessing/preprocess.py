from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocessing.text_cleaner import clean_text
from src.utils.config import ProjectConfig, load_config
from src.utils.io import save_dataframe, save_json
from src.utils.logger import get_logger


def load_raw_dataset(config: ProjectConfig) -> pd.DataFrame:
    raw_path = config.resolve(config.raw_data_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found: {raw_path}")
    return pd.read_csv(raw_path)


def preprocess_dataset(config: ProjectConfig | None = None) -> pd.DataFrame:
    """Clean text, handle missing values, filter target labels, and save CSV."""

    config = config or load_config()
    logger = get_logger(log_dir=config.resolve(config.outputs_dir))
    df = load_raw_dataset(config)

    if config.text_column not in df.columns or config.label_column not in df.columns:
        raise ValueError(
            f"Expected columns '{config.text_column}' and '{config.label_column}', "
            f"but found {list(df.columns)}"
        )

    before_rows = len(df)
    df = df[[config.text_column, config.label_column]].copy()
    df[config.text_column] = df[config.text_column].fillna("")
    df[config.label_column] = df[config.label_column].astype(str).str.strip()
    df = df[df[config.label_column].isin(config.labels)]

    df["clean_text"] = df[config.text_column].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text", config.label_column])
    df["label_id"] = df[config.label_column].map(config.label2id)

    clean_path = config.resolve(config.clean_data_path)
    save_dataframe(df, clean_path)
    save_json(
        {
            "labels": config.labels,
            "label2id": config.label2id,
            "id2label": {str(k): v for k, v in config.id2label.items()},
            "raw_rows": before_rows,
            "clean_rows": len(df),
            "dropped_rows": before_rows - len(df),
        },
        config.resolve("outputs/metrics/dataset_metadata.json"),
    )
    logger.info("Saved cleaned dataset to %s with %s rows", clean_path, len(df))
    return df


if __name__ == "__main__":
    preprocess_dataset()

