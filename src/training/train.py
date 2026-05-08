from __future__ import annotations

import inspect

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.evaluation.metrics import compute_metrics
from src.preprocessing.preprocess import preprocess_dataset
from src.training.dataset import MentalHealthTextDataset
from src.utils.config import ProjectConfig, load_config
from src.utils.io import save_json
from src.utils.logger import get_logger
from src.utils.reproducibility import set_seed


def create_splits(df: pd.DataFrame, config: ProjectConfig):
    """Create stratified train/validation/test splits."""

    train_df, temp_df = train_test_split(
        df,
        test_size=config.validation_size + config.test_size,
        stratify=df["label_id"],
        random_state=config.random_state,
    )
    relative_test_size = config.test_size / (config.validation_size + config.test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df["label_id"],
        random_state=config.random_state,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def train_model(config: ProjectConfig | None = None) -> Trainer:
    """Fine-tune BERT/RoBERTa for multi-class mental health classification."""

    config = config or load_config()
    set_seed(config.random_state)
    logger = get_logger(log_dir=config.resolve(config.outputs_dir))

    clean_path = config.resolve(config.clean_data_path)
    df = pd.read_csv(clean_path) if clean_path.exists() else preprocess_dataset(config)
    train_df, val_df, test_df = create_splits(df, config)
    test_df.to_csv(config.resolve("dataset/test_split.csv"), index=False)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(config.labels),
        id2label=config.id2label,
        label2id=config.label2id,
    )

    train_dataset = MentalHealthTextDataset(
        train_df["clean_text"].tolist(),
        train_df["label_id"].astype(int).tolist(),
        tokenizer,
        config.max_length,
    )
    val_dataset = MentalHealthTextDataset(
        val_df["clean_text"].tolist(),
        val_df["label_id"].astype(int).tolist(),
        tokenizer,
        config.max_length,
    )

    training_kwargs = {
        "output_dir": str(config.resolve("models/checkpoints")),
        "save_strategy": "epoch",
        "learning_rate": config.learning_rate,
        "per_device_train_batch_size": config.train_batch_size,
        "per_device_eval_batch_size": config.eval_batch_size,
        "num_train_epochs": config.num_train_epochs,
        "weight_decay": config.weight_decay,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "logging_dir": str(config.resolve("outputs/logs")),
        "logging_steps": 50,
        "report_to": "none",
        "fp16": torch.cuda.is_available(),
        "seed": config.random_state,
    }
    evaluation_arg = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters else "evaluation_strategy"
    training_kwargs[evaluation_arg] = "epoch"
    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience)],
    )
    logger.info("Starting training with model=%s", config.model_name)
    trainer.train()

    model_dir = config.resolve(config.model_dir)
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    save_json(
        {
            "model_name": config.model_name,
            "labels": config.labels,
            "label2id": config.label2id,
            "id2label": {str(k): v for k, v in config.id2label.items()},
            "max_length": config.max_length,
        },
        model_dir / "project_config.json",
    )
    logger.info("Saved trained model to %s", model_dir)
    return trainer


if __name__ == "__main__":
    train_model()
