from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.config import load_config
from src.utils.io import load_json


def export_summary_markdown() -> str:
    """Export a compact Markdown result summary for reports and papers."""

    config = load_config()
    report_path = config.resolve("outputs/metrics/classification_report.json")
    stats_path = config.resolve("outputs/metrics/dataset_statistics.json")
    report = load_json(report_path) if report_path.exists() else {}
    stats = load_json(stats_path) if stats_path.exists() else {}

    lines = [
        "# Experimental Result Summary",
        "",
        f"- Model: `{config.model_name}`",
        f"- Dataset rows: `{stats.get('rows', 'not generated')}`",
        f"- Weighted F1: `{report.get('weighted avg', {}).get('f1-score', 'not evaluated')}`",
        f"- Accuracy: `{report.get('accuracy', 'not evaluated')}`",
        "",
        "Artifacts are saved under `outputs/plots`, `outputs/metrics`, `outputs/shap`, and `outputs/lime`.",
    ]
    path = config.resolve("outputs/metrics/result_summary.md")
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


if __name__ == "__main__":
    print(export_summary_markdown())

