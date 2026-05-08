from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src.preprocessing.preprocess import preprocess_dataset
from src.preprocessing.text_cleaner import simple_tokenize
from src.utils.config import ProjectConfig, load_config
from src.utils.io import save_json
from src.utils.logger import get_logger

POSITIVE_WORDS = {"hope", "better", "calm", "happy", "good", "safe", "support", "love", "relief"}
NEGATIVE_WORDS = {"sad", "alone", "lonely", "hopeless", "panic", "anxious", "stress", "die", "kill", "empty"}


def _save_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def _sentiment_score(text: str) -> int:
    tokens = set(simple_tokenize(text.lower()))
    return len(tokens & POSITIVE_WORDS) - len(tokens & NEGATIVE_WORDS)


def generate_eda(config: ProjectConfig | None = None) -> dict[str, object]:
    """Generate research EDA plots and dataset statistics."""

    config = config or load_config()
    logger = get_logger(log_dir=config.resolve(config.outputs_dir))
    clean_path = config.resolve(config.clean_data_path)
    df = pd.read_csv(clean_path) if clean_path.exists() else preprocess_dataset(config)
    plot_dir = config.resolve("outputs/plots")

    class_counts = df[config.label_column].value_counts().reindex(config.labels, fill_value=0)
    class_counts.plot(kind="bar", color="#4C78A8")
    plt.title("Class Distribution")
    plt.xlabel("Mental Health Class")
    plt.ylabel("Samples")
    plt.xticks(rotation=30, ha="right")
    _save_plot(plot_dir / "class_distribution.png")

    df["text_length"] = df["clean_text"].str.split().apply(len)
    df["text_length"].plot(kind="hist", bins=40, color="#72B7B2")
    plt.title("Text Length Distribution")
    plt.xlabel("Token Count")
    _save_plot(plot_dir / "text_length_distribution.png")

    all_tokens = [token for text in df["clean_text"].astype(str) for token in simple_tokenize(text)]
    top_words = Counter(all_tokens).most_common(25)
    words, counts = zip(*top_words) if top_words else ([], [])
    plt.figure(figsize=(10, 6))
    plt.barh(list(words)[::-1], list(counts)[::-1], color="#F58518")
    plt.title("Top Word Frequencies")
    plt.xlabel("Frequency")
    _save_plot(plot_dir / "word_frequency.png")

    try:
        from wordcloud import WordCloud

        cloud = WordCloud(width=1000, height=500, background_color="white").generate(" ".join(all_tokens))
        plt.figure(figsize=(12, 6))
        plt.imshow(cloud, interpolation="bilinear")
        plt.axis("off")
        plt.title("Word Cloud")
        _save_plot(plot_dir / "word_cloud.png")
    except Exception as exc:
        logger.warning("Using fallback word cloud because wordcloud is unavailable: %s", exc)
        plt.figure(figsize=(12, 6))
        plt.axis("off")
        max_count = max(counts) if counts else 1
        x_positions = [0.08, 0.28, 0.48, 0.68, 0.84]
        y_positions = [0.85, 0.68, 0.52, 0.36, 0.2]
        for idx, (word, count) in enumerate(top_words[:25]):
            size = 12 + 32 * (count / max_count)
            plt.text(
                x_positions[idx % len(x_positions)],
                y_positions[(idx // len(x_positions)) % len(y_positions)],
                word,
                fontsize=size,
                color=["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"][idx % 5],
                ha="center",
                va="center",
                transform=plt.gca().transAxes,
            )
        plt.title("Word Cloud")
        _save_plot(plot_dir / "word_cloud.png")

    df["lexicon_sentiment"] = df["clean_text"].apply(_sentiment_score)
    sentiment_by_class = df.groupby(config.label_column)["lexicon_sentiment"].mean().reindex(config.labels)
    sentiment_by_class.plot(kind="bar", color="#54A24B")
    plt.title("Average Lexicon Sentiment by Class")
    plt.ylabel("Positive minus Negative Word Hits")
    plt.xticks(rotation=30, ha="right")
    _save_plot(plot_dir / "sentiment_by_class.png")

    vectorizer = CountVectorizer(max_features=5000)
    vectorizer.fit(df["clean_text"].astype(str))
    stats = {
        "rows": int(len(df)),
        "classes": class_counts.to_dict(),
        "mean_text_length": float(df["text_length"].mean()),
        "median_text_length": float(df["text_length"].median()),
        "vocabulary_size_estimate": int(len(vectorizer.vocabulary_)),
        "plots_dir": str(plot_dir),
    }
    save_json(stats, config.resolve("outputs/metrics/dataset_statistics.json"))
    logger.info("Saved EDA plots to %s", plot_dir)
    return stats


if __name__ == "__main__":
    generate_eda()
