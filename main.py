from __future__ import annotations

import argparse

from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mental Health Transformer XAI Pipeline")
    parser.add_argument(
        "command",
        choices=["preprocess", "eda", "train", "evaluate", "predict", "explain", "compare-template", "export-summary", "all"],
    )
    parser.add_argument("--text", type=str, default="I feel lonely and overwhelmed every night.")
    parser.add_argument("--model-name", type=str, default=None, help="Example: roberta-base")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(model_name=args.model_name)

    if args.command in {"preprocess", "all"}:
        from src.preprocessing.preprocess import preprocess_dataset

        preprocess_dataset(config)
    if args.command in {"eda", "all"}:
        from src.preprocessing.eda import generate_eda

        generate_eda(config)
    if args.command in {"train", "all"}:
        from src.training.train import train_model

        train_model(config)
    if args.command in {"evaluate", "all"}:
        from src.evaluation.evaluate import evaluate_model

        evaluate_model(config)
    if args.command == "predict":
        from src.explainability.emotional_analysis import analyze_emotion
        from src.training.inference import MentalHealthPredictor

        print(MentalHealthPredictor(config).predict(args.text))
        print(analyze_emotion(args.text))
    if args.command == "explain":
        from src.explainability.emotional_analysis import analyze_emotion, explanation_sentence
        from src.explainability.lime_explainer import LimeMentalHealthExplainer
        from src.explainability.shap_explainer import ShapMentalHealthExplainer

        lime = LimeMentalHealthExplainer(config).explain(args.text)
        shap = ShapMentalHealthExplainer(config).explain(args.text)
        tone = analyze_emotion(args.text)["tone"]
        words = lime["important_words"] or shap["important_words"]
        print(explanation_sentence(lime["prediction"]["prediction"], words, tone))
    if args.command == "compare-template":
        from src.training.model_comparison import export_model_comparison_template

        print(export_model_comparison_template())
    if args.command == "export-summary":
        from src.evaluation.result_export import export_summary_markdown

        print(export_summary_markdown())


if __name__ == "__main__":
    main()
