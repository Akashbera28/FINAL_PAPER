# Explainable AI-Based Mental Health Detection System Using Transformer Models

## Abstract

This project investigates transformer-based NLP models for multi-class mental health text classification and combines predictive modeling with explainability methods to improve interpretability.

## 1. Introduction

Online text often contains linguistic markers associated with emotional distress, stress, anxiety, depression, suicidal ideation, bipolar-related expression, or normal communication. Automated systems can assist large-scale research screening, but model predictions must remain interpretable and ethically bounded.

## 2. Problem Statement

Given a user-generated text sample, classify it into one of six classes:

- Depression
- Anxiety
- Stress
- Bipolar
- Suicidal
- Normal

The system must also explain which words contributed most to the prediction.

## 3. Methodology

### Data Preparation

The preprocessing pipeline lowercases text, removes URLs, emojis, punctuation, special characters, stopwords, missing values, duplicates, and unsupported labels.

### Model

The default architecture is `bert-base-uncased` fine-tuned through HuggingFace Transformers. The same pipeline supports `roberta-base` through the `model_name` config field or the `MODEL_NAME` environment variable.

### Evaluation

The evaluation stage reports accuracy, weighted precision, weighted recall, weighted F1-score, per-class scores, and confusion matrix.

### Explainability

LIME is used for local perturbation-based word explanations. SHAP is used for token-level additive explanations with transformer token masking.

## 4. Reproducibility

All experiment settings are stored in `config.json`. Random seeds are set for Python, NumPy, and PyTorch. Artifacts are written to deterministic output directories.

## 5. Ethical Note

This software is intended for research and educational use. It is not a clinical diagnostic tool, crisis detector, or substitute for professional mental health care.

## 6. Expected Artifacts

- Cleaned dataset
- EDA plots
- Trained BERT/RoBERTa model
- Evaluation metrics
- Confusion matrix
- SHAP and LIME explanations
- Streamlit demo app

