# Explainable AI-Based Mental Health Detection System Using Transformer Models

Production-ready research codebase for multi-class mental health text classification using BERT/RoBERTa, PyTorch, HuggingFace Transformers, SHAP, LIME, and Streamlit.

## Classes

- Depression
- Anxiety
- Stress
- Bipolar
- Suicidal
- Normal

## Project Structure

```text
Mental_Health_XAI_Project/
├── dataset/
├── notebooks/
├── src/
│   ├── preprocessing/
│   ├── training/
│   ├── evaluation/
│   ├── explainability/
│   ├── utils/
│   └── api/
├── models/
├── outputs/
│   ├── plots/
│   ├── metrics/
│   ├── shap/
│   └── lime/
├── streamlit_app/
├── research_paper/
├── config.json
├── requirements.txt
├── README.md
└── main.py
```

## Setup

```bash
cd Mental_Health_XAI_Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

The local dataset is already copied to:

```text
dataset/Combined Data.csv
```

Default columns:

- Text: `statement`
- Label: `status`

## Pipeline Commands

Run preprocessing:

```bash
python main.py preprocess
```

Generate EDA:

```bash
python main.py eda
```

Train BERT:

```bash
python main.py train
```

Train RoBERTa instead:

```bash
python main.py train --model-name roberta-base
```

Evaluate:

```bash
python main.py evaluate
```

Predict:

```bash
python main.py predict --text "I feel lonely and overwhelmed every night."
```

Explain with LIME and SHAP:

```bash
python main.py explain --text "I feel lonely and overwhelmed every night."
```

Run the full pipeline:

```bash
python main.py all
```

## Streamlit App

```bash
streamlit run streamlit_app/app.py
```

The app shows prediction, confidence, class probabilities, important keywords, emotional analysis, and LIME/SHAP explanations.

## Google Colab

Open `notebooks/Colab_Training_Notebook.ipynb`. It installs dependencies, mounts Google Drive, loads the dataset, trains the transformer model on GPU, and exports model weights.

## Outputs

- EDA plots: `outputs/plots/`
- Metrics: `outputs/metrics/`
- SHAP explanations: `outputs/shap/`
- LIME explanations: `outputs/lime/`
- Trained model: `models/best_model/`

## Research Notes

This project is built for reproducible experimentation:

- Central `config.json`
- Stratified train/validation/test split
- HuggingFace Trainer API
- Early stopping
- Model checkpointing
- Reusable inference API
- SHAP and LIME explainability modules
- Dataset statistics and model comparison helpers

## Ethical Notice

This project is for research and education only. It does not provide clinical diagnosis, crisis support, or medical advice.

