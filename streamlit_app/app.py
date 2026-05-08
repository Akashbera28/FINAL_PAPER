from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.emotional_analysis import analyze_emotion, explanation_sentence
from src.explainability.lime_explainer import LimeMentalHealthExplainer
from src.explainability.shap_explainer import ShapMentalHealthExplainer
from src.training.inference import MentalHealthPredictor
from src.utils.config import load_config


st.set_page_config(
    page_title="Mental Health XAI Detector",
    page_icon="",
    layout="wide",
)


@st.cache_resource
def load_predictor():
    config = load_config()
    return config, MentalHealthPredictor(config)


@st.cache_resource
def load_lime(_predictor):
    config = load_config()
    return LimeMentalHealthExplainer(config, predictor=_predictor)


@st.cache_resource
def load_shap(_predictor):
    config = load_config()
    return ShapMentalHealthExplainer(config, predictor=_predictor)


st.title("Explainable Mental Health Detection")
st.caption("Transformer-based multi-class text classification with LIME, SHAP, and transparent emotional cues.")

with st.sidebar:
    st.header("Model")
    st.write("Default model: `bert-base-uncased`")
    st.write("Switch to RoBERTa by setting `MODEL_NAME=roberta-base` before training.")
    st.warning("Research prototype only. Do not use this app for diagnosis or crisis response.")

text = st.text_area(
    "Enter text",
    height=170,
    placeholder="Example: I feel lonely and overwhelmed, and I cannot sleep at night.",
)

run = st.button("Analyze Text", type="primary")

if run:
    if not text.strip():
        st.error("Please enter text before analyzing.")
        st.stop()

    try:
        config, predictor = load_predictor()
    except Exception as exc:
        st.error("No trained model found. Run `python main.py train` first.")
        st.exception(exc)
        st.stop()

    prediction = predictor.predict(text)
    emotion = analyze_emotion(text)

    col1, col2, col3 = st.columns(3)
    col1.metric("Prediction", prediction["prediction"])
    col2.metric("Confidence", f"{prediction['confidence']:.2%}")
    col3.metric("Tone", emotion["tone"])

    st.subheader("Class Probabilities")
    st.bar_chart(prediction["probabilities"])

    st.subheader("Important Keywords")
    with st.spinner("Generating LIME explanation..."):
        lime = load_lime(predictor).explain(text, output_name="streamlit_lime")
    important_words = lime["important_words"][:10]
    st.write(", ".join(important_words) if important_words else "No dominant keywords detected.")
    st.info(explanation_sentence(prediction["prediction"], important_words, emotion["tone"]))

    st.subheader("LIME Explanation")
    st.image(lime["plot_path"], use_container_width=True)
    with open(lime["html_path"], "r", encoding="utf-8") as file:
        st.components.v1.html(file.read(), height=500, scrolling=True)

    with st.expander("Generate SHAP explanation"):
        st.write("SHAP can take longer because it perturbs token spans around the input text.")
        if st.button("Run SHAP"):
            with st.spinner("Generating SHAP explanation..."):
                shap_result = load_shap(predictor).explain(text, output_name="streamlit_shap")
            st.image(shap_result["plot_path"], use_container_width=True)

    st.subheader("Emotional Analysis")
    st.json(emotion)

