from __future__ import annotations

from src.preprocessing.text_cleaner import simple_tokenize

NEGATIVE_EMOTION_WORDS = {
    "alone",
    "lonely",
    "hopeless",
    "worthless",
    "panic",
    "fear",
    "tired",
    "empty",
    "sad",
    "angry",
    "stress",
    "overwhelmed",
}
SUPPORTIVE_WORDS = {"hope", "help", "support", "therapy", "friend", "family", "safe", "better", "calm"}
RISK_WORDS = {"suicide", "suicidal", "kill", "die", "death", "selfharm", "self", "harm"}


def analyze_emotion(text: str) -> dict[str, object]:
    """Lightweight lexicon analysis used as a transparent companion signal."""

    tokens = simple_tokenize(text.lower())
    token_set = set(tokens)
    negative_hits = sorted(token_set & NEGATIVE_EMOTION_WORDS)
    supportive_hits = sorted(token_set & SUPPORTIVE_WORDS)
    risk_hits = sorted(token_set & RISK_WORDS)
    tone_score = len(supportive_hits) - len(negative_hits) - (2 * len(risk_hits))

    if risk_hits:
        tone = "high-risk language detected"
    elif tone_score < -1:
        tone = "negative emotional tone"
    elif tone_score > 0:
        tone = "supportive or hopeful tone"
    else:
        tone = "neutral or mixed emotional tone"

    return {
        "tone": tone,
        "tone_score": tone_score,
        "negative_keywords": negative_hits,
        "supportive_keywords": supportive_hits,
        "risk_keywords": risk_hits,
    }


def explanation_sentence(prediction: str, important_words: list[str], tone: str) -> str:
    words = ", ".join(important_words[:5]) if important_words else "the overall text pattern"
    return f"Prediction made due to important terms such as {words} and a {tone}."

