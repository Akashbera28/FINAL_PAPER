from __future__ import annotations

import re
import string
from dataclasses import dataclass

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


@dataclass
class CleaningOptions:
    lowercase: bool = True
    remove_urls: bool = True
    remove_emojis: bool = True
    remove_punctuation: bool = True
    remove_special_characters: bool = True
    remove_stopwords: bool = True


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
SPECIAL_PATTERN = re.compile(r"[^a-zA-Z0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def simple_tokenize(text: str) -> list[str]:
    """Tokenize with a lightweight regex tokenizer for preprocessing and EDA."""

    return re.findall(r"\b\w+\b", text)


def clean_text(text: object, options: CleaningOptions | None = None) -> str:
    """Clean a free-text sample while preserving core semantic words."""

    options = options or CleaningOptions()
    text = "" if text is None else str(text)

    if options.lowercase:
        text = text.lower()
    if options.remove_urls:
        text = URL_PATTERN.sub(" ", text)
    if options.remove_emojis:
        text = EMOJI_PATTERN.sub(" ", text)
    if options.remove_punctuation:
        text = text.translate(str.maketrans("", "", string.punctuation))
    if options.remove_special_characters:
        text = SPECIAL_PATTERN.sub(" ", text)

    tokens = simple_tokenize(text)
    if options.remove_stopwords:
        tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]

    return WHITESPACE_PATTERN.sub(" ", " ".join(tokens)).strip()

