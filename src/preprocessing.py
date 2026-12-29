"""Text preprocessing utilities replicating the exact pipeline from
riset_topic_modeling_tunjungan_romansa.ipynb.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

SCENARIO_OPTIONS = {
    "document_no_stopwords": "Skenario 1: Stopwords Removal (ID + EN)",
    "stemming": "Skenario 2: Stopwords + Stemming (Sastrawi + Porter)",
    "lemmatization": "Skenario 3: Stopwords + Lemmatization (Sastrawi + WordNet)",
}

SCENARIO_ID_TO_NAME = {
    1: "document_no_stopwords",
    2: "stemming",
    3: "lemmatization",
}


def _ensure_nltk_resource(resource_path: str, download_name: str) -> None:
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(download_name, quiet=True)


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    """Return combined Indonesian and English stopwords set."""
    _ensure_nltk_resource("corpora/stopwords", "stopwords")
    stop_id = set(stopwords.words("indonesian"))
    stop_en = set(stopwords.words("english"))
    return stop_id.union(stop_en)


@lru_cache(maxsize=1)
def get_indonesian_stemmer():
    """Return cached Sastrawi stemmer."""
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=1)
def get_english_stemmer() -> PorterStemmer:
    """Return cached NLTK PorterStemmer."""
    return PorterStemmer()


@lru_cache(maxsize=1)
def get_english_lemmatizer() -> WordNetLemmatizer:
    """Return cached NLTK WordNetLemmatizer."""
    _ensure_nltk_resource("corpora/wordnet", "wordnet")
    _ensure_nltk_resource("corpora/omw-1.4", "omw-1.4")
    return WordNetLemmatizer()


_PHONE_RE = re.compile(r"\b(?:\+?62|628|08)\d{7,13}\b")
_MENTION_RE = re.compile(r"@[a-z0-9_.]+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b")


def sanitize_pii(text: str) -> str:
    """Strip emails, URLs, @mentions, phone numbers, and digit-containing tokens."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    s = text.lower()
    s = _EMAIL_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _MENTION_RE.sub(" ", s)
    s = _PHONE_RE.sub(" ", s)
    # Keep only alphabetic words of length >= 2 (drops numeric IDs & username tokens with digits)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    tokens = [w for w in s.split() if w.isalpha() and len(w) >= 2]
    return " ".join(tokens)


def clean_text(text: str) -> str:
    """Lowercase, remove PII (phone numbers, mentions, URLs, numeric tokens), collapse whitespace."""
    return sanitize_pii(text)


def combine_raw_fields(*fields: str | None) -> str:
    """Combine multiple text fields (e.g., caption, comment, transcript) into one clean string."""
    parts = [str(f).strip() for f in fields if f is not None and str(f).strip() and str(f).strip().lower() != "nan"]
    return clean_text(" ".join(parts))


def remove_stopwords(text: str) -> str:
    """Remove Indonesian and English stopwords from cleaned text."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    stop_words = get_stopwords()
    return " ".join(w for w in cleaned.split() if w not in stop_words)


def stem_text_combined(text: str) -> str:
    """Stem Indonesian words with Sastrawi; fallback to PorterStemmer if unchanged."""
    no_stop = remove_stopwords(text)
    if not no_stop:
        return ""
    id_stemmer = get_indonesian_stemmer()
    en_stemmer = get_english_stemmer()
    stemmed = []
    for word in no_stop.split():
        temp = id_stemmer.stem(word)
        if temp == word:
            stemmed.append(en_stemmer.stem(word))
        else:
            stemmed.append(temp)
    return " ".join(stemmed)


def lemmatize_text_combined(text: str) -> str:
    """Lemmatize Indonesian words via Sastrawi stemmer; fallback to WordNetLemmatizer if unchanged."""
    no_stop = remove_stopwords(text)
    if not no_stop:
        return ""
    id_stemmer = get_indonesian_stemmer()
    en_lemmatizer = get_english_lemmatizer()
    lemmatized = []
    for word in no_stop.split():
        temp = id_stemmer.stem(word)
        if temp == word:
            lemmatized.append(en_lemmatizer.lemmatize(word))
        else:
            lemmatized.append(temp)
    return " ".join(lemmatized)


def preprocess_for_scenario(text: str, scenario: str = "document_no_stopwords") -> str:
    """Preprocess raw text according to the specified notebook scenario."""
    if scenario == "document_no_stopwords":
        return remove_stopwords(text)
    if scenario == "stemming":
        return stem_text_combined(text)
    if scenario == "lemmatization":
        return lemmatize_text_combined(text)
    raise ValueError(f"Unknown preprocessing scenario: {scenario}")


def preprocess_batch(texts: Iterable[str], scenario: str = "document_no_stopwords") -> list[str]:
    """Preprocess a list/iterable of texts for the specified scenario."""
    return [preprocess_for_scenario(t, scenario=scenario) for t in texts]
