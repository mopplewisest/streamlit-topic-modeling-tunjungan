"""LDA Topic Modeling pipeline: training, evaluation, persistence, and inference."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.feature_extraction.text import CountVectorizer

from src.preprocessing import preprocess_for_scenario, sanitize_pii

def _infer_default_lda_label(tid: int, words_scores: list[tuple[str, float]]) -> str:
    """Assign a human-readable default label based on characteristic topic keywords."""
    top_words = {w for w, _ in words_scores[:15]}
    if {"parkir", "cfd"} & top_words:
        return "Parkir, CFD & Diskusi Warga Suroboyo"
    if {"hijab", "halal", "perempuan"} & top_words:
        return "Visual Toko, Hijab & Logo Halal"
    if {"enak", "makan", "banget"} & top_words:
        return "Kuliner, Ulasan & Pengalaman Pengunjung"
    top3 = ", ".join(w for w, _ in words_scores[:3])
    return f"Topik {tid}: {top3}"


def compute_topic_diversity(topics_dict: dict[int, list[tuple[str, float]]], topn: int = 20) -> float:
    """Proportion of unique words across top-N words of all topics."""
    all_words: list[str] = []
    for words in topics_dict.values():
        all_words.extend([w for w, _ in words[:topn]])
    return len(set(all_words)) / len(all_words) if all_words else 0.0


def compute_coherence_cv(
    topics_dict: dict[int, list[tuple[str, float]]],
    tokenized_docs: list[list[str]],
    topn: int = 20,
) -> float | None:
    """Compute Gensim c_v coherence if gensim is installed; otherwise return None."""
    try:
        from gensim import corpora
        from gensim.models import CoherenceModel
    except ImportError:
        return None

    topics_list = [[w for w, _ in words[:topn]] for words in topics_dict.values() if words]
    if not topics_list or not tokenized_docs:
        return None
    dictionary = corpora.Dictionary(tokenized_docs)
    cm = CoherenceModel(
        topics=topics_list,
        texts=tokenized_docs,
        dictionary=dictionary,
        coherence="c_v",
        processes=1,
    )
    return float(cm.get_coherence())


def train_lda(
    docs: list[str],
    k: int = 3,
    min_df: int | float = 5,
    max_df: float = 0.4,
    topn_words: int = 20,
    scenario: str = "document_no_stopwords",
    custom_labels: dict[str, str] | None = None,
    compute_coherence: bool = True,
) -> dict[str, Any]:
    """Fit sklearn CountVectorizer + LatentDirichletAllocation and compute metrics."""
    clean_docs = [sanitize_pii(str(d)) for d in docs]
    clean_docs = [d for d in clean_docs if d]
    if len(clean_docs) < max(2, k):
        raise ValueError(f"Jumlah dokumen valid ({len(clean_docs)}) terlalu sedikit untuk k={k}.")

    vectorizer = CountVectorizer(
        min_df=min_df,
        max_df=max_df,
        token_pattern=r"(?u)\b[a-z]{2,}\b",
    )
    X = vectorizer.fit_transform(clean_docs)
    if X.shape[1] < 5:
        raise ValueError(
            f"Jumlah fitur kosakata ({X.shape[1]}) terlalu sedikit. Coba turunkan min_df atau naikkan max_df."
        )

    lda = LatentDirichletAllocation(
        n_components=k,
        random_state=42,
        learning_method="batch",
        max_iter=20,
        n_jobs=1,
    )
    doc_topic_dist = lda.fit_transform(X)

    feature_names = vectorizer.get_feature_names_out()
    topics_dict: dict[int, list[tuple[str, float]]] = {}
    for idx, topic_weights in enumerate(lda.components_):
        top_idx = topic_weights.argsort()[-topn_words:][::-1]
        topics_dict[idx] = [(str(feature_names[i]), float(topic_weights[i])) for i in top_idx]

    tokenized_docs = [d.split() for d in clean_docs]
    coherence = compute_coherence_cv(topics_dict, tokenized_docs, topn=topn_words) if compute_coherence else None
    diversity = compute_topic_diversity(topics_dict, topn=topn_words)

    # Document count per dominant topic
    dominant_topics = np.argmax(doc_topic_dist, axis=1)
    topic_counts = {str(i): int(np.sum(dominant_topics == i)) for i in range(k)}

    # PCA 2D coordinates for intertopic distance map
    pca_coords: dict[str, list[float]] = {}
    if k >= 2:
        topic_word_dist = lda.components_ / lda.components_.sum(axis=1)[:, np.newaxis]
        n_comp = min(2, topic_word_dist.shape[0], topic_word_dist.shape[1])
        coords = PCA(n_components=n_comp, random_state=42).fit_transform(topic_word_dist)
        for i in range(k):
            x_val = float(coords[i, 0])
            y_val = float(coords[i, 1]) if n_comp == 2 else 0.0
            pca_coords[str(i)] = [x_val, y_val]

    labels = {}
    for i in range(k):
        key = str(i)
        if custom_labels and key in custom_labels:
            labels[key] = custom_labels[key]
        else:
            labels[key] = _infer_default_lda_label(i, topics_dict[i])

    metadata = {
        "model_type": "LDA",
        "scenario": scenario,
        "k": int(k),
        "min_df": min_df,
        "max_df": max_df,
        "topn_words": int(topn_words),
        "num_docs": len(clean_docs),
        "vocab_size": int(X.shape[1]),
        "coherence": coherence,
        "diversity": float(diversity),
        "topic_counts": topic_counts,
        "topics": {
            str(tid): [{"word": w, "score": s} for w, s in words]
            for tid, words in topics_dict.items()
        },
        "custom_labels": labels,
        "pca_coords": pca_coords,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    return {
        "model": lda,
        "vectorizer": vectorizer,
        "metadata": metadata,
    }


def save_lda_bundle(bundle: dict[str, Any], save_dir: str | os.PathLike = "models/lda") -> Path:
    """Persist LDA model, CountVectorizer, and metadata.json to disk."""
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle["model"], out / "lda_model.joblib", compress=3)
    joblib.dump(bundle["vectorizer"], out / "vectorizer.joblib", compress=3)
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(bundle["metadata"], f, ensure_ascii=False, indent=2)
    return out


def load_lda_bundle(save_dir: str | os.PathLike = "models/lda") -> dict[str, Any] | None:
    """Load saved LDA bundle if present; otherwise return None."""
    path = Path(save_dir)
    model_file = path / "lda_model.joblib"
    vec_file = path / "vectorizer.joblib"
    meta_file = path / "metadata.json"
    if not (model_file.exists() and vec_file.exists() and meta_file.exists()):
        return None
    with open(meta_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return {
        "model": joblib.load(model_file),
        "vectorizer": joblib.load(vec_file),
        "metadata": metadata,
    }


def predict_lda(
    texts: list[str],
    bundle: dict[str, Any],
    already_preprocessed: bool = False,
) -> list[dict[str, Any]]:
    """Predict topic assignments and probability distributions for new texts."""
    lda: LatentDirichletAllocation = bundle["model"]
    vectorizer: CountVectorizer = bundle["vectorizer"]
    metadata: dict[str, Any] = bundle["metadata"]
    scenario: str = metadata["scenario"]
    labels: dict[str, str] = metadata.get("custom_labels", {})
    topics_meta: dict[str, list[dict[str, Any]]] = metadata.get("topics", {})
    k: int = int(metadata["k"])

    processed = (
        [" ".join(str(t).strip().lower().split()) for t in texts]
        if already_preprocessed
        else [preprocess_for_scenario(t, scenario=scenario) for t in texts]
    )

    X_new = vectorizer.transform(processed)
    row_sums = np.asarray(X_new.sum(axis=1)).ravel()
    probs_matrix = lda.transform(X_new)

    results: list[dict[str, Any]] = []
    for idx, proc_text in enumerate(processed):
        matched_tokens = int(row_sums[idx])
        if not proc_text or matched_tokens == 0:
            results.append(
                {
                    "processed_text": proc_text,
                    "topic_id": -1,
                    "topic_label": "Tidak Terklasifikasi (Kosakata Tidak Cocok / Kosong)",
                    "confidence": 0.0,
                    "probabilities": {str(i): 0.0 for i in range(k)},
                    "top_words": [],
                    "matched_tokens": matched_tokens,
                    "is_oov": True,
                }
            )
            continue

        probs = probs_matrix[idx]
        best_tid = int(np.argmax(probs))
        best_key = str(best_tid)
        top_words = [item["word"] for item in topics_meta.get(best_key, [])[:10]]
        results.append(
            {
                "processed_text": proc_text,
                "topic_id": best_tid,
                "topic_label": labels.get(best_key, f"Topik {best_tid}"),
                "confidence": float(probs[best_tid]),
                "probabilities": {str(i): float(probs[i]) for i in range(k)},
                "top_words": top_words,
                "matched_tokens": matched_tokens,
                "is_oov": False,
            }
        )
    return results
