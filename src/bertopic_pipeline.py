"""BERTopic Topic Modeling pipeline: training, evaluation, persistence, and inference.

Supports two inference modes:
1. Trained BERTopic model saved with safetensors + topic embeddings.
2. Report Reference Clusters loaded directly from the official best Excel top-words
   in folder-topic-modeling, classified via SentenceTransformer cosine similarity.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer

from src.lda_pipeline import compute_coherence_cv, compute_topic_diversity
from src.preprocessing import preprocess_for_scenario, sanitize_pii

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

DEFAULT_REFERENCE_BERTOPIC_LABELS = {
    "0": "Toko, Pengunjung Berhijab & Halal",
    "1": "Parkir & Akses Kawasan Tunjungan",
    "2": "Street Photography & Spot Foto",
    "3": "Car Free Day (CFD) Tunjungan",
    "4": "Belanja Aksesoris & Explore Tunjungan",
    "5": "Komunitas Lari & Olahraga",
}


def load_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def _cosine_similarities(doc_embeddings: np.ndarray, topic_embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix of shape (n_docs, n_topics)."""
    doc_norm = doc_embeddings / (np.linalg.norm(doc_embeddings, axis=1, keepdims=True) + 1e-12)
    topic_norm = topic_embeddings / (np.linalg.norm(topic_embeddings, axis=1, keepdims=True) + 1e-12)
    return np.matmul(doc_norm, topic_norm.T)


def train_bertopic(
    docs: list[str],
    nr_topics: int | None = 7,
    min_topic_size: int = 5,
    topn_words: int = 20,
    scenario: str = "lemmatization",
    embedder: SentenceTransformer | None = None,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    custom_labels: dict[str, str] | None = None,
    compute_coherence: bool = True,
) -> dict[str, Any]:
    """Train BERTopic with deterministic UMAP and compute evaluation metrics."""
    from bertopic import BERTopic
    from umap import UMAP

    clean_docs = [sanitize_pii(str(d)) for d in docs]
    clean_docs = [d for d in clean_docs if d]
    if len(clean_docs) < max(10, min_topic_size * 2):
        raise ValueError(
            f"Jumlah dokumen valid ({len(clean_docs)}) terlalu sedikit untuk BERTopic (min_topic_size={min_topic_size})."
        )

    if embedder is None:
        embedder = load_embedder(embedding_model_name)

    embeddings = embedder.encode(clean_docs, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    n_neighbors = min(15, max(2, len(clean_docs) - 1))
    n_components = min(5, max(2, len(clean_docs) - 2))
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )

    vectorizer_model = CountVectorizer(token_pattern=r"(?u)\b[a-z]{2,}\b")
    topic_model = BERTopic(
        umap_model=umap_model,
        vectorizer_model=vectorizer_model,
        min_topic_size=min_topic_size,
        nr_topics=nr_topics,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(clean_docs, embeddings)

    outlier_ratio = sum(1 for t in topics if t == -1) / len(topics)
    topic_info = topic_model.get_topic_info()
    non_outlier_ids = sorted(int(t) for t in topic_info["Topic"].tolist() if int(t) != -1)

    topics_dict: dict[int, list[tuple[str, float]]] = {}
    topic_counts: dict[str, int] = {}
    topic_embeddings_list: list[np.ndarray] = []

    for tid in non_outlier_ids:
        words_scores = topic_model.get_topic(tid) or []
        topics_dict[tid] = [(str(w), float(s)) for w, s in words_scores[:topn_words]]
        mask = np.array([t == tid for t in topics], dtype=bool)
        topic_counts[str(tid)] = int(np.sum(mask))
        # Compute centroid embedding for each non-outlier topic for fast cosine inference
        if np.any(mask):
            centroid = embeddings[mask].mean(axis=0)
        else:
            top_text = " ".join(w for w, _ in topics_dict[tid][:15])
            centroid = np.asarray(embedder.encode([top_text], show_progress_bar=False)[0], dtype=np.float32)
        topic_embeddings_list.append(centroid)

    topic_embeddings = (
        np.vstack(topic_embeddings_list).astype(np.float32)
        if topic_embeddings_list
        else np.zeros((0, embeddings.shape[1]), dtype=np.float32)
    )

    tokenized_docs = [d.split() for d in clean_docs]
    coherence = compute_coherence_cv(topics_dict, tokenized_docs, topn=topn_words) if compute_coherence else None
    diversity = compute_topic_diversity(topics_dict, topn=topn_words)

    labels = {}
    for tid in non_outlier_ids:
        key = str(tid)
        if custom_labels and key in custom_labels:
            labels[key] = custom_labels[key]
        else:
            top3 = ", ".join(w for w, _ in topics_dict[tid][:3])
            labels[key] = f"Topik {tid}: {top3}"

    metadata = {
        "model_type": "BERTopic",
        "scenario": scenario,
        "nr_topics": nr_topics,
        "min_topic_size": int(min_topic_size),
        "topn_words": int(topn_words),
        "embedding_model": embedding_model_name,
        "num_docs": len(clean_docs),
        "num_topics": len(non_outlier_ids),
        "topic_ids": non_outlier_ids,
        "outlier_ratio": float(outlier_ratio),
        "coherence": coherence,
        "diversity": float(diversity),
        "topic_counts": topic_counts,
        "topics": {
            str(tid): [{"word": w, "score": s} for w, s in words]
            for tid, words in topics_dict.items()
        },
        "custom_labels": labels,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    return {
        "model": topic_model,
        "topic_embeddings": topic_embeddings,
        "metadata": metadata,
    }


def save_bertopic_bundle(bundle: dict[str, Any], save_dir: str | os.PathLike = "models/bertopic") -> Path:
    """Persist BERTopic model (safetensors without raw c-TF-IDF vocab), centroid embeddings, and metadata.json."""
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "bertopic_model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    embedding_model_name = bundle["metadata"].get("embedding_model", DEFAULT_EMBEDDING_MODEL)
    bundle["model"].save(
        str(model_dir),
        serialization="safetensors",
        save_ctfidf=False,
        save_embedding_model=embedding_model_name,
    )
    np.save(out / "topic_embeddings.npy", bundle["topic_embeddings"])
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(bundle["metadata"], f, ensure_ascii=False, indent=2)
    return out


def build_reference_bertopic_bundle(
    top_words_excel_path: str | os.PathLike,
    embedder: SentenceTransformer | None = None,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    scenario: str = "lemmatization",
    coherence: float | None = 0.5671,
    diversity: float | None = 0.7000,
    outlier_ratio: float | None = 0.2662,
    save_dir: str | os.PathLike = "models/bertopic",
) -> dict[str, Any]:
    """Build and save a lightweight reference-topic bundle from the official report Excel."""
    df = pd.read_excel(top_words_excel_path)
    if embedder is None:
        embedder = load_embedder(embedding_model_name)

    topic_ids: list[int] = []
    topics_meta: dict[str, list[dict[str, Any]]] = {}
    topic_texts: list[str] = []
    labels: dict[str, str] = {}

    for _, row in df.iterrows():
        tid = int(row["Topic_ID"])
        if tid == -1:
            continue
        raw_words = [w.strip() for w in str(row["Top_Words"]).split(",") if w.strip()]
        topic_ids.append(tid)
        # Descending synthetic weights for wordcloud visualization
        topics_meta[str(tid)] = [
            {"word": w, "score": float(len(raw_words) - i) / max(1, len(raw_words))}
            for i, w in enumerate(raw_words)
        ]
        topic_texts.append(" ".join(raw_words))
        labels[str(tid)] = DEFAULT_REFERENCE_BERTOPIC_LABELS.get(
            str(tid), f"Topik {tid}: {', '.join(raw_words[:3])}"
        )

    ref_embeddings = np.asarray(embedder.encode(topic_texts, show_progress_bar=False), dtype=np.float32)

    ref_metadata = {
        "model_type": "BERTopic-Reference",
        "source_file": Path(top_words_excel_path).name,
        "scenario": scenario,
        "embedding_model": embedding_model_name,
        "num_topics": len(topic_ids),
        "topic_ids": topic_ids,
        "coherence": coherence,
        "diversity": diversity,
        "outlier_ratio": outlier_ratio,
        "topics": topics_meta,
        "custom_labels": labels,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "reference_embeddings.npy", ref_embeddings)
    with open(out / "reference_metadata.json", "w", encoding="utf-8") as f:
        json.dump(ref_metadata, f, ensure_ascii=False, indent=2)

    return {
        "topic_embeddings": ref_embeddings,
        "metadata": ref_metadata,
    }


def load_bertopic_bundle(
    save_dir: str | os.PathLike = "models/bertopic",
    load_full_model: bool = True,
    embedder: SentenceTransformer | None = None,
) -> dict[str, Any] | None:
    """Load saved BERTopic bundle (trained model + optional reference bundle)."""
    path = Path(save_dir)
    meta_file = path / "metadata.json"
    emb_file = path / "topic_embeddings.npy"
    model_dir = path / "bertopic_model"

    if not (meta_file.exists() and emb_file.exists()):
        return None

    with open(meta_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    topic_embeddings = np.load(emb_file)
    topic_model = None
    if load_full_model and model_dir.exists():
        try:
            from bertopic import BERTopic

            topic_model = BERTopic.load(str(model_dir), embedding_model=embedder)
        except Exception:
            # Fallback smoothly to centroid cosine-similarity inference
            topic_model = None

    return {
        "model": topic_model,
        "topic_embeddings": topic_embeddings,
        "metadata": metadata,
    }


def load_reference_bertopic_bundle(save_dir: str | os.PathLike = "models/bertopic") -> dict[str, Any] | None:
    """Load official report reference BERTopic topics and embeddings if present."""
    path = Path(save_dir)
    meta_file = path / "reference_metadata.json"
    emb_file = path / "reference_embeddings.npy"
    if not (meta_file.exists() and emb_file.exists()):
        return None
    with open(meta_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return {
        "model": None,
        "topic_embeddings": np.load(emb_file),
        "metadata": metadata,
    }


def predict_bertopic(
    texts: list[str],
    bundle: dict[str, Any],
    embedder: SentenceTransformer,
    already_preprocessed: bool = False,
) -> list[dict[str, Any]]:
    """Predict BERTopic cluster and cosine similarity scores for new texts."""
    metadata: dict[str, Any] = bundle["metadata"]
    scenario: str = metadata["scenario"]
    topic_ids: list[int] = [int(t) for t in metadata.get("topic_ids", [])]
    topic_embeddings: np.ndarray = bundle["topic_embeddings"]
    labels: dict[str, str] = metadata.get("custom_labels", {})
    topics_meta: dict[str, list[dict[str, Any]]] = metadata.get("topics", {})
    topic_model = bundle.get("model")

    processed = (
        [" ".join(str(t).strip().lower().split()) for t in texts]
        if already_preprocessed
        else [preprocess_for_scenario(t, scenario=scenario) for t in texts]
    )

    if not topic_ids or topic_embeddings.shape[0] == 0:
        return [
            {
                "processed_text": p,
                "topic_id": -1,
                "topic_label": "Belum Ada Topik Non-Outlier",
                "confidence": 0.0,
                "similarities": {},
                "top_words": [],
                "is_outlier": True,
                "nearest_topic_id": -1,
                "nearest_topic_label": "-",
            }
            for p in processed
        ]

    non_empty_indices = [i for i, p in enumerate(processed) if p]
    doc_embeddings = np.zeros((len(processed), topic_embeddings.shape[1]), dtype=np.float32)
    if non_empty_indices:
        enc = embedder.encode([processed[i] for i in non_empty_indices], show_progress_bar=False)
        doc_embeddings[non_empty_indices] = np.asarray(enc, dtype=np.float32)

    sim_matrix = _cosine_similarities(doc_embeddings, topic_embeddings)

    # Also run native BERTopic.transform when a full model is loaded
    native_topics: list[int | None] = [None] * len(processed)
    if topic_model is not None and non_empty_indices:
        try:
            sub_docs = [processed[i] for i in non_empty_indices]
            sub_emb = doc_embeddings[non_empty_indices]
            pred_t, _ = topic_model.transform(sub_docs, sub_emb)
            for idx_pos, t_val in zip(non_empty_indices, pred_t):
                native_topics[idx_pos] = int(t_val)
        except Exception:
            # Fallback smoothly to cosine similarity
            pass

    results: list[dict[str, Any]] = []
    for i, proc_text in enumerate(processed):
        if not proc_text:
            results.append(
                {
                    "processed_text": proc_text,
                    "topic_id": -1,
                    "topic_label": "Teks Kosong Setelah Preprocessing",
                    "confidence": 0.0,
                    "similarities": {str(tid): 0.0 for tid in topic_ids},
                    "top_words": [],
                    "is_outlier": True,
                    "nearest_topic_id": -1,
                    "nearest_topic_label": "-",
                }
            )
            continue

        sims = sim_matrix[i]
        sim_dict = {str(tid): float(sims[j]) for j, tid in enumerate(topic_ids)}
        best_j = int(np.argmax(sims))
        nearest_tid = topic_ids[best_j]
        nearest_sim = float(sims[best_j])

        native_tid = native_topics[i]
        if native_tid is not None and native_tid in topic_ids:
            chosen_tid = native_tid
            is_outlier = False
            confidence = float(sim_dict[str(chosen_tid)])
        elif native_tid == -1:
            chosen_tid = -1
            is_outlier = True
            confidence = nearest_sim
        else:
            # Reference mode or safetensors cosine mode
            chosen_tid = nearest_tid
            is_outlier = False
            confidence = nearest_sim

        display_tid = nearest_tid if is_outlier else chosen_tid
        display_key = str(display_tid)
        top_words = [item["word"] for item in topics_meta.get(display_key, [])[:10]]
        chosen_label = (
            f"Outlier (-1) → Terdekat: {labels.get(display_key, f'Topik {display_tid}')}"
            if is_outlier
            else labels.get(display_key, f"Topik {display_tid}")
        )

        results.append(
            {
                "processed_text": proc_text,
                "topic_id": chosen_tid,
                "topic_label": chosen_label,
                "confidence": confidence,
                "similarities": sim_dict,
                "top_words": top_words,
                "is_outlier": is_outlier,
                "nearest_topic_id": nearest_tid,
                "nearest_topic_label": labels.get(str(nearest_tid), f"Topik {nearest_tid}"),
            }
        )

    return results
