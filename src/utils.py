"""Shared visualization, label management, and export utilities for Streamlit."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud


def save_custom_labels(meta_path: str | Path, new_labels: dict[str, str]) -> None:
    """Persist updated custom topic labels into a model's metadata JSON."""
    path = Path(meta_path)
    with open(path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    metadata["custom_labels"] = new_labels
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def plot_score_bar(
    scores_dict: dict[str, float],
    labels_map: dict[str, str],
    title: str,
    x_label: str = "Skor",
    highlight_topic: str | None = None,
) -> go.Figure:
    """Create a horizontal Plotly bar chart of topic probabilities or similarities."""
    rows = []
    for tid, score in scores_dict.items():
        lbl = labels_map.get(str(tid), f"Topik {tid}")
        rows.append(
            {
                "Topik": f"T{tid}: {lbl}",
                "Skor": round(float(score), 4),
                "Status": "Terpilih" if str(tid) == str(highlight_topic) else "Lainnya",
            }
        )
    df_plot = pd.DataFrame(rows).sort_values("Skor", ascending=True)
    fig = px.bar(
        df_plot,
        x="Skor",
        y="Topik",
        orientation="h",
        color="Status",
        color_discrete_map={"Terpilih": "#2563EB", "Lainnya": "#CBD5E1"},
        text="Skor",
        title=title,
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(
        showlegend=False,
        xaxis_title=x_label,
        yaxis_title="",
        height=max(240, 55 * len(rows) + 80),
        margin=dict(l=10, r=40, t=45, b=20),
    )
    return fig


def plot_lda_intertopic_map(metadata: dict[str, Any]) -> go.Figure | None:
    """Interactive 2D PCA intertopic distance map for LDA."""
    pca_coords = metadata.get("pca_coords", {})
    if len(pca_coords) < 2:
        return None
    labels = metadata.get("custom_labels", {})
    counts = metadata.get("topic_counts", {})
    topics_meta = metadata.get("topics", {})

    rows = []
    for tid, coords in pca_coords.items():
        top5 = ", ".join(item["word"] for item in topics_meta.get(str(tid), [])[:5])
        rows.append(
            {
                "Topic": f"T{tid}",
                "Label": labels.get(str(tid), f"Topik {tid}"),
                "PC1": coords[0],
                "PC2": coords[1],
                "Dokumen": max(10, int(counts.get(str(tid), 50))),
                "Top Words": top5,
            }
        )
    df_map = pd.DataFrame(rows)
    fig = px.scatter(
        df_map,
        x="PC1",
        y="PC2",
        size="Dokumen",
        color="Label",
        text="Topic",
        hover_data={"Top Words": True, "Dokumen": True, "PC1": ":.3f", "PC2": ":.3f"},
        title="LDA Intertopic Distance Map (PCA 2D)",
        size_max=55,
    )
    fig.update_traces(textposition="middle center", textfont=dict(color="white", size=12))
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def generate_wordcloud_image(words_with_scores: list[dict[str, Any]]):
    """Return a PIL Image WordCloud from a list of {'word': ..., 'score': ...}."""
    freqs = {item["word"]: max(float(item["score"]), 1e-6) for item in words_with_scores if item.get("word")}
    if not freqs:
        return None
    wc = WordCloud(width=700, height=450, background_color="white", colormap="viridis")
    return wc.generate_from_frequencies(freqs).to_image()


def plot_batch_distribution(series: pd.Series, title: str) -> go.Figure:
    """Bar chart of document counts per predicted topic for batch results."""
    counts = series.value_counts().reset_index()
    counts.columns = ["Topik", "Jumlah Dokumen"]
    fig = px.bar(
        counts,
        x="Jumlah Dokumen",
        y="Topik",
        orientation="h",
        text="Jumlah Dokumen",
        title=title,
        color_discrete_sequence=["#2563EB"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        yaxis=dict(categoryorder="total ascending"),
        height=max(260, 48 * len(counts) + 80),
        margin=dict(l=10, r=40, t=45, b=20),
    )
    return fig


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to downloadable .xlsx bytes."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Hasil_Kategorisasi")
    return buffer.getvalue()


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to UTF-8-SIG .csv bytes (Excel-friendly)."""
    return df.to_csv(index=False).encode("utf-8-sig")
