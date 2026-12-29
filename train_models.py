"""Offline training script to build and persist BOTH versions of LDA & BERTopic models
and lightweight research summary assets (100% PII-sanitized, save_ctfidf=False):

- Versi 2 (Sesudah Prompt Hijab & Halal): models/lda/ & models/bertopic/
- Versi 1 (Sebelum Prompt Hijab & Halal / agusbelumhalal): models/v1_belum_halal/lda/ & models/v1_belum_halal/bertopic/

Run locally before launching Streamlit or pushing to GitHub:
    python train_models.py          # train both versions
    python train_models.py --v1     # train only Versi 1 (agusbelumhalal)
    python train_models.py --v2     # train only Versi 2 (dengan prompt halal)
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd

from src.bertopic_pipeline import (
    DEFAULT_EMBEDDING_MODEL,
    build_reference_bertopic_bundle,
    load_embedder,
    save_bertopic_bundle,
    train_bertopic,
)
from src.lda_pipeline import save_lda_bundle, train_lda
from src.preprocessing import preprocess_batch


def find_folder(name: str) -> Path:
    candidates = [
        Path("folder-khusus-gitignore") / name,
        Path(name),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Folder '{name}' tidak ditemukan di root maupun di 'folder-khusus-gitignore/'."
    )


def copy_v2_research_summaries(src_root: Path, assets_dir: Path) -> None:
    """Copy lightweight evaluation summaries for Versi 2 (Sesudah Prompt Halal)."""
    assets_dir.mkdir(parents=True, exist_ok=True)

    lda_files = [
        src_root / "lda_skenario_results" / "coherence_scores_wide.csv",
        src_root / "lda_skenario_results" / "diversity_scores_wide.csv",
        src_root / "lda_skenario_results" / "coherence_scores_best_per_k.csv",
    ]
    for f in lda_files:
        if f.exists():
            shutil.copy2(f, assets_dir / f"lda_{f.name}")

    bertopic_summaries = [
        (
            "document_no_stopwords",
            src_root
            / "bertopic_skenario_results"
            / "scenario_document_no_stopwords"
            / "bertopic_summary_scenario_1.xlsx",
        ),
        (
            "stemming",
            src_root
            / "bertopic_skenario_results"
            / "scenario_stemming"
            / "bertopic_summary_scenario_2.xlsx",
        ),
        (
            "lemmatization",
            src_root
            / "bertopic_skenario_results"
            / "scenario_lemmatization"
            / "bertopic_summary_scenario_3.xlsx",
        ),
    ]
    combined_rows = []
    for scen_name, f in bertopic_summaries:
        if f.exists():
            df_s = pd.read_excel(f)
            df_s["scenario"] = scen_name
            combined_rows.append(df_s)
    if combined_rows:
        df_all_bt = pd.concat(combined_rows, ignore_index=True)
        df_all_bt.to_csv(assets_dir / "bertopic_all_scenarios_summary.csv", index=False)


def copy_v1_research_summaries(v1_root: Path, assets_dir: Path) -> None:
    """Copy lightweight evaluation summaries for Versi 1 (Sebelum Prompt Halal)."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    lda_wide = v1_root / "lda_skenario_results" / "coherence_scores_wide.csv"
    if lda_wide.exists():
        shutil.copy2(lda_wide, assets_dir / "v1_lda_coherence_scores_wide.csv")

    bt_log = v1_root / "bertopic_skenario_results" / "cell output bertopic.txt"
    if bt_log.exists():
        txt = bt_log.read_text(encoding="utf-8", errors="ignore")
        rows = []
        cur_scen = None
        cur_k = None
        for line in txt.splitlines():
            m_s = re.search(r"Starting analysis for Scenario ID:\s*\d+\s*\(([^)]+)\)", line)
            if m_s:
                cur_scen = m_s.group(1).strip()
            m_k = re.search(r"Running BERTopic with (\d+) topics", line)
            if m_k:
                cur_k = int(m_k.group(1))
            m_c = re.search(
                r"Coherence \(c_v\): ([0-9.]+) \| Topic diversity: ([0-9.]+) \| Outlier ratio: ([0-9.]+)%",
                line,
            )
            if m_c and cur_scen and cur_k is not None:
                rows.append(
                    {
                        "scenario": cur_scen,
                        "num_topics_k": cur_k,
                        "coherence": float(m_c.group(1)),
                        "diversity": float(m_c.group(2)),
                        "outlier_ratio": float(m_c.group(3)) / 100.0,
                    }
                )
        if rows:
            pd.DataFrame(rows).to_csv(assets_dir / "v1_bertopic_all_scenarios_summary.csv", index=False)


def train_v2(embedder) -> None:
    """Train Versi 2 (Sesudah Prompt Hijab & Halal) from folder-topic-modeling."""
    src_root = find_folder("folder-topic-modeling")
    dataset_path = src_root / "setelah_preprocessing_lemmatization.xlsx"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset V2 tidak ditemukan: {dataset_path}")

    print(f"\n=== VERSI 2 (Sesudah Prompt Hijab & Halal) ===")
    print(f"[V2 1/3] Membaca dataset: {dataset_path}")
    df = pd.read_excel(dataset_path)
    print(f"         Total baris: {len(df)}")

    print("[V2 2/3] Melatih LDA terbaik (document_no_stopwords, k=3, min_df=5, max_df=0.4)...")
    lda_docs = df["document_no_stopwords"].fillna("").astype(str).tolist()
    lda_bundle = train_lda(
        lda_docs,
        k=3,
        min_df=5,
        max_df=0.4,
        topn_words=20,
        scenario="document_no_stopwords",
        compute_coherence=True,
    )
    save_lda_bundle(lda_bundle, "models/lda")
    m = lda_bundle["metadata"]
    print(f"         LDA V2 tersimpan | Coherence={m['coherence']:.4f} | Diversity={m['diversity']:.4f}")

    print("[V2 3/3] Melatih BERTopic terbaik (lemmatization, nr_topics=7)...")
    bt_docs = df["lemmatization"].fillna("").astype(str).tolist()
    bt_bundle = train_bertopic(
        bt_docs,
        nr_topics=7,
        min_topic_size=5,
        topn_words=20,
        scenario="lemmatization",
        embedder=embedder,
        embedding_model_name=DEFAULT_EMBEDDING_MODEL,
        compute_coherence=True,
    )
    save_bertopic_bundle(bt_bundle, "models/bertopic")
    bm = bt_bundle["metadata"]
    print(
        f"         BERTopic V2 tersimpan | Topics={bm['num_topics']} | "
        f"Coherence={bm['coherence']:.4f} | Diversity={bm['diversity']:.4f}"
    )

    ref_excel = (
        src_root
        / "topic modeling terbaik per skenario"
        / "bertopic"
        / "skenario stopwords removal+lemmatization"
        / "nr_topics_7"
        / "bertopic_top_words_scenario_3_topics_7.xlsx"
    )
    if ref_excel.exists():
        ref_bundle = build_reference_bertopic_bundle(
            ref_excel,
            embedder=embedder,
            embedding_model_name=DEFAULT_EMBEDDING_MODEL,
            scenario="lemmatization",
            coherence=0.5671,
            diversity=0.7000,
            outlier_ratio=0.2662,
            save_dir="models/bertopic",
        )
        print(f"         Referensi BERTopic V2 tersimpan ({ref_bundle['metadata']['num_topics']} topik resmi).")

    copy_v2_research_summaries(src_root, Path("assets/research_results"))


def train_v1(embedder) -> None:
    """Train Versi 1 (Sebelum Prompt Hijab & Halal) from agusbelumhalal/hasil_caption_img_fixed.csv."""
    v1_root = find_folder("agusbelumhalal")
    caption_csv = v1_root / "folder-image-auto-captioning" / "hasil_caption_img_fixed.csv"
    if not caption_csv.exists():
        raise FileNotFoundError(f"Dataset V1 tidak ditemukan: {caption_csv}")

    print(f"\n=== VERSI 1 (Sebelum Prompt Hijab & Halal / agusbelumhalal) ===")
    print(f"[V1 1/3] Membaca dataset caption mentah: {caption_csv}")
    df_v1 = pd.read_csv(caption_csv)
    raw_captions = df_v1["caption"].fillna("").astype(str).tolist()
    print(f"         Total baris: {len(raw_captions)}")

    print("[V1 2/3] Preprocessing & melatih LDA Versi 1 (document_no_stopwords, k=3, min_df=3, max_df=0.5)...")
    docs_no_stop = preprocess_batch(raw_captions, scenario="document_no_stopwords")
    lda_bundle = train_lda(
        docs_no_stop,
        k=3,
        min_df=3,
        max_df=0.5,
        topn_words=20,
        scenario="document_no_stopwords",
        compute_coherence=True,
    )
    save_lda_bundle(lda_bundle, "models/v1_belum_halal/lda")
    m = lda_bundle["metadata"]
    print(f"         LDA V1 tersimpan | Coherence={m['coherence']:.4f} | Diversity={m['diversity']:.4f}")

    print("[V1 3/3] Preprocessing & melatih BERTopic Versi 1 (lemmatization, nr_topics=7, min_topic_size=5)...")
    docs_lemma = preprocess_batch(raw_captions, scenario="lemmatization")
    bt_bundle = train_bertopic(
        docs_lemma,
        nr_topics=7,
        min_topic_size=5,
        topn_words=20,
        scenario="lemmatization",
        embedder=embedder,
        embedding_model_name=DEFAULT_EMBEDDING_MODEL,
        compute_coherence=True,
    )
    save_bertopic_bundle(bt_bundle, "models/v1_belum_halal/bertopic")
    bm = bt_bundle["metadata"]
    print(
        f"         BERTopic V1 tersimpan | Topics={bm['num_topics']} | "
        f"Coherence={bm['coherence']:.4f} | Diversity={bm['diversity']:.4f}"
    )

    # Also build reference BERTopic clusters from agusbelumhalal's best notebook run (Scenario 3, nr_topics=10)
    ref_csvs = list(
        (v1_root / "bertopic_skenario_results" / "scenario_lemmatization" / "nr_topics_10").glob("*.csv")
    )
    if ref_csvs:
        tmp_xlsx = Path("folder-khusus-gitignore/_tmp_v1_ref.xlsx")
        pd.read_csv(ref_csvs[0]).to_excel(tmp_xlsx, index=False)
        try:
            ref_bundle = build_reference_bertopic_bundle(
                tmp_xlsx,
                embedder=embedder,
                embedding_model_name=DEFAULT_EMBEDDING_MODEL,
                scenario="lemmatization",
                coherence=0.5298,
                diversity=0.6556,
                outlier_ratio=0.3889,
                save_dir="models/v1_belum_halal/bertopic",
            )
            # Clean default labels so they reflect V1's actual 9 topics rather than V2's halal labels
            v1_ref_meta_path = Path("models/v1_belum_halal/bertopic/reference_metadata.json")
            import json

            meta_ref = json.loads(v1_ref_meta_path.read_text(encoding="utf-8"))
            meta_ref["custom_labels"] = {
                tid: f"Topik {tid}: {', '.join(item['word'] for item in words[:3])}"
                for tid, words in meta_ref["topics"].items()
            }
            v1_ref_meta_path.write_text(json.dumps(meta_ref, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"         Referensi BERTopic V1 tersimpan ({ref_bundle['metadata']['num_topics']} topik resmi).")
        finally:
            if tmp_xlsx.exists():
                tmp_xlsx.unlink()

    copy_v1_research_summaries(v1_root, Path("assets/research_results"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LDA & BERTopic models (V1 & V2).")
    parser.add_argument("--v1", action="store_true", help="Train only Versi 1 (agusbelumhalal)")
    parser.add_argument("--v2", action="store_true", help="Train only Versi 2 (dengan prompt halal)")
    args = parser.parse_args()

    run_v1 = args.v1 or (not args.v1 and not args.v2)
    run_v2 = args.v2 or (not args.v1 and not args.v2)

    print(f"Memuat embedder {DEFAULT_EMBEDDING_MODEL}...")
    embedder = load_embedder(DEFAULT_EMBEDDING_MODEL)

    if run_v2:
        train_v2(embedder)
    if run_v1:
        train_v1(embedder)

    print("\nSelesai! Semua model siap digunakan oleh Streamlit (streamlit run app.py).")


if __name__ == "__main__":
    main()
