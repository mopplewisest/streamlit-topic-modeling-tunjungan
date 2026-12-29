"""Automated tests for preprocessing, LDA, and BERTopic pipelines."""

from __future__ import annotations

import pandas as pd
import pytest

from src.bertopic_pipeline import (
    build_reference_bertopic_bundle,
    load_bertopic_bundle,
    load_embedder,
    load_reference_bertopic_bundle,
    predict_bertopic,
    save_bertopic_bundle,
    train_bertopic,
)
from src.lda_pipeline import load_lda_bundle, predict_lda, save_lda_bundle, train_lda
from src.preprocessing import (
    clean_text,
    combine_raw_fields,
    lemmatize_text_combined,
    preprocess_for_scenario,
    remove_stopwords,
    stem_text_combined,
)


SYNTHETIC_DOCS = [
    "kopi enak banget cafe tunjungan surabaya nongkrong malam minggu seru",
    "makan kuliner enak cafe tunjungan surabaya tempat nyaman harga terjangkau",
    "nongkrong ngopi malam minggu jalan tunjungan surabaya makanan enak banget",
    "kafe estetik kopi susu enak tunjungan surabaya wajib dicoba kuliner",
    "kuliner malam jalan tunjungan surabaya makanan enak minuman segar seru",
    "info titik parkir mobil motor jalan tunjungan surabaya penuh sore hari",
    "parkir resmi jalan tunjungan surabaya macet malam minggu area parkir",
    "lokasi parkir dekat tunjungan surabaya tarif parkir motor mobil resmi",
    "cari tempat parkir susah jalan tunjungan surabaya pas malam minggu",
    "titik parkir cfd jalan tunjungan surabaya minggu pagi ramai warga",
    "olahraga lari pagi cfd jalan tunjungan surabaya komunitas runner sehat",
    "car free day cfd surabaya jalan tunjungan lari pagi lima km seru",
    "komunitas lari runner pagi jalan tunjungan surabaya olahraga bersama cfd",
    "jalan sehat olahraga lari cfd tunjungan surabaya minggu pagi ramai",
    "event lari pagi cfd jalan tunjungan surabaya peserta olahraga semangat",
    "foto street photography bangunan heritage jalan tunjungan surabaya estetik",
    "perempuan pakai hijab foto depan toko heritage tunjungan surabaya cantik",
    "spot foto instagramable lampu malam bangunan lama jalan tunjungan surabaya",
    "street photography hijab fashion depan toko jalan tunjungan surabaya keren",
    "hunting foto sore bangunan klasik toko jalan tunjungan surabaya bagus",
]


def test_preprocessing_scenarios():
    raw = "Halo @user_123!! Hubungi 081234567890 atau 628987654321 email test@example.com https://tunjungan.id berjalan-jalan di Tunjungan Surabaya, drinking coffee & running!"
    cleaned = clean_text(raw)
    assert "tunjungan" in cleaned
    assert "!" not in cleaned
    assert "081234567890" not in cleaned
    assert "628987654321" not in cleaned
    assert "user" not in cleaned
    assert "example" not in cleaned
    assert all(w.isalpha() and len(w) >= 2 for w in cleaned.split())

    no_stop = remove_stopwords(raw)
    assert "saya" not in no_stop.split()
    assert "tunjungan" in no_stop.split()

    stemmed = stem_text_combined(raw)
    assert "jalan" in stemmed.split()

    lemmatized = lemmatize_text_combined(raw)
    assert "jalan" in lemmatized.split()

    assert preprocess_for_scenario(raw, "document_no_stopwords") == no_stop
    assert combine_raw_fields("Halo", None, "Surabaya!") == "halo surabaya"


def test_lda_train_save_load_predict(tmp_path):
    bundle = train_lda(
        SYNTHETIC_DOCS,
        k=3,
        min_df=2,
        max_df=0.8,
        topn_words=10,
        scenario="document_no_stopwords",
        compute_coherence=False,
    )
    save_dir = tmp_path / "lda"
    save_lda_bundle(bundle, save_dir)

    loaded = load_lda_bundle(save_dir)
    assert loaded is not None
    assert loaded["metadata"]["k"] == 3

    preds = predict_lda(
        ["kopi enak di cafe tunjungan", ""],
        loaded,
    )
    assert len(preds) == 2
    assert preds[0]["is_oov"] is False
    assert 0 <= preds[0]["topic_id"] < 3
    assert preds[0]["confidence"] > 0
    assert preds[1]["is_oov"] is True
    assert preds[1]["topic_id"] == -1


def test_bertopic_train_save_load_predict_and_reference(tmp_path):
    embedder = load_embedder()
    bundle = train_bertopic(
        SYNTHETIC_DOCS,
        nr_topics=3,
        min_topic_size=3,
        topn_words=10,
        scenario="lemmatization",
        embedder=embedder,
        compute_coherence=False,
    )
    save_dir = tmp_path / "bertopic"
    save_bertopic_bundle(bundle, save_dir)

    loaded = load_bertopic_bundle(save_dir, load_full_model=True, embedder=embedder)
    assert loaded is not None

    preds = predict_bertopic(["lari pagi cfd tunjungan surabaya", ""], loaded, embedder=embedder)
    assert len(preds) == 2
    assert preds[0]["nearest_topic_id"] != -1 or loaded["metadata"]["num_topics"] == 0
    assert preds[1]["topic_id"] == -1

    # Test reference cluster mode
    ref_xlsx = tmp_path / "ref_topics.xlsx"
    pd.DataFrame(
        [
            {"Topic_ID": 0, "Top_Words": "kopi, cafe, makan, kuliner, tunjungan"},
            {"Topic_ID": 1, "Top_Words": "parkir, mobil, motor, macet, tunjungan"},
            {"Topic_ID": 2, "Top_Words": "lari, cfd, olahraga, runner, pagi"},
        ]
    ).to_excel(ref_xlsx, index=False)

    build_reference_bertopic_bundle(ref_xlsx, embedder=embedder, save_dir=save_dir)
    ref_loaded = load_reference_bertopic_bundle(save_dir)
    assert ref_loaded is not None
    ref_preds = predict_bertopic(["lari pagi olahraga cfd"], ref_loaded, embedder=embedder)
    assert ref_preds[0]["topic_id"] == 2
    assert ref_preds[0]["confidence"] > 0.2
