"""Streamlit Web App: Topic Modeling & Kategorisasi Data Baru (LDA & BERTopic)
Riset Tunjungan Romansa Surabaya — Mendukung 2 Versi Auto-Captioning Qwen:
- Versi 1: Sebelum Prompt Hijab & Logo Halal (agusbelumhalal)
- Versi 2: Sesudah Prompt Hijab & Logo Halal (terbaru)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.bertopic_pipeline import (
    DEFAULT_EMBEDDING_MODEL,
    load_bertopic_bundle,
    load_embedder,
    load_reference_bertopic_bundle,
    predict_bertopic,
    save_bertopic_bundle,
    train_bertopic,
)
from src.lda_pipeline import load_lda_bundle, predict_lda, save_lda_bundle, train_lda
from src.preprocessing import SCENARIO_OPTIONS, combine_raw_fields, preprocess_batch
from src.scopus_page import render_scopus_directory_page
from src.utils import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    generate_wordcloud_image,
    plot_batch_distribution,
    plot_lda_intertopic_map,
    plot_score_bar,
    save_custom_labels,
)

VERSION_CONFIG = {
    "v2": {
        "label": "Versi 2: Sesudah Prompt Hijab & Halal",
        "short": "Sesudah Prompt Halal",
        "lda_dir": Path("models/lda"),
        "bt_dir": Path("models/bertopic"),
    },
    "v1": {
        "label": "Versi 1: Sebelum Prompt Hijab & Halal",
        "short": "Sebelum Prompt Halal",
        "lda_dir": Path("models/v1_belum_halal/lda"),
        "bt_dir": Path("models/v1_belum_halal/bertopic"),
    },
}
ASSETS_DIR = Path("assets/research_results")

st.set_page_config(
    page_title="Topic Modeling Tunjungan Romansa (LDA & BERTopic)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Memuat model embedding SentenceTransformer...")
def get_cached_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    return load_embedder(model_name)


@st.cache_resource(show_spinner="Memuat model LDA...")
def get_cached_lda(version_key: str):
    return load_lda_bundle(VERSION_CONFIG[version_key]["lda_dir"])


@st.cache_resource(show_spinner="Memuat model BERTopic...")
def get_cached_bertopic(version_key: str, mode: str):
    bt_dir = VERSION_CONFIG[version_key]["bt_dir"]
    if mode == "reference":
        return load_reference_bertopic_bundle(bt_dir)
    embedder = get_cached_embedder()
    return load_bertopic_bundle(bt_dir, load_full_model=True, embedder=embedder)


def clear_model_caches() -> None:
    get_cached_lda.clear()
    get_cached_bertopic.clear()


def fmt_metric(val) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.4f}"


def render_sidebar() -> tuple[str, dict | None, dict | None, str]:
    st.sidebar.title("⚙️ Pengaturan & Status Model")

    version_choice = st.sidebar.radio(
        "Versi Model (Auto-Captioning Qwen)",
        options=["v2", "v1"],
        format_func=lambda k: VERSION_CONFIG[k]["label"],
        index=0,
        help=(
            "Pilih versi model topic modeling yang ingin digunakan: "
            "Versi 2 (caption Qwen dengan prompt hijab & logo halal) atau "
            "Versi 1 (caption Qwen sebelum prompt hijab & logo halal)."
        ),
    )

    bt_dir = VERSION_CONFIG[version_choice]["bt_dir"]
    has_ref = (bt_dir / "reference_metadata.json").exists()
    has_trained_bt = (bt_dir / "metadata.json").exists()

    bt_mode_options = []
    if has_ref:
        bt_mode_options.append(("reference", "Kluster Referensi Laporan"))
    if has_trained_bt:
        bt_mode_options.append(("trained", "Model BERTopic Terlatih"))

    selected_bt_mode = "trained"
    if bt_mode_options:
        labels_only = [lbl for _, lbl in bt_mode_options]
        choice = st.sidebar.radio(
            "Mode Kluster BERTopic",
            options=labels_only,
            index=0,
            help=(
                "'Kluster Referensi Laporan' menggunakan daftar topik resmi dari hasil eksperimen notebook. "
                "'Model BERTopic Terlatih' menggunakan model BERTopic yang dilatih dari dataset."
            ),
        )
        selected_bt_mode = dict((lbl, key) for key, lbl in bt_mode_options)[choice]

    lda_bundle = get_cached_lda(version_choice)
    bt_bundle = get_cached_bertopic(version_choice, selected_bt_mode) if bt_mode_options else None

    st.sidebar.divider()
    st.sidebar.subheader(f"📌 LDA ({VERSION_CONFIG[version_choice]['short']})")
    if lda_bundle:
        m = lda_bundle["metadata"]
        st.sidebar.success(f"Aktif ({m['k']} topik)")
        st.sidebar.caption(
            f"Skenario: `{m['scenario']}`\n\n"
            f"Coherence (c_v): **{fmt_metric(m.get('coherence'))}** | "
            f"Diversity: **{fmt_metric(m.get('diversity'))}**"
        )
    else:
        st.sidebar.warning("Belum ada model LDA tersimpan.")

    st.sidebar.subheader(f"📌 BERTopic ({VERSION_CONFIG[version_choice]['short']})")
    if bt_bundle:
        m = bt_bundle["metadata"]
        st.sidebar.success(f"Aktif ({m['num_topics']} topik)")
        st.sidebar.caption(
            f"Skenario: `{m['scenario']}`\n\n"
            f"Coherence (c_v): **{fmt_metric(m.get('coherence'))}** | "
            f"Diversity: **{fmt_metric(m.get('diversity'))}**"
        )
    else:
        st.sidebar.warning("Belum ada model BERTopic tersimpan.")

    st.sidebar.divider()
    if st.sidebar.button("🔄 Muat Ulang Model", width="stretch"):
        clear_model_caches()
        st.rerun()

    return version_choice, lda_bundle, bt_bundle, selected_bt_mode


def _render_single_result_cards(raw_text: str, lda_bundle, bt_bundle, title_prefix: str = "") -> None:
    col_lda, col_bt = st.columns(2)

    with col_lda:
        st.markdown(f"### 📘 LDA {title_prefix}")
        if lda_bundle:
            lda_res = predict_lda([raw_text], lda_bundle)[0]
            if lda_res["is_oov"]:
                st.warning(lda_res["topic_label"])
            else:
                st.metric(
                    label=f"Topik Terpilih (Topic {lda_res['topic_id']})",
                    value=lda_res["topic_label"],
                    delta=f"Probabilitas: {lda_res['confidence']:.1%}",
                )
                st.markdown("**Top Words Topik:** " + ", ".join(f"`{w}`" for w in lda_res["top_words"]))
                fig_lda = plot_score_bar(
                    lda_res["probabilities"],
                    lda_bundle["metadata"].get("custom_labels", {}),
                    title=f"Distribusi Probabilitas Topik (LDA {title_prefix})",
                    x_label="Probabilitas",
                    highlight_topic=str(lda_res["topic_id"]),
                )
                st.plotly_chart(fig_lda, width="stretch")
            with st.expander(f"Lihat hasil preprocessing LDA {title_prefix}"):
                st.code(lda_res["processed_text"] or "(kosong)", language="text")
        else:
            st.info("Model LDA belum tersedia untuk versi ini.")

    with col_bt:
        st.markdown(f"### 📗 BERTopic {title_prefix}")
        if bt_bundle:
            embedder = get_cached_embedder(bt_bundle["metadata"].get("embedding_model", DEFAULT_EMBEDDING_MODEL))
            bt_res = predict_bertopic([raw_text], bt_bundle, embedder=embedder)[0]
            if bt_res["topic_id"] == -1 and bt_res["nearest_topic_id"] == -1:
                st.warning(bt_res["topic_label"])
            else:
                badge = (
                    f"Outlier (-1) → Terdekat: Topic {bt_res['nearest_topic_id']}"
                    if bt_res["is_outlier"]
                    else f"Topik Terpilih (Topic {bt_res['topic_id']})"
                )
                st.metric(
                    label=badge,
                    value=bt_res["nearest_topic_label"] if bt_res["is_outlier"] else bt_res["topic_label"],
                    delta=f"Cosine Similarity: {bt_res['confidence']:.3f}",
                )
                st.markdown("**Top Words Topik:** " + ", ".join(f"`{w}`" for w in bt_res["top_words"]))
                highlight_id = str(bt_res["nearest_topic_id"] if bt_res["is_outlier"] else bt_res["topic_id"])
                fig_bt = plot_score_bar(
                    bt_res["similarities"],
                    bt_bundle["metadata"].get("custom_labels", {}),
                    title=f"Skor Kemiripan Topik (BERTopic {title_prefix})",
                    x_label="Cosine Similarity",
                    highlight_topic=highlight_id,
                )
                st.plotly_chart(fig_bt, width="stretch")
            with st.expander(f"Lihat hasil preprocessing BERTopic {title_prefix}"):
                st.code(bt_res["processed_text"] or "(kosong)", language="text")
        else:
            st.info("Model BERTopic belum tersedia untuk versi ini.")


def render_single_prediction_tab(version_key: str, lda_bundle, bt_bundle, selected_bt_mode: str) -> None:
    st.subheader("🔍 Kategorisasi Data Baru (Teks Tunggal)")
    st.write(
        "Masukkan teks baru (caption Instagram, komentar pengunjung, atau transkrip video) "
        "untuk dikelompokkan ke kluster topik **LDA** dan **BERTopic**."
    )

    compare_both = st.checkbox(
        "⚖️ Bandingkan langsung Versi 1 (Sebelum Prompt Halal) vs Versi 2 (Sesudah Prompt Halal)",
        value=False,
    )

    input_mode = st.radio(
        "Format Input",
        ["Teks Bebas (1 Kolom)", "Multi-Field (Caption + Komentar + Deskripsi Gambar/Transkrip)"],
        horizontal=True,
    )

    sample_texts = {
        "-- Pilih contoh cepat (opsional) --": "",
        "Contoh 1: Foto Hijab & Logo Halal": "Perempuan memakai hijab berfoto di depan toko dan bangunan heritage jalan tunjungan surabaya dengan logo halal.",
        "Contoh 2: Parkir & CFD Tunjungan": "Rek info titik parkir mlaku mlaku nang tunjungan pas cfd surabaya minggu pagi penuh gak ya min?",
        "Contoh 3: Kuliner & Nongkrong": "Kopi dan makanannya enak banget kak di jalan tunjungan, tempatnya keren seru banget buat nongkrong malam minggu!",
        "Contoh 4: Komunitas Lari": "Pagi ini lari 5 km dalam 30 menit bareng komunitas runner di jalan tunjungan surabaya olahraga seru!",
    }

    if input_mode == "Teks Bebas (1 Kolom)":
        selected_sample = st.selectbox("Contoh Teks", list(sample_texts.keys()))
        raw_text = st.text_area(
            "Masukkan Teks Baru",
            value=sample_texts[selected_sample],
            height=130,
            placeholder="Ketik atau paste caption, komentar, atau ulasan pengunjung Tunjungan Surabaya...",
        )
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            f_caption = st.text_area("Caption & Komentar IG", height=110)
        with c2:
            f_img = st.text_area("Deskripsi Gambar (Opsional)", height=110)
        with c3:
            f_trans = st.text_area("Transkrip Video (Opsional)", height=110)
        raw_text = combine_raw_fields(f_caption, f_img, f_trans)

    if st.button("🚀 Kategorikan Topik", type="primary"):
        if not raw_text.strip():
            st.warning("Mohon masukkan teks terlebih dahulu.")
            return

        if compare_both:
            st.markdown("## 🅰️ Versi 1: Sebelum Prompt Hijab & Halal (`agusbelumhalal`)")
            v1_lda = get_cached_lda("v1")
            v1_bt = get_cached_bertopic("v1", selected_bt_mode)
            _render_single_result_cards(raw_text, v1_lda, v1_bt, title_prefix="(V1 Sebelum Halal)")

            st.divider()
            st.markdown("## 🅱️ Versi 2: Sesudah Prompt Hijab & Halal (Terbaru)")
            v2_lda = get_cached_lda("v2")
            v2_bt = get_cached_bertopic("v2", selected_bt_mode)
            _render_single_result_cards(raw_text, v2_lda, v2_bt, title_prefix="(V2 Sesudah Halal)")
        else:
            _render_single_result_cards(
                raw_text,
                lda_bundle,
                bt_bundle,
                title_prefix=f"({VERSION_CONFIG[version_key]['short']})",
            )


def render_batch_prediction_tab(version_key: str, lda_bundle, bt_bundle) -> None:
    st.subheader(f"📂 Kategorisasi Batch — {VERSION_CONFIG[version_key]['label']}")
    st.write("Unggah file data baru dalam format `.xlsx` atau `.csv` untuk dikategorikan sekaligus oleh LDA dan BERTopic.")

    if not lda_bundle and not bt_bundle:
        st.error("Belum ada model yang tersedia untuk versi terpilih.")
        return

    uploaded = st.file_uploader("Upload File Data Baru (.xlsx atau .csv)", type=["xlsx", "csv"], key="batch_uploader")
    if uploaded is None:
        return

    df_in = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
    st.write(f"Jumlah baris terdeteksi: **{len(df_in)}** | Kolom: `{list(df_in.columns)}`")
    st.dataframe(df_in.head(5), width="stretch")

    text_cols = st.multiselect(
        "Pilih 1 atau lebih kolom teks untuk digabungkan & diproses",
        options=list(df_in.columns),
        default=[df_in.columns[0]] if len(df_in.columns) > 0 else [],
    )
    already_prep = st.checkbox(
        "Teks pada kolom terpilih sudah dipreprocessing (lewati cleaning/stopwords/stemming)",
        value=False,
    )

    if st.button("⚡ Proses Semua Data", type="primary"):
        if not text_cols:
            st.warning("Pilih minimal 1 kolom teks.")
            return

        with st.spinner("Mengkategorikan seluruh dokumen..."):
            combined_texts = [
                " ".join(
                    str(row[c]).strip()
                    for c in text_cols
                    if pd.notna(row[c]) and str(row[c]).strip()
                )
                for _, row in df_in.iterrows()
            ]
            df_out = df_in.copy()

            if lda_bundle:
                lda_preds = predict_lda(combined_texts, lda_bundle, already_preprocessed=already_prep)
                df_out["lda_topic_id"] = [r["topic_id"] for r in lda_preds]
                df_out["lda_topic_label"] = [r["topic_label"] for r in lda_preds]
                df_out["lda_confidence"] = [round(r["confidence"], 4) for r in lda_preds]
                df_out["lda_top_words"] = [", ".join(r["top_words"][:6]) for r in lda_preds]

            if bt_bundle:
                embedder = get_cached_embedder(bt_bundle["metadata"].get("embedding_model", DEFAULT_EMBEDDING_MODEL))
                bt_preds = predict_bertopic(combined_texts, bt_bundle, embedder=embedder, already_preprocessed=already_prep)
                df_out["bertopic_topic_id"] = [r["topic_id"] for r in bt_preds]
                df_out["bertopic_topic_label"] = [r["topic_label"] for r in bt_preds]
                df_out["bertopic_similarity"] = [round(r["confidence"], 4) for r in bt_preds]
                df_out["bertopic_top_words"] = [", ".join(r["top_words"][:6]) for r in bt_preds]

        st.success(f"Selesai mengkategorikan {len(df_out)} baris data!")
        st.dataframe(df_out.head(50), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            if "lda_topic_label" in df_out.columns:
                st.plotly_chart(
                    plot_batch_distribution(df_out["lda_topic_label"], "Distribusi Kluster LDA"),
                    width="stretch",
                )
        with c2:
            if "bertopic_topic_label" in df_out.columns:
                st.plotly_chart(
                    plot_batch_distribution(df_out["bertopic_topic_label"], "Distribusi Kluster BERTopic"),
                    width="stretch",
                )

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "⬇️ Download Hasil (.xlsx)",
                data=dataframe_to_excel_bytes(df_out),
                file_name=f"hasil_kategorisasi_{version_key}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "⬇️ Download Hasil (.csv)",
                data=dataframe_to_csv_bytes(df_out),
                file_name=f"hasil_kategorisasi_{version_key}.csv",
                mime="text/csv",
                width="stretch",
            )


def render_exploration_tab(version_key: str, lda_bundle, bt_bundle, selected_bt_mode: str) -> None:
    st.subheader(f"📊 Eksplorasi Topik & Hasil Riset — {VERSION_CONFIG[version_key]['label']}")

    sub_model = st.radio(
        "Pilih Tampilan",
        ["LDA", "BERTopic", "Ringkasan Evaluasi Riset (V1 vs V2)"],
        horizontal=True,
    )

    if sub_model == "Ringkasan Evaluasi Riset (V1 vs V2)":
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            st.markdown("#### 🅰️ Versi 1: Sebelum Prompt Halal (`agusbelumhalal`)")
            v1_lda_coh = ASSETS_DIR / "v1_lda_coherence_scores_wide.csv"
            if v1_lda_coh.exists():
                df_c = pd.read_csv(v1_lda_coh)
                df_m = df_c.melt(id_vars=["k"], var_name="Skenario", value_name="Coherence (c_v)")
                st.plotly_chart(px.line(df_m, x="k", y="Coherence (c_v)", color="Skenario", markers=True, title="LDA Coherence V1"), width="stretch")
            v1_bt_sum = ASSETS_DIR / "v1_bertopic_all_scenarios_summary.csv"
            if v1_bt_sum.exists():
                df_b = pd.read_csv(v1_bt_sum)
                st.plotly_chart(
                    px.line(df_b, x="num_topics_k", y="coherence", color="scenario", markers=True, title="BERTopic Coherence V1"),
                    width="stretch",
                )

        with col_v2:
            st.markdown("#### 🅱️ Versi 2: Sesudah Prompt Hijab & Halal")
            v2_lda_coh = ASSETS_DIR / "lda_coherence_scores_wide.csv"
            if v2_lda_coh.exists():
                df_c2 = pd.read_csv(v2_lda_coh)
                df_m2 = df_c2.melt(id_vars=["k"], var_name="Skenario", value_name="Coherence (c_v)")
                st.plotly_chart(px.line(df_m2, x="k", y="Coherence (c_v)", color="Skenario", markers=True, title="LDA Coherence V2"), width="stretch")
            v2_bt_sum = ASSETS_DIR / "bertopic_all_scenarios_summary.csv"
            if v2_bt_sum.exists():
                df_b2 = pd.read_csv(v2_bt_sum)
                st.plotly_chart(
                    px.line(df_b2, x="num_topics_k", y="coherence", color="scenario", markers=True, title="BERTopic Coherence V2"),
                    width="stretch",
                )
        return

    bundle = lda_bundle if sub_model == "LDA" else bt_bundle
    if not bundle:
        st.warning(f"Model {sub_model} belum tersedia untuk versi ini.")
        return

    meta = bundle["metadata"]
    topics_meta = meta.get("topics", {})
    labels_map = meta.get("custom_labels", {})

    rows = []
    for tid, words in topics_meta.items():
        rows.append(
            {
                "Topic_ID": int(tid),
                "Label Topik": labels_map.get(str(tid), f"Topik {tid}"),
                "Top 10 Words": ", ".join(item["word"] for item in words[:10]),
            }
        )
    st.dataframe(pd.DataFrame(rows).sort_values("Topic_ID"), width="stretch", hide_index=True)

    st.markdown("#### ☁️ WordCloud per Topik")
    topic_keys = sorted(topics_meta.keys(), key=lambda x: int(x))
    cols = st.columns(min(3, max(1, len(topic_keys))))
    for idx, tid in enumerate(topic_keys):
        with cols[idx % len(cols)]:
            img = generate_wordcloud_image(topics_meta[tid])
            if img is not None:
                st.image(img, caption=f"Topic {tid}: {labels_map.get(tid, '')}", width="stretch")

    if sub_model == "LDA":
        fig_map = plot_lda_intertopic_map(meta)
        if fig_map is not None:
            st.plotly_chart(fig_map, width="stretch")

    st.divider()
    st.markdown("#### ✏️ Edit Label Nama Topik")
    st.caption("Label ini otomatis muncul di hasil prediksi teks tunggal, batch download, dan grafik.")
    lda_dir = VERSION_CONFIG[version_key]["lda_dir"]
    bt_dir = VERSION_CONFIG[version_key]["bt_dir"]
    with st.form(f"edit_labels_{version_key}_{sub_model}_{selected_bt_mode}"):
        updated_labels = {}
        for tid in topic_keys:
            updated_labels[tid] = st.text_input(
                f"Label Topic {tid}",
                value=labels_map.get(tid, f"Topik {tid}"),
            )
        submitted = st.form_submit_button("💾 Simpan Label Topik", type="primary")
        if submitted:
            meta_file = (
                lda_dir / "metadata.json"
                if sub_model == "LDA"
                else (
                    bt_dir / "reference_metadata.json"
                    if selected_bt_mode == "reference"
                    else bt_dir / "metadata.json"
                )
            )
            save_custom_labels(meta_file, updated_labels)
            clear_model_caches()
            st.success("Label topik berhasil disimpan!")
            st.rerun()


def render_training_tab(version_key: str) -> None:
    st.subheader(f"🛠️ Training & Manajemen Model Custom — {VERSION_CONFIG[version_key]['label']}")
    st.info(
        "Model default untuk Versi 1 & Versi 2 sudah dilatih lewat `python train_models.py`. "
        "Gunakan halaman ini jika ingin melatih ulang model versi aktif dengan dataset atau parameter baru."
    )

    uploaded = st.file_uploader(
        "Upload Dataset Excel/CSV",
        type=["xlsx", "csv"],
        key="train_uploader",
    )
    if uploaded is None:
        return

    df_train = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
    st.write(f"Dataset dimuat: **{len(df_train)} baris** | Kolom: `{list(df_train.columns)}`")

    lda_dir = VERSION_CONFIG[version_key]["lda_dir"]
    bt_dir = VERSION_CONFIG[version_key]["bt_dir"]
    c_lda, c_bt = st.columns(2)

    with c_lda:
        st.markdown("### 📘 Pengaturan LDA")
        lda_scen = st.selectbox(
            "Skenario Preprocessing LDA",
            options=list(SCENARIO_OPTIONS.keys()),
            format_func=lambda k: SCENARIO_OPTIONS[k],
            index=0,
        )
        lda_col_default = lda_scen if lda_scen in df_train.columns else df_train.columns[0]
        lda_col = st.selectbox("Kolom Teks LDA", options=list(df_train.columns), index=list(df_train.columns).index(lda_col_default))
        lda_already_prep = st.checkbox("Kolom LDA sudah dipreprocessing", value=(lda_col in SCENARIO_OPTIONS))
        lda_k = st.slider("Jumlah Topik (k)", min_value=2, max_value=15, value=3)
        lda_min_df = st.number_input("min_df", min_value=1, max_value=50, value=5)
        lda_max_df = st.slider("max_df", min_value=0.2, max_value=1.0, value=0.4, step=0.05)

        if st.button("🏋️ Latih & Simpan LDA", type="primary", width="stretch"):
            with st.spinner("Melatih model LDA..."):
                raw_docs = df_train[lda_col].fillna("").astype(str).tolist()
                docs = raw_docs if lda_already_prep else preprocess_batch(raw_docs, scenario=lda_scen)
                bundle = train_lda(
                    docs,
                    k=int(lda_k),
                    min_df=int(lda_min_df),
                    max_df=float(lda_max_df),
                    scenario=lda_scen,
                    compute_coherence=True,
                )
                save_lda_bundle(bundle, lda_dir)
                clear_model_caches()
            st.success(
                f"Model LDA tersimpan! Coherence={fmt_metric(bundle['metadata']['coherence'])}, "
                f"Diversity={fmt_metric(bundle['metadata']['diversity'])}"
            )
            st.rerun()

    with c_bt:
        st.markdown("### 📗 Pengaturan BERTopic")
        bt_scen = st.selectbox(
            "Skenario Preprocessing BERTopic",
            options=list(SCENARIO_OPTIONS.keys()),
            format_func=lambda k: SCENARIO_OPTIONS[k],
            index=2,
        )
        bt_col_default = bt_scen if bt_scen in df_train.columns else df_train.columns[0]
        bt_col = st.selectbox("Kolom Teks BERTopic", options=list(df_train.columns), index=list(df_train.columns).index(bt_col_default))
        bt_already_prep = st.checkbox("Kolom BERTopic sudah dipreprocessing", value=(bt_col in SCENARIO_OPTIONS))
        bt_nr_topics = st.slider("Target Jumlah Topik (nr_topics)", min_value=2, max_value=15, value=7)
        bt_min_size = st.number_input("min_topic_size", min_value=2, max_value=50, value=5)

        if st.button("🏋️ Latih & Simpan BERTopic", type="primary", width="stretch"):
            try:
                import bertopic  # noqa: F401
            except ImportError:
                st.warning(
                    "Training BERTopic membutuhkan paket lokal (`requirements-train.txt`). "
                    "Jalankan `python train_models.py` di laptop lokal lalu push folder `models/` ke GitHub."
                )
            else:
                with st.spinner("Melatih model BERTopic..."):
                    raw_docs = df_train[bt_col].fillna("").astype(str).tolist()
                    docs = raw_docs if bt_already_prep else preprocess_batch(raw_docs, scenario=bt_scen)
                    embedder = get_cached_embedder(DEFAULT_EMBEDDING_MODEL)
                    bundle = train_bertopic(
                        docs,
                        nr_topics=int(bt_nr_topics),
                        min_topic_size=int(bt_min_size),
                        scenario=bt_scen,
                        embedder=embedder,
                        compute_coherence=True,
                    )
                    save_bertopic_bundle(bundle, bt_dir)
                    clear_model_caches()
                st.success(
                    f"Model BERTopic tersimpan! Topics={bundle['metadata']['num_topics']}, "
                    f"Coherence={fmt_metric(bundle['metadata']['coherence'])}"
                )
                st.rerun()


def render_topic_modeling_page() -> None:
    st.title("🏙️ Topic Modeling Tunjungan Romansa — LDA & BERTopic")
    st.caption(
        "Kategorisasi data teks baru ke kluster topik hasil riset — mendukung perbandingan "
        "Versi 1 (Sebelum Prompt Halal) vs Versi 2 (Sesudah Prompt Hijab & Halal)."
    )

    version_key, lda_bundle, bt_bundle, selected_bt_mode = render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔍 Prediksi Teks Tunggal",
            "📂 Kategorisasi Batch (CSV/Excel)",
            "📊 Eksplorasi Topik & Hasil Riset",
            "🛠️ Training & Manajemen Model",
        ]
    )

    with tab1:
        render_single_prediction_tab(version_key, lda_bundle, bt_bundle, selected_bt_mode)
    with tab2:
        render_batch_prediction_tab(version_key, lda_bundle, bt_bundle)
    with tab3:
        render_exploration_tab(version_key, lda_bundle, bt_bundle, selected_bt_mode)
    with tab4:
        render_training_tab(version_key)

    st.divider()
    st.caption(
        "🔒 **Catatan Privasi:** Data teks atau file yang Anda masukkan hanya diproses "
        "sementara di memori (RAM) untuk keperluan kategorisasi topik dan tidak disimpan di server."
    )


def main() -> None:
    pg = st.navigation(
        [
            st.Page(render_topic_modeling_page, title="Topic Modeling (LDA & BERTopic)", icon="🏙️", default=True),
            st.Page(render_scopus_directory_page, title="Jurnal & Conference Scopus", icon="📚"),
        ],
        position="top",
    )
    pg.run()


if __name__ == "__main__":
    main()
