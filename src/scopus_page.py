"""Streamlit page: Scopus-Indexed Journals & Conferences Directory + 2022+ Related Papers
Focused on Urban Planning + Topic Modeling (+ Tourism / Tourist Destinations).
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.publication_data import RELATED_PAPERS_2022_PLUS, SCOPUS_VENUES
from src.utils import dataframe_to_csv_bytes, dataframe_to_excel_bytes


def _render_venues_tab() -> None:
    st.subheader("🏛️ Direktori Jurnal & Conference Scopus (Urban Planning + Topic Modeling)")
    st.info(
        "Daftar **jurnal Scopus** (Hybrid gratis Closed Access maupun Full Open Access) dan "
        "**conference IEEE/Springer/PWK** yang relevan untuk riset **Urban Planning + Topic Modeling**. "
        "Venue bertanda **🏝️ Cocok untuk Tema Tempat Wisata** direkomendasikan khusus untuk studi koridor/destinasi wisata seperti Jalan Tunjungan."
    )

    df_v = pd.DataFrame(SCOPUS_VENUES)

    # Interactive filters
    f1, f2, f3, f4 = st.columns([1.1, 1.5, 1.1, 1.5])
    with f1:
        sel_types = st.multiselect("Tipe Venue", ["Jurnal", "Conference"], default=["Jurnal", "Conference"])
    with f2:
        access_opts = sorted(df_v["access_model"].unique().tolist())
        sel_access = st.multiselect("Model Akses", access_opts, default=access_opts)
    with f3:
        only_free = st.checkbox("Hanya Gratis ($0 Closed)", value=False)
        only_tourism = st.checkbox("🏝️ Khusus Tema Wisata", value=False)
    with f4:
        search_v = st.text_input("Cari Jurnal / Conference", placeholder="misal: Elsevier, IEEE, Cities, ITB...")

    filtered = df_v[df_v["type"].isin(sel_types) & df_v["access_model"].isin(sel_access)].copy()
    if only_free:
        filtered = filtered[filtered["free_option"]]
    if only_tourism:
        filtered = filtered[filtered["tourism_fit"]]
    if search_v.strip():
        q = search_v.strip().lower()
        mask = (
            filtered["name"].str.lower().str.contains(q, na=False)
            | filtered["publisher"].str.lower().str.contains(q, na=False)
            | filtered["focus"].str.lower().str.contains(q, na=False)
            | filtered["notes"].str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    # Top KPI summary
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Venue Ditemukan", len(filtered))
    m2.metric("Bisa Gratis ($0 Closed)", int(filtered["free_option"].sum()))
    m3.metric("Cocok Tema Tempat Wisata", int(filtered["tourism_fit"].sum()))
    min_paid = int(filtered["oa_apc_usd"].min()) if not filtered.empty else 0
    m4.metric("Biaya/APC Terendah (Est.)", f"~${min_paid:,} USD" if not filtered.empty else "-")

    if filtered.empty:
        st.warning("Tidak ada jurnal atau conference yang cocok dengan filter saat ini.")
        return

    # Card Grid (2 columns per row)
    st.markdown("### 📇 Kartu Referensi Jurnal & Conference (Klik untuk Buka Tab Baru)")
    records = filtered.to_dict("records")
    for i in range(0, len(records), 2):
        cols = st.columns(2)
        for j in range(2):
            if i + j >= len(records):
                break
            item = records[i + j]
            with cols[j]:
                with st.container(border=True):
                    badge_cost = "🟢 Bisa Gratis ($0 Closed)" if item["free_option"] else "💳 Berbayar (APC / Registrasi)"
                    badge_tour = " · 🏝️ **Cocok Tempat Wisata**" if item["tourism_fit"] else ""
                    st.markdown(f"#### {item['name']}")
                    st.caption(f"**{item['type']}** · {item['publisher']} · **{item['quartile']}**{badge_tour}")
                    st.markdown(f"**Akses:** {item['access_model']} ({badge_cost})")
                    st.markdown(f"**Rincian Biaya:** `{item['fee_display']}`")
                    st.markdown(f"**Fokus:** {item['focus']}")
                    st.caption(f"💡 {item['notes']}")
                    st.link_button("🔗 Buka Situs Resmi (Tab Baru)", item["url"], width="stretch")

    # Cost comparison chart
    st.divider()
    st.markdown("### 📊 Perbandingan Estimasi Biaya OA APC / Registrasi Conference (USD)")
    df_chart = filtered.sort_values("oa_apc_usd", ascending=True)
    fig = px.bar(
        df_chart,
        x="oa_apc_usd",
        y="name",
        orientation="h",
        color="access_model",
        text="oa_apc_usd",
        labels={"oa_apc_usd": "Estimasi Biaya OA / Registrasi (USD)", "name": "", "access_model": "Model Akses"},
        height=max(320, 34 * len(df_chart) + 90),
    )
    fig.update_traces(texttemplate="$%{text:,}", textposition="outside")
    fig.update_layout(margin=dict(l=10, r=60, t=20, b=20))
    st.plotly_chart(fig, width="stretch")

    # Export buttons
    export_cols = ["name", "type", "publisher", "quartile", "access_model", "closed_cost", "fee_display", "tourism_fit", "focus", "url"]
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download Daftar Venue (.xlsx)",
            data=dataframe_to_excel_bytes(filtered[export_cols]),
            file_name="direktori_scopus_urban_planning.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "⬇️ Download Daftar Venue (.csv)",
            data=dataframe_to_csv_bytes(filtered[export_cols]),
            file_name="direktori_scopus_urban_planning.csv",
            mime="text/csv",
            width="stretch",
        )

    st.caption(
        "⚠️ *Catatan: Nilai APC (USD/CHF) dan biaya registrasi conference bersifat indikatif terbaru (2024–2026) "
        "dan dapat berubah sewaktu-waktu. Selalu cek tarif resmi, diskon mahasiswa/early-bird, atau perjanjian institusi di situs penerbit.*"
    )


def _render_papers_tab() -> None:
    st.subheader("📄 Katalog Paper Terkait Sejak 2022 (Urban Planning + Topic Modeling + Tempat Wisata)")
    st.write(
        "Kumpulan paper terverifikasi DOI sejak **2022** yang menerapkan **Topic Modeling (LDA / BERTopic)** "
        "pada kajian **Urban Planning** dan **Tempat Wisata / Kawasan Bersejarah / Taman Kota**. "
        "Klik tombol pada setiap kartu untuk langsung membuka paper di tab baru."
    )

    df_p = pd.DataFrame(RELATED_PAPERS_2022_PLUS)

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.3, 1.5])
    with c1:
        year_range = st.slider("Rentang Tahun (≥ 2022)", min_value=2022, max_value=2026, value=(2022, 2026))
    with c2:
        methods = sorted(df_p["method"].unique().tolist())
        sel_methods = st.multiselect("Metode Topic Modeling", methods, default=methods)
    with c3:
        only_full_triple = st.checkbox("🏝️ Khusus Wisata + Urban Planning + Topic Modeling", value=False)
    with c4:
        search_p = st.text_input("Cari Judul / Venue / Lokasi", placeholder="misal: BERTopic, historic, park, LDA...")

    filtered = df_p[
        (df_p["year"] >= year_range[0])
        & (df_p["year"] <= year_range[1])
        & (df_p["method"].isin(sel_methods))
    ].copy()
    if only_full_triple:
        filtered = filtered[filtered["has_tourism"] & filtered["has_urban_planning"]]
    if search_p.strip():
        q = search_p.strip().lower()
        mask = (
            filtered["title"].str.lower().str.contains(q, na=False)
            | filtered["venue"].str.lower().str.contains(q, na=False)
            | filtered["summary"].str.lower().str.contains(q, na=False)
            | filtered["location"].str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    filtered = filtered.sort_values(["year", "has_tourism", "has_urban_planning"], ascending=[False, False, False])

    k1, k2, k3 = st.columns(3)
    k1.metric("Paper Ditemukan (≥ 2022)", len(filtered))
    triple_count = int((filtered["has_tourism"] & filtered["has_urban_planning"]).sum())
    k2.metric("Wisata + Urban Planning + Topic Modeling", triple_count)
    k3.metric("Menggunakan BERTopic / LDA", f"{int((filtered['method'] == 'BERTopic').sum())} BERTopic · {int((filtered['method'] == 'LDA').sum())} LDA")

    if filtered.empty:
        st.warning("Tidak ada paper yang cocok dengan filter saat ini.")
        return

    # Card Grid (2 columns per row) — click opens paper DOI in new tab
    st.markdown("### 📇 Kartu Paper Terkait (Klik untuk Buka Paper di Tab Baru)")
    records = filtered.to_dict("records")
    for i in range(0, len(records), 2):
        cols = st.columns(2)
        for j in range(2):
            if i + j >= len(records):
                break
            p = records[i + j]
            with cols[j]:
                with st.container(border=True):
                    tags = [f"📅 **{p['year']}**", f"🧪 **{p['method']}**"]
                    if p["has_tourism"] and p["has_urban_planning"]:
                        tags.append("🏝️ **Wisata + Urban Planning**")
                    elif p["has_tourism"]:
                        tags.append("🏝️ **Tempat Wisata**")
                    elif p["has_urban_planning"]:
                        tags.append("🏙️ **Urban Planning**")
                    st.caption(" · ".join(tags))
                    st.markdown(f"#### {p['title']}")
                    st.caption(f"**Penulis:** {p['authors']}  \n**Publikasi:** {p['venue']} · 📍 {p['location']}")
                    st.write(p["summary"])
                    st.link_button("📄 Buka Paper (DOI — Tab Baru)", p["doi_url"], type="primary", width="stretch")

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download Katalog Paper (.xlsx)",
            data=dataframe_to_excel_bytes(filtered),
            file_name="katalog_paper_urban_planning_topic_modeling_2022plus.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "⬇️ Download Katalog Paper (.csv)",
            data=dataframe_to_csv_bytes(filtered),
            file_name="katalog_paper_urban_planning_topic_modeling_2022plus.csv",
            mime="text/csv",
            width="stretch",
        )


def render_scopus_directory_page() -> None:
    st.title("📚 Direktori Jurnal & Conference Scopus + Paper (≥ 2022)")
    st.caption(
        "Referensi target publikasi Scopus (Open Access / Closed Access & rincian APC/biaya) serta contoh paper terkait "
        "bertema **Urban Planning + Topic Modeling (+ Tempat Wisata)** sejak 2022."
    )

    tab_venues, tab_papers = st.tabs(
        [
            "🏛️ Jurnal & Conference Scopus (APC & Akses)",
            "📄 Contoh Paper Terkait (≥ 2022)",
        ]
    )

    with tab_venues:
        _render_venues_tab()
    with tab_papers:
        _render_papers_tab()

    st.divider()
    st.caption(
        "🔒 **Catatan Privasi:** Halaman ini hanya menampilkan metadata referensi publikasi akademik publik "
        "dan tidak menyimpan data pengguna di server."
    )
