# Topic Modeling Tunjungan Romansa (LDA & BERTopic) — Streamlit Web App

Aplikasi web **Streamlit** untuk mengkategorikan data baru (teks tunggal maupun batch CSV/Excel) ke kluster topik hasil riset **LDA** dan **BERTopic** dari `riset_topic_modeling_tunjungan_romansa.ipynb`.

## Fitur Utama
1. **Prediksi Teks Tunggal**: Kategorisasi teks baru secara side-by-side antara **LDA** dan **BERTopic**, lengkap dengan skor probabilitas / cosine similarity, top words, dan preview hasil preprocessing.
2. **Kategorisasi Batch (CSV / Excel)**: Unggah file `.xlsx`/`.csv`, kategorikan semua baris sekaligus, lihat grafik distribusi kluster, dan download hasil `.xlsx` / `.csv`.
3. **Eksplorasi Topik & Edit Label**: Lihat WordCloud, Intertopic Distance Map, grafik evaluasi Coherence dari notebook, serta ubah nama label tiap topik.
4. **Training & Manajemen Model**: Latih ulang model dengan skenario (`document_no_stopwords`, `stemming`, `lemmatization`) dan parameter custom.

---

## Struktur Folder
- `app.py` — Aplikasi utama Streamlit
- `train_models.py` — Script training offline sekali jalan dari `folder-khusus-gitignore/folder-topic-modeling/`
- `src/` — Modul preprocessing, LDA, BERTopic, dan utilitas visualisasi
- `models/` — Model siap pakai (`lda/` & `bertopic/`) yang ringan dan aman di-push ke GitHub
- `assets/research_results/` — Ringkasan metrik evaluasi riset (< 1 MB)
- `folder-khusus-gitignore/` — Semua file besar/mentah & `.venv` lokal (otomatis diabaikan oleh `.gitignore`)

---

## Cara Menjalankan di Lokal

1. Aktifkan virtual environment Python 3.11 (contoh dengan `uv`):
   ```powershell
   uv venv --python 3.11 folder-khusus-gitignore/.venv
   folder-khusus-gitignore\.venv\Scripts\Activate.ps1
   uv pip install -r requirements.txt
   ```
2. Latih & simpan model default dari `folder-topic-modeling` (cukup sekali):
   ```powershell
   python train_models.py
   ```
3. Jalankan aplikasi Streamlit:
   ```powershell
   streamlit run app.py
   ```

---

## Cara Deploy Online Gratis (Streamlit Community Cloud)

1. Inisialisasi Git & push ke repository GitHub Anda (file di dalam `folder-khusus-gitignore/` otomatis tidak ter-upload):
   ```powershell
   git init
   git add .
   git commit -m "Initial Streamlit Topic Modeling app"
   git branch -M main
   git remote add origin https://github.com/<username>/<nama-repo>.git
   git push -u origin main
   ```
2. Buka **[https://share.streamlit.io](https://share.streamlit.io)** dan login menggunakan akun GitHub.
3. Klik **Create app** → pilih repository Anda → Branch: `main` → Main file path: `app.py`.
4. Pada **Advanced settings**, pilih **Python version: 3.11** → klik **Deploy**.
5. Dalam beberapa menit, aplikasi Anda aktif di URL publik gratis (`https://<nama-app>.streamlit.app`) yang bisa langsung dibuka dosen pembimbing.
