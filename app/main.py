"""
main.py
-------
Aplikasi Streamlit utama untuk klasifikasi karakter Jawi/Arab
dari naskah kuno menggunakan model ResNet34 PyTorch.

Cara menjalankan:
    streamlit run app/main.py
"""

from __future__ import annotations

import sys
import os

# Pastikan folder 'app/' ada di sys.path agar import relatif berhasil
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
from PIL import Image
from datetime import datetime

import database
import inference
from utils import (
    load_image_from_upload,
    format_confidence,
    get_confidence_color,
    image_to_base64,
)


# ===========================================================================
# Konfigurasi halaman
# ===========================================================================
st.set_page_config(
    page_title="Jawi Script Classifier",
    page_icon="🔤",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ===========================================================================
# Injeksi CSS kustom
# ===========================================================================
def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* ── Import Google Fonts ─────────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Noto+Naskh+Arabic:wght@400;600;700&display=swap');

        /* ── Global reset ────────────────────────────────────── */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        /* ── Latar belakang utama ────────────────────────────── */
        .stApp {
            background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
            min-height: 100vh;
        }

        /* ── Sidebar ─────────────────────────────────────────── */
        [data-testid="stSidebar"] {
            background: rgba(255,255,255,0.04);
            backdrop-filter: blur(20px);
            border-right: 1px solid rgba(255,255,255,0.08);
        }

        /* ── Hero header ─────────────────────────────────────── */
        .hero-header {
            text-align: center;
            padding: 2.5rem 1rem 1.5rem;
        }
        .hero-title {
            font-size: 2.8rem;
            font-weight: 800;
            background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin: 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 1.05rem;
            color: rgba(255,255,255,0.55);
            margin-top: 0.5rem;
            font-weight: 300;
        }
        .badge {
            display: inline-block;
            background: linear-gradient(135deg, #7c3aed, #3b82f6);
            color: white;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 1.5px;
            padding: 0.3rem 0.9rem;
            border-radius: 9999px;
            margin-bottom: 1rem;
            text-transform: uppercase;
        }

        /* ── Card container ──────────────────────────────────── */
        .glass-card {
            background: rgba(255,255,255,0.05);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 20px;
            padding: 1.8rem;
            margin-bottom: 1.2rem;
            transition: border-color 0.3s;
        }
        .glass-card:hover {
            border-color: rgba(167,139,250,0.35);
        }

        /* ── Upload area ─────────────────────────────────────── */
        [data-testid="stFileUploader"] {
            background: rgba(255,255,255,0.03) !important;
            border: 2px dashed rgba(167,139,250,0.4) !important;
            border-radius: 16px !important;
            transition: border-color 0.3s;
        }
        [data-testid="stFileUploader"]:hover {
            border-color: rgba(167,139,250,0.8) !important;
        }

        /* ── Tombol utama ────────────────────────────────────── */
        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #7c3aed 0%, #3b82f6 100%) !important;
            color: white !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 0.75rem 1.5rem !important;
            font-size: 1rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.5px;
            cursor: pointer;
            transition: all 0.25s ease !important;
            box-shadow: 0 4px 20px rgba(124,58,237,0.35) !important;
        }
        .stButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 30px rgba(124,58,237,0.55) !important;
        }
        .stButton > button:active {
            transform: translateY(0px) !important;
        }

        /* ── Metric cards ────────────────────────────────────── */
        [data-testid="stMetric"] {
            background: rgba(255,255,255,0.06) !important;
            border-radius: 14px !important;
            padding: 1rem 1.2rem !important;
            border: 1px solid rgba(255,255,255,0.08) !important;
        }
        [data-testid="stMetricLabel"] { color: rgba(255,255,255,0.55) !important; }
        [data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 700 !important; }

        /* ── Result box ──────────────────────────────────────── */
        .result-box {
            border-radius: 16px;
            padding: 1.5rem;
            text-align: center;
            margin: 1rem 0;
            border: 1.5px solid;
            animation: fadeIn 0.5s ease;
        }
        .result-class {
            font-family: 'Noto Naskh Arabic', serif;
            font-size: 2.5rem;
            font-weight: 700;
            margin: 0.3rem 0;
        }
        .result-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 2px;
            opacity: 0.7;
        }

        /* ── Progress bar ────────────────────────────────────── */
        .stProgress > div > div > div {
            background: linear-gradient(90deg, #7c3aed, #3b82f6) !important;
            border-radius: 9999px !important;
        }

        /* ── Dataframe ───────────────────────────────────────── */
        [data-testid="stDataFrame"] {
            border-radius: 12px !important;
            overflow: hidden !important;
        }

        /* ── Teks umum ───────────────────────────────────────── */
        h1, h2, h3, h4, h5, h6, p, label, span {
            color: rgba(255,255,255,0.90) !important;
        }

        /* ── Divider ─────────────────────────────────────────── */
        hr { border-color: rgba(255,255,255,0.1) !important; }

        /* ── Sidebar items ───────────────────────────────────── */
        .sidebar-section {
            background: rgba(255,255,255,0.04);
            border-radius: 12px;
            padding: 1rem;
            margin-bottom: 0.8rem;
        }
        .sidebar-title {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            color: rgba(255,255,255,0.45) !important;
            margin-bottom: 0.5rem;
        }

        /* ── Animation ───────────────────────────────────────── */
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(12px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50%       { opacity: 0.6; }
        }
        .pulse { animation: pulse 2s ease infinite; }

        /* ── Warning/info box ────────────────────────────────── */
        .stAlert { border-radius: 12px !important; }

        /* ── Top-k prediction item ───────────────────────────── */
        .topk-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.4rem 0;
            border-bottom: 1px solid rgba(255,255,255,0.06);
        }
        .topk-item:last-child { border-bottom: none; }
        .topk-rank {
            font-size: 0.7rem;
            color: rgba(255,255,255,0.4);
            width: 20px;
        }
        .topk-name {
            flex: 1;
            padding: 0 0.5rem;
            font-weight: 500;
        }
        .topk-conf {
            font-size: 0.85rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# Inisialisasi database (dijalankan sekali)
# ===========================================================================
@st.cache_resource
def init_database() -> None:
    database.initialize_db()


# ===========================================================================
# Helper UI
# ===========================================================================
def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-header">
            <div class="badge">🔤 Computer Vision · Jawi Script</div>
            <h1 class="hero-title">Jawi Script Classifier</h1>
            <p class="hero-subtitle">
                Klasifikasi karakter Jawi &amp; Arab dari naskah kuno<br>
                menggunakan model ResNet34 terlatih
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(result: dict) -> None:
    """Menampilkan kotak hasil prediksi dengan warna dinamis."""
    conf  = result["confidence"]
    cls   = result["predicted_class"]
    color = get_confidence_color(conf)

    st.markdown(
        f"""
        <div class="result-box glass-card" style="border-color:{color}40; background: {color}10;">
            <div class="result-label">Prediksi Kelas</div>
            <div class="result-class" style="color:{color};">{cls}</div>
            <div style="color:rgba(255,255,255,0.6); font-size:0.9rem; margin-top:0.3rem;">
                Kepercayaan: <strong style="color:{color};">{format_confidence(conf)}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_topk(top_k: list[dict]) -> None:
    """Menampilkan daftar top-k prediksi dengan progress bar."""
    st.markdown("**Top Prediksi**")
    for i, item in enumerate(top_k, start=1):
        col_rank, col_name, col_bar, col_conf = st.columns([0.5, 2, 4, 1.5])
        with col_rank:
            st.markdown(
                f"<div style='color:rgba(255,255,255,0.4);font-size:0.8rem;margin-top:0.6rem;'>#{i}</div>",
                unsafe_allow_html=True,
            )
        with col_name:
            st.markdown(
                f"<div style='margin-top:0.4rem;font-weight:500;'>{item['class']}</div>",
                unsafe_allow_html=True,
            )
        with col_bar:
            st.progress(item["confidence"])
        with col_conf:
            st.markdown(
                f"<div style='margin-top:0.4rem;text-align:right;font-weight:600;'>"
                f"{format_confidence(item['confidence'])}</div>",
                unsafe_allow_html=True,
            )


def render_sidebar() -> None:
    """Menampilkan sidebar dengan riwayat dan kontrol."""
    with st.sidebar:
        st.markdown(
            "<div class='sidebar-title'>⚙️ Pengaturan Model</div>",
            unsafe_allow_html=True,
        )

        model_ok = inference.is_model_available()
        if model_ok:
            st.success("✅ Model tersedia", icon="🟢")
        else:
            st.warning(
                "⚠️ File model belum ditemukan.\n\n"
                "Letakkan `resnet34_jawi.pth` di folder `/model/`.",
                icon="🟡",
            )

        st.markdown("<hr>", unsafe_allow_html=True)

        # ── Info kelas ──────────────────────────────────────────
        with st.expander("📋 Daftar Kelas (22 Huruf Jawi)", expanded=False):
            for i, cls in enumerate(inference.CLASS_NAMES, start=1):
                st.markdown(f"`{i:02d}.` **{cls}**")

        st.markdown("<hr>", unsafe_allow_html=True)

        # ── Riwayat klasifikasi ──────────────────────────────────
        st.markdown(
            "<div class='sidebar-title'>📜 Riwayat Klasifikasi</div>",
            unsafe_allow_html=True,
        )

        records = database.fetch_all_records()

        if records:
            df = pd.DataFrame(records)
            df["confidence_score"] = df["confidence_score"].apply(
                lambda x: f"{x*100:.2f}%"
            )
            df = df.rename(
                columns={
                    "id"              : "ID",
                    "filename"        : "File",
                    "predicted_class" : "Kelas",
                    "confidence_score": "Akurasi",
                    "timestamp"       : "Waktu",
                }
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            col_dl, col_clr = st.columns(2)
            with col_dl:
                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Export CSV",
                    data=csv,
                    file_name="jawi_history.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with col_clr:
                if st.button("🗑️ Hapus Semua", use_container_width=True):
                    database.clear_all_records()
                    st.rerun()
        else:
            st.markdown(
                "<p style='color:rgba(255,255,255,0.35);font-size:0.85rem;'>"
                "Belum ada riwayat. Mulai klasifikasi gambar.</p>",
                unsafe_allow_html=True,
            )


# ===========================================================================
# Halaman utama
# ===========================================================================
def main() -> None:
    inject_css()
    init_database()

    render_hero()
    render_sidebar()

    # ── Layout dua kolom ────────────────────────────────────────
    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left:
        st.markdown("### 📤 Unggah Gambar")

        uploaded = st.file_uploader(
            label="Seret & lepas gambar di sini, atau klik untuk memilih",
            type=["jpg", "jpeg", "png", "webp"],
            help="Format yang didukung: JPG, JPEG, PNG, WebP",
            label_visibility="collapsed",
        )

        if uploaded:
            image = load_image_from_upload(uploaded)
            st.image(
                image,
                caption=f"📁 {uploaded.name}  ·  {image.size[0]}×{image.size[1]} px",
                use_container_width=True,
            )

            # Tampilkan metadata gambar
            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("Nama File", uploaded.name[:18] + ("…" if len(uploaded.name) > 18 else ""))
            m2.metric("Ukuran", f"{uploaded.size / 1024:.1f} KB")
            m3.metric("Resolusi", f"{image.size[0]}×{image.size[1]}")

    with col_right:
        st.markdown("### 🔍 Hasil Klasifikasi")

        if not uploaded:
            st.markdown(
                """
                <div class="glass-card" style="text-align:center;padding:3rem 1.5rem;">
                    <div style="font-size:3.5rem;">🔤</div>
                    <p style="color:rgba(255,255,255,0.4);margin-top:0.8rem;">
                        Unggah gambar terlebih dahulu untuk<br>memulai klasifikasi.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            model_ready = inference.is_model_available()

            if not model_ready:
                st.error(
                    "❌ **File model tidak ditemukan!**\n\n"
                    "Letakkan file `resnet34_jawi.pth` di dalam folder `/model/` "
                    "sebelum melakukan klasifikasi.",
                    icon="🚫",
                )
            else:
                classify_btn = st.button(
                    "✨ Klasifikasi Sekarang",
                    type="primary",
                    use_container_width=True,
                )

                # Tampilkan hasil tersimpan di session state
                if "last_result" in st.session_state and not classify_btn:
                    render_result(st.session_state["last_result"])
                    render_topk(st.session_state["last_result"]["top_k_predictions"])

                if classify_btn:
                    with st.spinner("🔄 Menganalisis gambar…"):
                        try:
                            result = inference.predict(image)
                            st.session_state["last_result"] = result

                            # Simpan ke database
                            database.insert_record(
                                filename        = uploaded.name,
                                predicted_class = result["predicted_class"],
                                confidence_score= result["confidence"],
                                timestamp       = datetime.now(),
                            )

                            # Tampilkan hasil
                            render_result(result)
                            render_topk(result["top_k_predictions"])

                            st.success(
                                f"✅ Klasifikasi berhasil! Hasil disimpan ke database.",
                                icon="💾",
                            )

                        except FileNotFoundError as e:
                            st.error(str(e))
                        except RuntimeError as e:
                            st.error(
                                f"❌ Kesalahan saat memuat model: {e}\n\n"
                                "Pastikan file `.pth` sesuai dengan arsitektur ResNet34 "
                                f"dengan {inference.NUM_CLASSES} kelas output."
                            )
                        except Exception as e:
                            st.error(f"❌ Terjadi kesalahan tidak terduga: {e}")

    # ── Bagian riwayat di bawah (tabel lengkap) ─────────────────
    st.markdown("---")
    with st.expander("📊 Tabel Riwayat Klasifikasi Lengkap", expanded=False):
        records = database.fetch_all_records()
        if records:
            df = pd.DataFrame(records)
            df["confidence_score"] = df["confidence_score"].apply(
                lambda x: f"{x*100:.2f}%"
            )
            df.columns = ["ID", "File", "Kelas Prediksi", "Akurasi", "Waktu"]
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("📭 Belum ada riwayat klasifikasi.", icon="ℹ️")


if __name__ == "__main__":
    main()
