"""
database.py
-----------
Modul untuk mengelola koneksi SQLite, pembuatan tabel, dan operasi CRUD.
Database file: /data/history.db
"""

import sqlite3
import os
from datetime import datetime
from pathlib import Path


# Tentukan path ke file database
DB_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DB_DIR / "history.db"


def _get_connection() -> sqlite3.Connection:
    """Membuat dan mengembalikan koneksi ke database SQLite."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row  # Agar hasil query bisa diakses sebagai dict
    return conn


def initialize_db() -> None:
    """
    Membuat tabel `classification_history` jika belum ada.
    Dipanggil saat aplikasi pertama kali dijalankan.
    """
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS classification_history (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        filename         TEXT        NOT NULL,
        predicted_class  TEXT        NOT NULL,
        confidence_score REAL        NOT NULL,
        timestamp        DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """
    with _get_connection() as conn:
        conn.execute(create_table_sql)
        conn.commit()


def insert_record(
    filename: str,
    predicted_class: str,
    confidence_score: float,
    timestamp: datetime | None = None,
) -> int:
    """
    Menyimpan satu record hasil klasifikasi ke database.

    Args:
        filename        : Nama file gambar yang diunggah.
        predicted_class : Kelas Jawi/Arab yang diprediksi.
        confidence_score: Skor kepercayaan (0.0 – 1.0).
        timestamp       : Waktu klasifikasi (opsional, default = sekarang).

    Returns:
        ID baris yang baru dimasukkan.
    """
    if timestamp is None:
        timestamp = datetime.now()

    sql = """
    INSERT INTO classification_history (filename, predicted_class, confidence_score, timestamp)
    VALUES (?, ?, ?, ?)
    """
    with _get_connection() as conn:
        cursor = conn.execute(sql, (filename, predicted_class, confidence_score, timestamp))
        conn.commit()
        return cursor.lastrowid


def fetch_all_records() -> list[dict]:
    """
    Mengambil semua record dari tabel `classification_history`,
    diurutkan dari yang terbaru.

    Returns:
        List of dict, masing-masing merepresentasikan satu baris.
    """
    sql = """
    SELECT id, filename, predicted_class, confidence_score, timestamp
    FROM classification_history
    ORDER BY timestamp DESC
    """
    with _get_connection() as conn:
        rows = conn.execute(sql).fetchall()
        return [dict(row) for row in rows]


def delete_record(record_id: int) -> None:
    """
    Menghapus satu record berdasarkan ID.

    Args:
        record_id: ID baris yang akan dihapus.
    """
    with _get_connection() as conn:
        conn.execute("DELETE FROM classification_history WHERE id = ?", (record_id,))
        conn.commit()


def clear_all_records() -> None:
    """Menghapus semua record dari tabel (reset history)."""
    with _get_connection() as conn:
        conn.execute("DELETE FROM classification_history")
        conn.commit()
