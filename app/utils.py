"""
utils.py
--------
Fungsi-fungsi pembantu (helper) untuk preprocessing gambar
dan utilitas umum lainnya.
"""

from __future__ import annotations

import io
import base64
from typing import Tuple

from PIL import Image
import torchvision.transforms as T


# ---------------------------------------------------------------------------
# Konstanta ImageNet (digunakan juga di inference.py agar sinkron)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Ukuran input standar ResNet
RESIZE_SIZE   = 256
CROP_SIZE     = 224


def get_inference_transform() -> T.Compose:
    """
    Mengembalikan pipeline transformasi gambar yang digunakan saat inferensi.

    Langkah-langkah:
        1. Resize ke 256 px (sisi terpendek).
        2. CenterCrop ke 224 × 224 px.
        3. Konversi ke Tensor (normalisasi nilai ke [0, 1]).
        4. Normalisasi dengan statistik ImageNet.

    Returns:
        torchvision.transforms.Compose
    """
    return T.Compose([
        T.Resize(RESIZE_SIZE),
        T.CenterCrop(CROP_SIZE),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def pil_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """
    Mengkonversi objek PIL.Image menjadi bytes.

    Args:
        image : Objek PIL.Image.
        fmt   : Format output (default PNG).

    Returns:
        Bytes representasi gambar.
    """
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """
    Mengkode gambar PIL ke string base64 (berguna untuk embed di HTML).

    Args:
        image : Objek PIL.Image.
        fmt   : Format gambar.

    Returns:
        String base64 dengan prefix data URI.
    """
    raw = pil_to_bytes(image, fmt)
    b64 = base64.b64encode(raw).decode("utf-8")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def load_image_from_upload(uploaded_file) -> Image.Image:
    """
    Membaca file yang diunggah melalui st.file_uploader dan
    mengembalikan objek PIL.Image dalam mode RGB.

    Args:
        uploaded_file : Objek UploadedFile dari Streamlit.

    Returns:
        PIL.Image dalam mode RGB.
    """
    image = Image.open(uploaded_file)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def format_confidence(score: float) -> str:
    """
    Memformat skor kepercayaan sebagai persentase.

    Args:
        score : Float antara 0.0 – 1.0.

    Returns:
        String persentase, contoh: "93.45%"
    """
    return f"{score * 100:.2f}%"


def get_confidence_color(score: float) -> str:
    """
    Mengembalikan warna CSS berdasarkan tingkat kepercayaan.

    Args:
        score : Float antara 0.0 – 1.0.

    Returns:
        String warna hex.
    """
    if score >= 0.85:
        return "#10b981"   # hijau (high confidence)
    elif score >= 0.60:
        return "#f59e0b"   # kuning (medium confidence)
    else:
        return "#ef4444"   # merah (low confidence)
