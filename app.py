import gc
import io
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mobnet_model.keras"
CONFIG_PATH = BASE_DIR / "model_config.json"

DEFAULT_CLASSES_6 = [
    "cardboard", "glass", "metal", "paper", "plastic", "trash",
]

DEFAULT_CLASSES_8 = [
    "battery", "biological", "cardboard", "glass",
    "metal", "paper", "plastic", "trash",
]

DISPLAY_ID = {
    "battery": {
        "nama": "Baterai",
        "tong": "Merah - Berbahaya (B3)",
        "bin_key": "merah",
        "warna": "#DC2626",
        "arahan": "Buang ke tempat sampah Merah (Berbahaya / B3).",
        "catatan": "Jangan dicampur dengan sampah rumah tangga biasa karena mengandung zat kimia berbahaya. Kumpulkan terpisah ke titik limbah B3/elektronik.",
    },
    "biological": {
        "nama": "Sampah Organik",
        "tong": "Hijau - Organik",
        "bin_key": "hijau",
        "warna": "#1D8E3E",
        "arahan": "Buang ke tempat sampah Hijau (Organik).",
        "catatan": "Pisahkan dari pengikat, plastik, atau bahan anorganik lain agar sampah organik dapat terurai atau diolah menjadi kompos.",
    },
    "cardboard": {
        "nama": "Kardus",
        "tong": "Biru - Daur Ulang",
        "bin_key": "biru",
        "warna": "#1A64B8",
        "arahan": "Buang ke tempat sampah Biru (Daur Ulang).",
        "catatan": "Pastikan kardus dalam kondisi kering dan lipat atau pipihkan terlebih dahulu agar menghemat ruang.",
    },
    "glass": {
        "nama": "Kaca",
        "tong": "Kuning - Anorganik",
        "bin_key": "kuning",
        "warna": "#E5A800",
        "arahan": "Buang ke tempat sampah Kuning (Anorganik).",
        "catatan": "Pastikan benda kaca dalam keadaan aman. Jika pecah atau tajam, bungkus rapat dan pisahkan ke tempat sampah Merah demi keselamatan petugas.",
    },
    "metal": {
        "nama": "Logam",
        "tong": "Kuning - Anorganik",
        "bin_key": "kuning",
        "warna": "#E5A800",
        "arahan": "Buang ke tempat sampah Kuning (Anorganik).",
        "catatan": "Pastikan benda berbahan logam bersih dari sisa kotoran atau cairan agar mudah diproses ulang.",
    },
    "paper": {
        "nama": "Kertas",
        "tong": "Biru - Daur Ulang",
        "bin_key": "biru",
        "warna": "#1A64B8",
        "arahan": "Buang ke tempat sampah Biru (Daur Ulang).",
        "catatan": "Pastikan kertas dalam keadaan kering dan tidak terlalu berminyak atau kotor agar tetap layak didaur ulang.",
    },
    "plastic": {
        "nama": "Plastik",
        "tong": "Kuning - Anorganik",
        "bin_key": "kuning",
        "warna": "#E5A800",
        "arahan": "Buang ke tempat sampah Kuning (Anorganik).",
        "catatan": "Pastikan benda berbahan plastik bersih dan kering dari sisa cairan atau makanan agar lebih mudah dipilah dan didaur ulang.",
    },
    "trash": {
        "nama": "Sampah Residu",
        "tong": "Abu-abu - Residu",
        "bin_key": "abu",
        "warna": "#757575",
        "arahan": "Buang ke tempat sampah Abu-abu (Residu).",
        "catatan": "Kategori sampah ini sulit didaur ulang. Pastikan tidak tercampur dengan limbah berbahaya (B3) sebelum dibuang.",
    },
}


def load_keras_compat(path: Path):
    # Model yang disimpan dengan Keras 2 (keras.src.engine.functional) dimuat lewat tf_keras
    try:
        return tf_keras.models.load_model(str(path), compile=False)
    except Exception:
        return tf.keras.models.load_model(str(path), compile=False)


def load_bundle():
    model_url = os.getenv("MODEL_URL", "").strip()
    if not MODEL_PATH.exists() and model_url:
        urllib.request.urlretrieve(model_url, MODEL_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File model Keras tidak ditemukan: {MODEL_PATH}")

    cfg = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    temperature = float(cfg.get("temperature", 1.0))
    conf_thresh = float(cfg.get("confidence_threshold", 0.72))
    max_entropy = float(cfg.get("max_entropy", 0.75))
    preprocess_mode = cfg.get("preprocess_mode", "0_1")

    model = load_keras_compat(MODEL_PATH)

    # Deteksi otomatis dimensi input (NHWC: None, H, W, 3) & jumlah kelas output
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    detected_size = input_shape[1] if (input_shape and len(input_shape) >= 3 and input_shape[1]) else None
    img_size = int(detected_size or cfg.get("img_size", 224))

    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]
    num_classes = int(output_shape[-1]) if (output_shape and output_shape[-1]) else 6

    classes = cfg.get("classes")
    if not classes or len(classes) != num_classes:
        classes = DEFAULT_CLASSES_6 if num_classes == 6 else DEFAULT_CLASSES_8[:num_classes]

    # Warmup singkat
    dummy = np.zeros((1, img_size, img_size, 3), dtype=np.float32)
    model(dummy, training=False)
    del dummy
    gc.collect()

    return {
        "model": model,
        "classes": classes,
        "img_size": img_size,
        "preprocess_mode": preprocess_mode,
        "temperature": temperature,
        "conf_thresh": conf_thresh,
        "max_entropy": max_entropy,
    }


bundle = load_bundle()
app = FastAPI(title="PilahLens AI - Pemilah Sampah", version="3.1-tfkeras-tta")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def preprocess_bytes(raw_bytes: bytes, img_size: int, mode: str) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (240, 240, 240))
            bg.paste(rgba, mask=rgba.split()[3])
            img = bg
        else:
            img = img.convert("RGB")

        w, h = img.size
        short = min(w, h)
        target_short = int(round(img_size * 1.125))
        scale = target_short / short
        nw, nh = int(round(w * scale)), int(round(h * scale))
        img = img.resize((nw, nh), Image.Resampling.BILINEAR)

        left = (nw - img_size) // 2
        top = (nh - img_size) // 2
        img = img.crop((left, top, left + img_size, top + img_size))

        arr = np.asarray(img, dtype=np.float32)
        if mode == "0_1":
            arr = arr / 255.0
        elif mode == "minus1_1":
            arr = (arr / 127.5) - 1.0

        return np.ascontiguousarray(arr[None, :, :, :], dtype=np.float32)


def normalize_output_to_probs(raw_out: np.ndarray, temperature: float) -> np.ndarray:
    is_already_probs = (
        np.all(raw_out >= -1e-5)
        and np.all(raw_out <= 1.0 + 1e-5)
        and np.isclose(np.sum(raw_out), 1.0, atol=1e-2)
    )
    if is_already_probs:
        probs = np.clip(raw_out, 1e-8, 1.0)
        if temperature != 1.0:
            logits = np.log(probs) / temperature
            logits -= np.max(logits)
            exps = np.exp(logits)
            return exps / np.sum(exps)
        return probs / np.sum(probs)

    scaled = raw_out / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "runtime": "tf-keras-cpu",
        "img_size": bundle["img_size"],
        "preprocess_mode": bundle["preprocess_mode"],
        "tta": "2-way-hflip",
        "classes": bundle["classes"],
        "temperature": bundle["temperature"],
        "confidence_threshold": bundle["conf_thresh"],
        "max_entropy": bundle["max_entropy"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File gambar kosong.")

    try:
        x = preprocess_bytes(raw, bundle["img_size"], bundle["preprocess_mode"])
    except Exception:
        raise HTTPException(status_code=400, detail="Format gambar tidak valid.")

    t0 = time.perf_counter()

    x_flip = np.ascontiguousarray(x[:, :, ::-1, :], dtype=np.float32)
    batch = np.concatenate([x, x_flip], axis=0)

    preds = bundle["model"](batch, training=False).numpy()
    p_orig = normalize_output_to_probs(preds[0].astype(np.float32), bundle["temperature"])
    p_flip = normalize_output_to_probs(preds[1].astype(np.float32), bundle["temperature"])
    probs = 0.5 * (p_orig + p_flip)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))))
    top_idxs = np.argsort(probs)[::-1][:3]

    best_idx = int(top_idxs[0])
    best_conf = float(probs[best_idx])
    best_key = bundle["classes"][best_idx]

    top3 = [
        {
            "key": bundle["classes"][int(i)],
            "nama": DISPLAY_ID[bundle["classes"][int(i)]]["nama"],
            "prob": round(float(probs[int(i)]) * 100.0, 1),
        }
        for i in top_idxs
    ]

    is_uncertain = (best_conf < bundle["conf_thresh"]) or (entropy > bundle["max_entropy"])
    if is_uncertain:
        return {
            "status": "tidak_dikenali",
            "pesan": "Objek bukan sampah atau kurang jelas. Letakkan objek di latar polos, dekatkan ke dalam bingkai, dan pastikan cahaya cukup.",
            "confidence": round(best_conf * 100.0, 1),
            "entropy": round(entropy, 3),
            "threshold_conf": round(bundle["conf_thresh"] * 100.0, 1),
            "threshold_entropy": bundle["max_entropy"],
            "latency_ms": elapsed_ms,
            "top3": top3,
        }

    info = DISPLAY_ID[best_key]
    return {
        "status": "terdeteksi",
        "class_key": best_key,
        "bin_key": info["bin_key"],
        "jenis_sampah": info["nama"],
        "tempat_sampah": info["tong"],
        "warna": info["warna"],
        "arahan": info["arahan"],
        "catatan": info["catatan"],
        "confidence": round(best_conf * 100.0, 1),
        "entropy": round(entropy, 3),
        "latency_ms": elapsed_ms,
        "top3": top3,
    }
