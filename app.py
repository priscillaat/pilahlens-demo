import gc
import io
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pilahlens_int8.onnx"
CONFIG_PATH = BASE_DIR / "model_config.json"

DEFAULT_CLASSES = [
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

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_bundle():
    model_url = os.getenv("MODEL_URL", "").strip()
    if not MODEL_PATH.exists() and model_url:
        urllib.request.urlretrieve(model_url, MODEL_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File model ONNX tidak ditemukan: {MODEL_PATH}")

    cfg = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    classes = cfg.get("classes", DEFAULT_CLASSES)
    img_size = int(cfg.get("img_size", 256))
    temperature = float(cfg.get("temperature", 0.75))
    conf_thresh = float(cfg.get("confidence_threshold", 0.72))
    max_entropy = float(cfg.get("max_entropy", 0.75))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

    session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    # Warmup singkat
    dummy = np.zeros((1, 3, img_size, img_size), dtype=np.float32)
    session.run(None, {input_name: dummy})
    del dummy
    gc.collect()

    return {
        "session": session,
        "input_name": input_name,
        "classes": classes,
        "img_size": img_size,
        "temperature": temperature,
        "conf_thresh": conf_thresh,
        "max_entropy": max_entropy,
    }


bundle = load_bundle()
app = FastAPI(title="PilahLens AI - Pemilah Sampah", version="2.1-onnx-tta")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def preprocess_bytes(raw_bytes: bytes, img_size: int) -> np.ndarray:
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
        scale = 288.0 / short
        nw, nh = int(round(w * scale)), int(round(h * scale))
        img = img.resize((nw, nh), Image.Resampling.BILINEAR)

        left = (nw - img_size) // 2
        top = (nh - img_size) // 2
        img = img.crop((left, top, left + img_size, top + img_size))

        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        arr = (arr - MEAN) / STD
        return np.ascontiguousarray(arr[None, :, :, :], dtype=np.float32)


def softmax_scaled(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / temperature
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
        "runtime": "onnxruntime-cpu-int8",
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
        x = preprocess_bytes(raw, bundle["img_size"])
    except Exception:
        raise HTTPException(status_code=400, detail="Format gambar tidak valid.")

    t0 = time.perf_counter()

    x_flip = np.ascontiguousarray(x[:, :, :, ::-1], dtype=np.float32)
    logits_orig = bundle["session"].run(None, {bundle["input_name"]: x})[0][0]
    logits_flip = bundle["session"].run(None, {bundle["input_name"]: x_flip})[0][0]
    logits = 0.5 * (logits_orig.astype(np.float32) + logits_flip.astype(np.float32))

    probs = softmax_scaled(logits, bundle["temperature"])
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