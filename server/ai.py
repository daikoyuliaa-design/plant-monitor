"""AI-аналіз фото листя (модель MobileNetV2 у форматі ONNX)."""
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).parent / "models"))
# Якщо впевненість нижча за поріг, чесно кажемо "не впевнені".
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.6"))

_lock = threading.Lock()
_session = None
_meta = None

FUNGAL_WORDS = (
    "scab", "black rot", "rust", "powdery mildew", "cercospora",
    "northern leaf blight", "esca", "isariopsis", "early blight",
    "late blight",  # збудник - ооміцет (грибоподібний організм)
    "leaf mold", "septoria", "target spot", "leaf scorch",
)


def model_available() -> bool:
    return (MODEL_DIR / "plant.onnx").is_file() and (MODEL_DIR / "labels.json").is_file()


def categorize(label: str) -> str:
    """Перетворює назву класу моделі на загальну категорію."""
    text = label.lower().replace("_", " ")
    if "healthy" in text:
        return "healthy"
    if "bacterial" in text or "greening" in text:
        return "bacterial"
    if "virus" in text:
        return "viral"
    if "mite" in text:
        return "pest"
    if any(word in text for word in FUNGAL_WORDS):
        return "fungal"
    return "other"


def preprocess(image_bytes: bytes, meta: dict) -> np.ndarray:
    """Готує фото так само, як під час навчання моделі: resize, crop, нормалізація."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    short, crop = meta["resize_shortest"], meta["crop"]
    scale = short / min(image.size)
    width = max(crop, int(image.width * scale))
    height = max(crop, int(image.height * scale))
    image = image.resize((width, height), Image.BILINEAR)
    left, top = (width - crop) // 2, (height - crop) // 2
    image = image.crop((left, top, left + crop, top + crop))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array(meta["mean"], np.float32)) / np.array(meta["std"], np.float32)
    return array.transpose(2, 0, 1)[None].astype(np.float32)  # [1, 3, H, W]


def _load():
    global _session, _meta
    with _lock:
        if _session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1  # слабкий безкоштовний сервер
            _meta = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
            _session = ort.InferenceSession(
                str(MODEL_DIR / "plant.onnx"), options, providers=["CPUExecutionProvider"]
            )
    return _session, _meta


def analyze(image_bytes: bytes) -> dict:
    """Повертає назву класу, категорію та впевненість моделі."""
    session, meta = _load()
    logits = session.run(None, {session.get_inputs()[0].name: preprocess(image_bytes, meta)})[0][0]
    exp = np.exp(logits - logits.max())
    probabilities = exp / exp.sum()
    best = int(probabilities.argmax())
    confidence = float(probabilities[best])
    label = meta["labels"][best]
    category = categorize(label) if confidence >= MIN_CONFIDENCE else "uncertain"
    return {"label": label, "category": category, "confidence": round(confidence, 4)}
