"""AI-аналіз фото листя (модель MobileNetV2 у форматі ONNX)."""
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).parent / "models"))
# Модель навчена на PlantVillage (листки овочів і плодових), а в реальній теплиці
# кадри інші. Тому діагноз показуємо лише тоді, коли модель впевнена і чітко
# відрізняє найімовірніший клас від другого. Інакше категорія = "uncertain".
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.7"))
# Мінімальний відрив між 1-м і 2-м класом (частки одиниці)
MIN_MARGIN = float(os.getenv("MIN_MARGIN", "0.2"))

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


def _probabilities(session, meta, image_bytes: bytes) -> np.ndarray:
    """Імовірності класів, усереднені за кадром і його дзеркальним відбиттям (TTA)."""
    batch = preprocess(image_bytes, meta)
    batch = np.concatenate([batch, batch[:, :, :, ::-1]], axis=0).astype(np.float32)
    batch = np.ascontiguousarray(batch)
    name = session.get_inputs()[0].name
    # Модель, експортована з фіксованим batch=1, обробляємо по одному кадру
    try:
        logits = session.run(None, {name: batch})[0]
    except Exception:
        logits = np.concatenate(
            [session.run(None, {name: batch[i:i + 1]})[0] for i in range(len(batch))]
        )
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(axis=1, keepdims=True)).mean(axis=0)


def decide(probabilities: np.ndarray, labels: list[str]) -> dict:
    """Перетворює імовірності на відповідь. Окремо від ONNX, щоб легко тестувати."""
    order = probabilities.argsort()[::-1]
    best, second = int(order[0]), int(order[1])
    confidence = float(probabilities[best])
    margin = confidence - float(probabilities[second])
    label = labels[best]
    sure = confidence >= MIN_CONFIDENCE and margin >= MIN_MARGIN
    return {
        "label": label,
        "category": categorize(label) if sure else "uncertain",
        "confidence": round(confidence, 4),
        "margin": round(margin, 4),
        "top3": [(labels[int(i)], round(float(probabilities[int(i)]), 4)) for i in order[:3]],
    }


def analyze(image_bytes: bytes) -> dict:
    """Повертає назву класу, категорію, впевненість моделі та топ-3 варіанти."""
    session, meta = _load()
    return decide(_probabilities(session, meta, image_bytes), meta["labels"])
