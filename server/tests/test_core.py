import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import ai
import storage


def test_categories():
    assert ai.categorize("Tomato with Late Blight") == "fungal"
    assert ai.categorize("Cedar Apple Rust") == "fungal"
    assert ai.categorize("Healthy Tomato Plant") == "healthy"
    assert ai.categorize("Tomato with Bacterial Spot") == "bacterial"
    assert ai.categorize("Orange with Citrus Greening") == "bacterial"
    assert ai.categorize("Tomato Mosaic Virus") == "viral"
    assert ai.categorize("Tomato with Spider Mites or Two-spotted Spider Mite") == "pest"
    assert ai.categorize("Something new") == "other"


def test_preprocess_shape():
    buffer = io.BytesIO()
    Image.new("RGB", (800, 600), "green").save(buffer, "JPEG")
    meta = {"resize_shortest": 256, "crop": 224, "mean": [0.5] * 3, "std": [0.5] * 3}
    result = ai.preprocess(buffer.getvalue(), meta)
    assert result.shape == (1, 3, 224, 224)
    assert -1 <= result.min() and result.max() <= 1


def test_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "PHOTO_DIR", tmp_path / "photos")
    monkeypatch.setattr(storage, "MAX_PHOTOS", 2)
    record = dict(device_id="a", created_at="2026-01-01T00:00:00+00:00", temperature=20,
                  humidity=50, soil=10, soil_raw=3000, simulated=0, ai_status="pending")
    ids = [storage.add(record, b"\xff\xd8test") for _ in range(3)]
    assert storage.get(ids[0])["photo"] is None  # старе фото видалено
    storage.set_ai(ids[2], "done", {"label": "x", "category": "other", "confidence": 0.9})
    assert storage.history("a", 1)[0]["ai_label"] == "x"
    assert len(list((tmp_path / "photos").iterdir())) == 2


def test_storage_tables_are_linked(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "PHOTO_DIR", tmp_path / "photos")
    base = dict(created_at="2026-01-01T00:00:00+00:00", temperature=20, humidity=50,
                soil=10, soil_raw=3000, simulated=0, ai_status="no_model")
    first = storage.add(dict(base, device_id="a"), b"\xff\xd8x")
    storage.add(dict(base, device_id="a"), b"\xff\xd8x")
    storage.add(dict(base, device_id="b"), b"\xff\xd8x")
    assert len(storage.history("a", 50)) == 2 and len(storage.history("b", 50)) == 1
    assert storage.get(first)["ai_status"] == "no_model"
    assert storage.get(9999) is None
