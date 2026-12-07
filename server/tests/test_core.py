import io
import os
import sys
import uuid
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import ai
import storage


@pytest.fixture
def pg(monkeypatch):
    """Порожня тимчасова схема в PostgreSQL. Потрібна змінна TEST_DATABASE_URL.

    Тест працює в окремій схемі і видаляє її в кінці, тож основні дані
    в тій самій базі не зачіпаються."""
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Задайте TEST_DATABASE_URL, щоб перевірити роботу з PostgreSQL")
    schema = "test_" + uuid.uuid4().hex[:12]
    monkeypatch.setattr(storage, "DATABASE_URL", url)
    monkeypatch.setattr(storage, "DB_SCHEMA", schema)
    yield schema
    import psycopg
    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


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


def test_storage(pg, monkeypatch):
    monkeypatch.setattr(storage, "MAX_PHOTOS", 2)
    record = dict(device_id="a", created_at="2026-01-01T00:00:00+00:00", temperature=20,
                  humidity=50, soil=10, soil_raw=3000, simulated=0, ai_status="pending")
    ids = [storage.add(record, b"\xff\xd8test") for _ in range(3)]
    assert storage.get(ids[0])["photo"] is None       # старе фото прибрано
    assert storage.get_photo(ids[0]) is None
    assert storage.get_photo(ids[2]) == b"\xff\xd8test"
    storage.set_ai(ids[2], "done", {"label": "x", "category": "other", "confidence": 0.9})
    assert storage.history("a", 1)[0]["ai_label"] == "x"
    assert storage.get(ids[2])["created_at"] == "2026-01-01T00:00:00+00:00"


def test_storage_tables_are_linked(pg):
    base = dict(created_at="2026-01-01T00:00:00+00:00", temperature=20, humidity=50,
                soil=10, soil_raw=3000, simulated=0, ai_status="no_model")
    first = storage.add(dict(base, device_id="a"), b"\xff\xd8x")
    storage.add(dict(base, device_id="a"), b"\xff\xd8x")
    storage.add(dict(base, device_id="b"), b"\xff\xd8x")
    assert len(storage.history("a", 50)) == 2 and len(storage.history("b", 50)) == 1
    assert storage.get(first)["ai_status"] == "no_model"
    assert storage.get(9999) is None


def test_soil_is_optional(pg):
    record = dict(device_id="a", created_at="2026-01-01T00:00:00+00:00", temperature=20,
                  humidity=50, simulated=0, ai_status="pending")   # без soil і soil_raw
    row = storage.get(storage.add(record, b"\xff\xd8x"))
    assert row["soil"] is None and row["soil_raw"] is None


def test_add_is_atomic(pg):
    broken = dict(device_id="a", created_at="2026-01-01T00:00:00+00:00", temperature=20,
                  simulated=0, ai_status="pending")                # немає humidity
    with pytest.raises(KeyError):
        storage.add(broken, b"\xff\xd8x")
    assert storage.history(None, 50) == []


def test_decide_uncertain_when_not_confident_or_close_second():
    import numpy as np
    labels = ["Healthy Tomato Plant", "Tomato with Early Blight", "Tomato with Late Blight"]
    sure = ai.decide(np.array([0.05, 0.9, 0.05]), labels)
    assert sure["category"] == "fungal" and sure["label"] == "Tomato with Early Blight"
    low = ai.decide(np.array([0.3, 0.5, 0.2]), labels)           # впевненість < порогу
    assert low["category"] == "uncertain"
    close = ai.decide(np.array([0.05, 0.40, 0.55]), labels)      # другий клас надто близько
    assert close["category"] == "uncertain"
    assert len(sure["top3"]) == 3


def test_probabilities_tta_with_fake_session():
    import numpy as np

    class FakeInput:
        name = "pixel_values"

    class FakeSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _, feed):
            n = feed["pixel_values"].shape[0]
            return [np.tile(np.array([[0.0, 5.0, 0.0]], np.float32), (n, 1))]

    meta = {"resize_shortest": 256, "crop": 224, "mean": [0.5] * 3, "std": [0.5] * 3}
    buffer = io.BytesIO()
    Image.new("RGB", (320, 240), "green").save(buffer, "JPEG")
    probs = ai._probabilities(FakeSession(), meta, buffer.getvalue())
    assert probs.shape == (3,) and abs(probs.sum() - 1) < 1e-5 and probs.argmax() == 1