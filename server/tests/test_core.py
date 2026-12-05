import pytest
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


def test_optional_soil_and_migration(tmp_path, monkeypatch):
    import sqlite3
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "PHOTO_DIR", tmp_path / "photos")
    # стара база із soil NOT NULL
    old = sqlite3.connect(tmp_path / "plants.db")
    old.execute("""CREATE TABLE measurements (id INTEGER PRIMARY KEY AUTOINCREMENT,
        device_id TEXT NOT NULL, created_at TEXT NOT NULL, temperature REAL NOT NULL,
        humidity REAL NOT NULL, soil REAL NOT NULL, soil_raw INTEGER NOT NULL,
        simulated INTEGER NOT NULL, photo TEXT, ai_status TEXT NOT NULL,
        ai_label TEXT, ai_category TEXT, ai_confidence REAL)""")
    old.execute("INSERT INTO measurements (device_id,created_at,temperature,humidity,soil,soil_raw,"
                "simulated,ai_status) VALUES ('a','t',1,2,3,4,0,'done')")
    old.commit(); old.close()
    record = dict(device_id="b", created_at="t", temperature=20, humidity=50, soil=None,
                  soil_raw=None, simulated=0, ai_status="pending")
    new_id = storage.add(record, b"\xff\xd8x")
    assert storage.get(new_id)["soil"] is None
    assert len(storage.all_rows()) == 2


def test_upload_without_soil_and_export(tmp_path, monkeypatch):
    import zipfile
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import main
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "PHOTO_DIR", tmp_path / "photos")
    monkeypatch.setattr(main, "API_KEY", "k")
    monkeypatch.setattr(main.ai, "model_available", lambda: False)
    client = TestClient(main.app)
    headers = {"Content-Type": "image/jpeg", "X-Device-Id": "cam-01", "X-Temperature": "20",
               "X-Humidity": "50", "X-Api-Key": "k", "X-Age-Seconds": "600"}
    response = client.post("/upload", content=b"\xff\xd8photo", headers=headers)
    assert response.status_code == 200
    assert client.get("/api/export").status_code == 401
    export = client.get("/api/export?key=k")
    assert export.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(export.content)).namelist()
    assert "data.csv" in names and "photos/1.jpg" in names
