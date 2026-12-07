"""База даних на SQLite (стандартний модуль sqlite3, без додаткових бібліотек).

Таблиці та зв'язки:

    plants  1 ──< devices  1 ──< measurements  1 ──1 photos  1 ──1 ai_results

- plants        рослини (назва, вид, місце)
- devices       пристрої ESP32-CAM; створюються автоматично при першому /upload
- measurements  показники датчиків (температура, вологість повітря, вологість ґрунту)
- photos        фото, зроблене разом з показниками
- ai_results    результат AI для фото (статус, назва, категорія, впевненість)

Публічні функції: add, set_ai, history, get. Назви й формат відповіді
збігаються з docs/API.md, тому main.py змінювати не потрібно.
"""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent / "data"))
PHOTO_DIR = DATA_DIR / "photos"
MAX_PHOTOS = int(os.getenv("MAX_PHOTOS", "300"))  # щоб не переповнити диск

SCHEMA = """
CREATE TABLE IF NOT EXISTS plants (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    species     TEXT,
    location    TEXT
);

CREATE TABLE IF NOT EXISTS devices (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id   TEXT NOT NULL UNIQUE,      -- те, що пристрій шле в X-Device-Id
    name        TEXT,
    plant_id    INTEGER REFERENCES plants(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS measurements (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    device_pk   INTEGER NOT NULL REFERENCES devices(id),
    created_at  TEXT    NOT NULL,          -- ISO, UTC
    temperature REAL    NOT NULL,
    humidity    REAL    NOT NULL,
    soil        REAL    NOT NULL,
    soil_raw    INTEGER NOT NULL,
    simulated   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS photos (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    measurement_id  INTEGER NOT NULL UNIQUE REFERENCES measurements(id),
    file_name       TEXT                   -- NULL, якщо старе фото видалили з диска
);

CREATE TABLE IF NOT EXISTS ai_results (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id    INTEGER NOT NULL UNIQUE REFERENCES photos(id),
    status      TEXT NOT NULL,             -- pending, done, no_model, error
    label       TEXT,
    category    TEXT,                      -- healthy, fungal, bacterial, viral, pest, other, uncertain
    confidence  REAL
);

CREATE INDEX IF NOT EXISTS idx_measurements_device ON measurements(device_pk, id DESC);
"""

# Один запит збирає плоский запис у форматі з docs/API.md
SELECT = """
SELECT m.id                AS id,
       d.device_id         AS device_id,
       m.created_at        AS created_at,
       m.temperature       AS temperature,
       m.humidity          AS humidity,
       m.soil              AS soil,
       m.soil_raw          AS soil_raw,
       m.simulated         AS simulated,
       p.file_name         AS photo,
       a.status            AS ai_status,
       a.label             AS ai_label,
       a.category          AS ai_category,
       a.confidence        AS ai_confidence
FROM measurements m
JOIN devices d            ON d.id = m.device_pk
LEFT JOIN photos p        ON p.measurement_id = m.id
LEFT JOIN ai_results a    ON a.photo_id = p.id
"""


@contextmanager
def _db():
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATA_DIR / "plants.db", timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
        with connection:  # commit або rollback
            yield connection
    finally:
        connection.close()


def add(record: dict, photo: bytes) -> int:
    """Зберігає показники, фото і запис AI. Повертає id вимірювання."""
    stale_files = []
    new_file = None
    try:
        with _db() as db:
            device = db.execute(
                "SELECT id FROM devices WHERE device_id = ?", (record["device_id"],)
            ).fetchone()
            if device:
                device_pk = device["id"]
            else:
                device_pk = db.execute(
                    "INSERT INTO devices (device_id, name) VALUES (?, ?)",
                    (record["device_id"], record["device_id"]),
                ).lastrowid

            row_id = db.execute(
                "INSERT INTO measurements "
                "(device_pk, created_at, temperature, humidity, soil, soil_raw, simulated) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (device_pk, record["created_at"], record["temperature"], record["humidity"],
                 record["soil"], record["soil_raw"], record.get("simulated", 0)),
            ).lastrowid

            name = f"{row_id}.jpg"
            new_file = PHOTO_DIR / name
            new_file.write_bytes(photo)
            photo_id = db.execute(
                "INSERT INTO photos (measurement_id, file_name) VALUES (?, ?)", (row_id, name)
            ).lastrowid
            db.execute(
                "INSERT INTO ai_results (photo_id, status) VALUES (?, ?)",
                (photo_id, record.get("ai_status", "pending")),
            )

            # Старі фото лише позначаємо в базі, а з диска видалимо після коміту
            old = db.execute(
                "SELECT id, file_name FROM photos WHERE file_name IS NOT NULL "
                "ORDER BY id DESC LIMIT -1 OFFSET ?", (MAX_PHOTOS,)
            ).fetchall()
            for item in old:
                stale_files.append(PHOTO_DIR / item["file_name"])
                db.execute("UPDATE photos SET file_name = NULL WHERE id = ?", (item["id"],))
    except Exception:
        # Транзакція відкотилась: прибираємо фото, на яке немає запису в базі
        if new_file is not None:
            new_file.unlink(missing_ok=True)
        raise

    for path in stale_files:
        path.unlink(missing_ok=True)
    return row_id

def set_ai(row_id: int, status: str, result: dict | None = None) -> None:
    """Записує результат AI для вимірювання row_id."""
    result = result or {}
    with _db() as db:
        db.execute(
            "UPDATE ai_results SET status = ?, label = ?, category = ?, confidence = ? "
            "WHERE photo_id = (SELECT id FROM photos WHERE measurement_id = ?)",
            (status, result.get("label"), result.get("category"),
             result.get("confidence"), row_id),
        )

def history(device_id: str | None = None, limit: int = 50) -> list[dict]:
    """Останні записи, нові спочатку."""
    query, args = SELECT, []
    if device_id:
        query += " WHERE d.device_id = ?"
        args.append(device_id)
    query += " ORDER BY m.id DESC LIMIT ?"
    args.append(limit)
    with _db() as db:
        return [dict(row) for row in db.execute(query, args)]


def get(row_id: int) -> dict | None:
    with _db() as db:
        row = db.execute(SELECT + " WHERE m.id = ?", (row_id,)).fetchone()
    return dict(row) if row else None