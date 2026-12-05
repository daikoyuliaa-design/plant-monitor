"""Тимчасове сховище на SQLite.

Учасник №3 може замінити цей файл на свою базу даних,
зберігши назви функцій: add, set_ai, history, get.
"""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent / "data"))
PHOTO_DIR = DATA_DIR / "photos"
MAX_PHOTOS = int(os.getenv("MAX_PHOTOS", "300"))  # щоб не переповнити диск

SCHEMA = """
CREATE TABLE IF NOT EXISTS measurements (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id     TEXT    NOT NULL,
    created_at    TEXT    NOT NULL,
    temperature   REAL    NOT NULL,
    humidity      REAL    NOT NULL,
    soil          REAL,
    soil_raw      INTEGER,
    simulated     INTEGER NOT NULL,
    photo         TEXT,
    ai_status     TEXT    NOT NULL,
    ai_label      TEXT,
    ai_category   TEXT,
    ai_confidence REAL
)
"""


def _migrate(connection) -> None:
    """Старі бази мали soil NOT NULL: перебудовуємо таблицю, щоб ґрунт був необов'язковий."""
    info = {r["name"]: r for r in connection.execute("PRAGMA table_info(measurements)")}
    if not info.get("soil") or not info["soil"]["notnull"]:
        return
    with connection:
        connection.execute("ALTER TABLE measurements RENAME TO measurements_old")
        connection.execute(SCHEMA)
        connection.execute("INSERT INTO measurements SELECT * FROM measurements_old")
        connection.execute("DROP TABLE measurements_old")


@contextmanager
def _db():
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATA_DIR / "plants.db", timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(SCHEMA)
        _migrate(connection)
        with connection:  # commit або rollback
            yield connection
    finally:
        connection.close()


def add(record: dict, photo: bytes) -> int:
    with _db() as db:
        columns = ", ".join(record)
        marks = ", ".join("?" for _ in record)
        row_id = db.execute(
            f"INSERT INTO measurements ({columns}) VALUES ({marks})", list(record.values())
        ).lastrowid
        name = f"{row_id}.jpg"
        (PHOTO_DIR / name).write_bytes(photo)
        db.execute("UPDATE measurements SET photo = ? WHERE id = ?", (name, row_id))
        # Видаляємо старі фото, показники в таблиці залишаються
        old = db.execute(
            "SELECT id, photo FROM measurements WHERE photo IS NOT NULL "
            "ORDER BY id DESC LIMIT -1 OFFSET ?", (MAX_PHOTOS,)
        ).fetchall()
        for row in old:
            (PHOTO_DIR / row["photo"]).unlink(missing_ok=True)
            db.execute("UPDATE measurements SET photo = NULL WHERE id = ?", (row["id"],))
    return row_id


def set_ai(row_id: int, status: str, result: dict | None = None) -> None:
    result = result or {}
    with _db() as db:
        db.execute(
            "UPDATE measurements SET ai_status = ?, ai_label = ?, ai_category = ?, "
            "ai_confidence = ? WHERE id = ?",
            (status, result.get("label"), result.get("category"), result.get("confidence"), row_id),
        )


def history(device_id: str | None = None, limit: int = 50) -> list[dict]:
    query, args = "SELECT * FROM measurements", []
    if device_id:
        query += " WHERE device_id = ?"
        args.append(device_id)
    query += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    with _db() as db:
        return [dict(row) for row in db.execute(query, args)]


def get(row_id: int) -> dict | None:
    with _db() as db:
        row = db.execute("SELECT * FROM measurements WHERE id = ?", (row_id,)).fetchone()
    return dict(row) if row else None


def all_rows() -> list[dict]:
    with _db() as db:
        return [dict(row) for row in db.execute("SELECT * FROM measurements ORDER BY id")]
