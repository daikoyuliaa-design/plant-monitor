"""База даних на PostgreSQL (бібліотека psycopg 3).

Таблиці та зв'язки:

    plants  1 ──< devices  1 ──< measurements  1 ──1 photos  1 ──1 ai_results

- plants        рослини (назва, вид, місце)
- devices       пристрої ESP32-CAM; мають власний api_key_hash для автентифікації
- measurements  показники датчиків (температура, вологість повітря, вологість ґрунту)
- photos        саме фото (JPEG у колонці BYTEA) разом із показниками
- ai_results    результат AI для фото (статус, назва, категорія, впевненість)

Фото лежать у самій базі, тому після перезапуску чи нового деплою сервера
нічого не губиться, а запис і фото зберігаються в одній транзакції.

Підключення: змінна середовища DATABASE_URL, наприклад
    postgresql://user:password@host/dbname?sslmode=require

Публічні функції: add, set_ai, history, get, get_photo, all_rows,
                   set_device_api_key, verify_device_key, list_devices.
Формат відповіді збігається з docs/API.md.
"""
import hashlib
import os
import secrets
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

DATABASE_URL = os.getenv("DATABASE_URL", "")
DB_SCHEMA = os.getenv("DB_SCHEMA", "public")      # у тестах - окрема тимчасова схема
MAX_PHOTOS = int(os.getenv("MAX_PHOTOS", "300"))  # скільки останніх фото тримати в базі

SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS plants (
        id        BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        name      TEXT NOT NULL,
        species   TEXT,
        location  TEXT
    )""",
    """
    CREATE TABLE IF NOT EXISTS devices (
        id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        device_id    TEXT NOT NULL UNIQUE,    -- те, що пристрій шле в X-Device-Id
        name         TEXT,
        plant_id     BIGINT REFERENCES plants(id) ON DELETE SET NULL,
        api_key_hash TEXT                     -- SHA-256 хеш індивідуального ключа пристрою
    )""",
    "ALTER TABLE devices ADD COLUMN IF NOT EXISTS api_key_hash TEXT",
    """
    CREATE TABLE IF NOT EXISTS measurements (
        id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        device_pk   BIGINT NOT NULL REFERENCES devices(id),
        created_at  TIMESTAMPTZ NOT NULL,
        temperature DOUBLE PRECISION NOT NULL,
        humidity    DOUBLE PRECISION NOT NULL,
        soil        DOUBLE PRECISION,         -- NULL, якщо датчика ґрунту немає
        soil_raw    INTEGER,
        simulated   INTEGER NOT NULL DEFAULT 0
    )""",
    """
    CREATE TABLE IF NOT EXISTS photos (
        id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        measurement_id BIGINT NOT NULL UNIQUE REFERENCES measurements(id),
        file_name      TEXT,                  -- "12.jpg"; NULL, якщо старе фото прибрали
        data           BYTEA                  -- JPEG; NULL, якщо старе фото прибрали
    )""",
    """
    CREATE TABLE IF NOT EXISTS ai_results (
        id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        photo_id    BIGINT NOT NULL UNIQUE REFERENCES photos(id),
        status      TEXT NOT NULL,            -- pending, done, no_model, error
        label       TEXT,
        category    TEXT,                     -- healthy, fungal, bacterial, viral, pest, other, uncertain
        confidence  DOUBLE PRECISION
    )""",
    "CREATE INDEX IF NOT EXISTS idx_measurements_device ON measurements(device_pk, id DESC)",
]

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

_lock = threading.Lock()
_ready: set[str] = set()  # схеми, у яких таблиці вже створені в цьому процесі


def _use_schema(connection) -> None:
    """Вибирає схему лише на час поточної транзакції (працює і через пулер)."""
    connection.execute(
        sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(DB_SCHEMA)))


def _ensure_schema(connection) -> None:
    """Створює таблиці один раз за процес в окремій транзакції з власним commit.

    Advisory lock захищає від гонки двох процесів, що стартують одночасно."""
    if DB_SCHEMA in _ready:
        return
    with _lock:
        if DB_SCHEMA in _ready:
            return
        if DB_SCHEMA != "public":
            connection.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(DB_SCHEMA)))
        _use_schema(connection)
        connection.execute("SELECT pg_advisory_xact_lock(727001)")
        for statement in SCHEMA:
            connection.execute(statement)
        connection.commit()
        _ready.add(DB_SCHEMA)


@contextmanager
def _db():
    """З'єднання з однією транзакцією: commit при успіху, rollback при помилці."""
    if not DATABASE_URL:
        raise RuntimeError(
            "Не задано DATABASE_URL (рядок підключення до PostgreSQL). "
            "Див. розділ про базу даних у README.")
    # prepare_threshold=None: працює і через пулер (pgbouncer) хмарних провайдерів
    with psycopg.connect(DATABASE_URL, row_factory=dict_row, prepare_threshold=None,
                         connect_timeout=15) as connection:
        _ensure_schema(connection)   # створення таблиць комітиться окремо
        _use_schema(connection)      # нова транзакція для самої роботи
        yield connection


def _clean(row: dict) -> dict:
    """Час віддаємо рядком ISO (UTC), як і раніше в docs/API.md."""
    created = row.get("created_at")
    if isinstance(created, datetime):
        row["created_at"] = created.astimezone(timezone.utc).isoformat(timespec="seconds")
    return row


def hash_api_key(raw_key: str) -> str:
    """Повертає SHA-256 хеш ключа для безпечного зберігання в БД."""
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def set_device_api_key(device_id: str, raw_key: str, name: str | None = None) -> None:
    """Реєструє пристрій або оновлює його індивідуальний API-ключ."""
    clean_id = device_id.strip()
    if not clean_id:
        raise ValueError("device_id не може бути порожнім")
    if not raw_key.strip():
        raise ValueError("raw_key не може бути порожнім")
    key_hash = hash_api_key(raw_key)
    with _db() as db:
        db.execute(
            "INSERT INTO devices (device_id, name, api_key_hash) VALUES (%s, %s, %s) "
            "ON CONFLICT (device_id) DO UPDATE SET "
            "api_key_hash = EXCLUDED.api_key_hash, "
            "name = COALESCE(EXCLUDED.name, devices.name)",
            (clean_id, name or clean_id, key_hash),
        )


def verify_device_key(device_id: str, provided_key: str) -> bool | None:
    """Перевіряє індивідуальний ключ пристрою.

    Повертає:
    - True: пристрій має власний ключ у БД і він збігається;
    - False: пристрій має власний ключ у БД, але переданий ключ невірний;
    - None: пристрій ще не має власного ключа в БД (перехідний режим).
    """
    with _db() as db:
        row = db.execute(
            "SELECT api_key_hash FROM devices WHERE device_id = %s",
            (device_id,),
        ).fetchone()
    if row is None or not row["api_key_hash"]:
        return None
    if not provided_key:
        return False
    return secrets.compare_digest(hash_api_key(provided_key), row["api_key_hash"])


def list_devices() -> list[dict]:
    """Повертає список пристроїв без розкриття хешів ключів."""
    with _db() as db:
        rows = db.execute(
            "SELECT id, device_id, name, (api_key_hash IS NOT NULL) AS has_api_key "
            "FROM devices ORDER BY id"
        ).fetchall()
    return list(rows)


def add(record: dict, photo: bytes) -> int:
    """Зберігає показники, фото і запис AI в одній транзакції. Повертає id вимірювання."""
    with _db() as db:
        # Upsert: безпечно, навіть якщо два запити створюють той самий пристрій одночасно
        device_pk = db.execute(
            "INSERT INTO devices (device_id, name) VALUES (%s, %s) "
            "ON CONFLICT (device_id) DO UPDATE SET device_id = EXCLUDED.device_id "
            "RETURNING id",
            (record["device_id"], record["device_id"]),
        ).fetchone()["id"]

        row_id = db.execute(
            "INSERT INTO measurements "
            "(device_pk, created_at, temperature, humidity, soil, soil_raw, simulated) "
            "VALUES (%s, %s::timestamptz, %s, %s, %s, %s, %s) RETURNING id",
            (device_pk, record["created_at"], record["temperature"], record["humidity"],
             record.get("soil"), record.get("soil_raw"), record.get("simulated", 0)),
        ).fetchone()["id"]

        photo_id = db.execute(
            "INSERT INTO photos (measurement_id, file_name, data) VALUES (%s, %s, %s) "
            "RETURNING id",
            (row_id, f"{row_id}.jpg", photo),
        ).fetchone()["id"]

        db.execute(
            "INSERT INTO ai_results (photo_id, status) VALUES (%s, %s)",
            (photo_id, record.get("ai_status", "pending")),
        )

        # Лишаємо лише MAX_PHOTOS останніх фото; показники в таблиці залишаються
        db.execute(
            "UPDATE photos SET data = NULL, file_name = NULL "
            "WHERE data IS NOT NULL AND id NOT IN ("
            "  SELECT id FROM photos WHERE data IS NOT NULL ORDER BY id DESC LIMIT %s)",
            (MAX_PHOTOS,),
        )
    return row_id


def set_ai(row_id: int, status: str, result: dict | None = None) -> None:
    """Записує результат AI для вимірювання row_id."""
    result = result or {}
    with _db() as db:
        db.execute(
            "UPDATE ai_results SET status = %s, label = %s, category = %s, confidence = %s "
            "WHERE photo_id = (SELECT id FROM photos WHERE measurement_id = %s)",
            (status, result.get("label"), result.get("category"),
             result.get("confidence"), row_id),
        )


def history(device_id: str | None = None, limit: int = 50) -> list[dict]:
    """Останні записи, нові спочатку."""
    query, args = SELECT, []
    if device_id:
        query += " WHERE d.device_id = %s"
        args.append(device_id)
    query += " ORDER BY m.id DESC LIMIT %s"
    args.append(limit)
    with _db() as db:
        return [_clean(row) for row in db.execute(query, args).fetchall()]


def get(row_id: int) -> dict | None:
    with _db() as db:
        row = db.execute(SELECT + " WHERE m.id = %s", (row_id,)).fetchone()
    return _clean(row) if row else None


def get_photo(row_id: int) -> bytes | None:
    """JPEG-байти фото для вимірювання row_id (None, якщо фото немає або його прибрали)."""
    with _db() as db:
        row = db.execute(
            "SELECT data FROM photos WHERE measurement_id = %s", (row_id,)).fetchone()
    return bytes(row["data"]) if row and row["data"] is not None else None


def all_rows() -> list[dict]:
    with _db() as db:
        return [_clean(row) for row in db.execute(SELECT + " ORDER BY m.id").fetchall()]