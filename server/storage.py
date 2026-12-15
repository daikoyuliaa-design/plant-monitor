"""База даних на PostgreSQL (бібліотека psycopg 3).

Таблиці та зв'язки:

    plants  1 ──< devices  1 ──< measurements  1 ──1 photos  1 ──1 ai_results
                     │
                     └──< user_devices >── bot_alert_log

- plants         рослини (назва, вид, місце)
- devices        пристрої ESP32-CAM з індивідуальними ключами та PIN-кодом прив'язки
- user_devices   прив'язка Telegram chat_id до конкретних камер (multi-tenancy)
- bot_alert_log  журнал надісланих сповіщень бота (замість тимчасового bot_state.json)
- measurements   показники датчиків
- photos         фото (JPEG у BYTEA) з лімітом зберігання на кожен пристрій окремо
- ai_results     результат AI для фото

Підключення: змінна середовища DATABASE_URL.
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
DB_SCHEMA = os.getenv("DB_SCHEMA", "public")
MAX_PHOTOS = int(os.getenv("MAX_PHOTOS_PER_DEVICE", os.getenv("MAX_PHOTOS", "100")))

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
        id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        device_id       TEXT NOT NULL UNIQUE,
        name            TEXT,
        plant_id        BIGINT REFERENCES plants(id) ON DELETE SET NULL,
        api_key_hash    TEXT,
        pair_code_hash  TEXT,
        read_token_hash TEXT
    )""",
    "ALTER TABLE devices ADD COLUMN IF NOT EXISTS api_key_hash TEXT",
    "ALTER TABLE devices ADD COLUMN IF NOT EXISTS pair_code_hash TEXT",
    "ALTER TABLE devices ADD COLUMN IF NOT EXISTS read_token_hash TEXT",
    """
    CREATE TABLE IF NOT EXISTS measurements (
        id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        device_pk   BIGINT NOT NULL REFERENCES devices(id),
        created_at  TIMESTAMPTZ NOT NULL,
        temperature DOUBLE PRECISION NOT NULL,
        humidity    DOUBLE PRECISION NOT NULL,
        soil        DOUBLE PRECISION,
        soil_raw    INTEGER,
        simulated   INTEGER NOT NULL DEFAULT 0
    )""",
    """
    CREATE TABLE IF NOT EXISTS photos (
        id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        measurement_id BIGINT NOT NULL UNIQUE REFERENCES measurements(id),
        file_name      TEXT,
        data           BYTEA
    )""",
    """
    CREATE TABLE IF NOT EXISTS ai_results (
        id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        photo_id    BIGINT NOT NULL UNIQUE REFERENCES photos(id),
        status      TEXT NOT NULL,
        label       TEXT,
        category    TEXT,
        confidence  DOUBLE PRECISION
    )""",
    """
    CREATE TABLE IF NOT EXISTS user_devices (
        id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        chat_id         BIGINT NOT NULL,
        device_pk       BIGINT NOT NULL REFERENCES devices(id) ON DELETE CASCADE,
        subscribed      BOOLEAN NOT NULL DEFAULT TRUE,
        offline_alerted BOOLEAN NOT NULL DEFAULT FALSE,
        paired_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        UNIQUE (chat_id, device_pk)
    )""",
    """
    CREATE TABLE IF NOT EXISTS bot_alert_log (
        chat_id        BIGINT NOT NULL,
        measurement_id BIGINT NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
        alert_type     TEXT NOT NULL DEFAULT 'disease',
        created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (chat_id, measurement_id, alert_type)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_measurements_device ON measurements(device_pk, id DESC)",
    "CREATE INDEX IF NOT EXISTS idx_user_devices_chat ON user_devices(chat_id)",
]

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
_ready: set[str] = set()


def _use_schema(connection) -> None:
    connection.execute(
        sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(DB_SCHEMA))
    )


def _ensure_schema(connection) -> None:
    if DB_SCHEMA in _ready:
        return
    with _lock:
        if DB_SCHEMA in _ready:
            return
        if DB_SCHEMA != "public":
            connection.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(DB_SCHEMA))
            )
        _use_schema(connection)
        connection.execute("SELECT pg_advisory_xact_lock(727001)")
        for statement in SCHEMA:
            connection.execute(statement)
        connection.commit()
        _ready.add(DB_SCHEMA)


@contextmanager
def _db():
    if not DATABASE_URL:
        raise RuntimeError(
            "Не задано DATABASE_URL (рядок підключення до PostgreSQL)."
        )
    with psycopg.connect(
        DATABASE_URL, row_factory=dict_row, prepare_threshold=None, connect_timeout=15
    ) as connection:
        _ensure_schema(connection)
        _use_schema(connection)
        yield connection


def _clean(row: dict) -> dict:
    created = row.get("created_at")
    if isinstance(created, datetime):
        row["created_at"] = created.astimezone(timezone.utc).isoformat(timespec="seconds")
    return row


def hash_secret(raw_value: str) -> str:
    return hashlib.sha256(raw_value.strip().encode("utf-8")).hexdigest()


# ---------- Керування ключами та пристроями ----------

def set_device_credentials(
    device_id: str,
    api_key: str | None = None,
    pair_code: str | None = None,
    read_token: str | None = None,
    name: str | None = None,
) -> None:
    """Реєструє пристрій або оновлює його ключі (API_KEY, PIN для бота, токен читання)."""
    clean_id = device_id.strip()
    if not clean_id:
        raise ValueError("device_id не може бути порожнім")

    api_hash = hash_secret(api_key) if api_key else None
    pair_hash = hash_secret(pair_code) if pair_code else None
    read_hash = hash_secret(read_token) if read_token else None

    with _db() as db:
        db.execute(
            """
            INSERT INTO devices (device_id, name, api_key_hash, pair_code_hash, read_token_hash)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (device_id) DO UPDATE SET
                name = COALESCE(EXCLUDED.name, devices.name),
                api_key_hash = COALESCE(EXCLUDED.api_key_hash, devices.api_key_hash),
                pair_code_hash = COALESCE(EXCLUDED.pair_code_hash, devices.pair_code_hash),
                read_token_hash = COALESCE(EXCLUDED.read_token_hash, devices.read_token_hash)
            """,
            (clean_id, name or clean_id, api_hash, pair_hash, read_hash),
        )


def set_device_api_key(device_id: str, raw_key: str, name: str | None = None) -> None:
    set_device_credentials(device_id, api_key=raw_key, name=name)


def verify_device_key(device_id: str, provided_key: str) -> bool | None:
    """Перевіряє X-Api-Key пристрою при POST /upload."""
    with _db() as db:
        row = db.execute(
            "SELECT api_key_hash FROM devices WHERE device_id = %s",
            (device_id,),
        ).fetchone()
    if row is None or not row["api_key_hash"]:
        return None
    if not provided_key:
        return False
    return secrets.compare_digest(hash_secret(provided_key), row["api_key_hash"])


def verify_device_read_token(device_id: str, provided_token: str) -> bool:
    """Перевіряє токен читання конкретного пристрою для GET-запитів."""
    if not device_id or not provided_token:
        return False
    with _db() as db:
        row = db.execute(
            "SELECT read_token_hash FROM devices WHERE device_id = %s",
            (device_id,),
        ).fetchone()
    if row is None or not row["read_token_hash"]:
        return False
    return secrets.compare_digest(hash_secret(provided_token), row["read_token_hash"])


def get_photo_device_id(row_id: int) -> str | None:
    """Повертає device_id власника вимірювання row_id."""
    with _db() as db:
        row = db.execute(
            """
            SELECT d.device_id
            FROM measurements m
            JOIN devices d ON d.id = m.device_pk
            WHERE m.id = %s
            """,
            (row_id,),
        ).fetchone()
    return row["device_id"] if row else None


def list_devices() -> list[dict]:
    with _db() as db:
        rows = db.execute(
            """
            SELECT id,
                   device_id,
                   name,
                   (api_key_hash IS NOT NULL) AS has_api_key,
                   (pair_code_hash IS NOT NULL) AS has_pair_code,
                   (read_token_hash IS NOT NULL) AS has_read_token
            FROM devices
            ORDER BY id
            """
        ).fetchall()
    return list(rows)


# ---------- Вимірювання, фото та AI ----------

def add(record: dict, photo: bytes) -> int:
    """Зберігає показники, фото і запис AI в одній транзакції."""
    with _db() as db:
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
            (
                device_pk,
                record["created_at"],
                record["temperature"],
                record["humidity"],
                record.get("soil"),
                record.get("soil_raw"),
                record.get("simulated", 0),
            ),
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

        # Очищення старих фото ОКРЕМО для кожного device_pk (через віконну функцію)
        db.execute(
            """
            WITH ranked AS (
                SELECT p.id,
                       ROW_NUMBER() OVER (PARTITION BY m.device_pk ORDER BY m.id DESC) AS rn
                FROM photos p
                JOIN measurements m ON m.id = p.measurement_id
                WHERE p.data IS NOT NULL
            )
            UPDATE photos
            SET data = NULL, file_name = NULL
            WHERE id IN (SELECT id FROM ranked WHERE rn > %s)
            """,
            (MAX_PHOTOS,),
        )
    return row_id


def set_ai(row_id: int, status: str, result: dict | None = None) -> None:
    result = result or {}
    with _db() as db:
        db.execute(
            "UPDATE ai_results SET status = %s, label = %s, category = %s, confidence = %s "
            "WHERE photo_id = (SELECT id FROM photos WHERE measurement_id = %s)",
            (
                status,
                result.get("label"),
                result.get("category"),
                result.get("confidence"),
                row_id,
            ),
        )


def history(device_id: str | None = None, limit: int = 50) -> list[dict]:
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
    with _db() as db:
        row = db.execute(
            "SELECT data FROM photos WHERE measurement_id = %s", (row_id,)
        ).fetchone()
    return bytes(row["data"]) if row and row["data"] is not None else None


def all_rows() -> list[dict]:
    with _db() as db:
        return [_clean(row) for row in db.execute(SELECT + " ORDER BY m.id").fetchall()]


# ---------- Multi-tenancy та стан бота в PostgreSQL ----------

def pair_user_device(chat_id: int, device_id: str, pair_code: str) -> tuple[bool, str]:
    """Прив'язує Telegram chat_id до пристрою за PIN-кодом."""
    clean_id = device_id.strip()
    clean_code = pair_code.strip()
    if not clean_id or not clean_code:
        return False, "Вкажіть ID пристрою та PIN-код."

    with _db() as db:
        dev = db.execute(
            "SELECT id, name, pair_code_hash FROM devices WHERE device_id = %s",
            (clean_id,),
        ).fetchone()
        if dev is None or not dev["pair_code_hash"]:
            return False, "Пристрій не знайдено або для нього не задано PIN-код активації."
        if not secrets.compare_digest(hash_secret(clean_code), dev["pair_code_hash"]):
            return False, "Невірний PIN-код для цього пристрою."

        db.execute(
            """
            INSERT INTO user_devices (chat_id, device_pk, subscribed, offline_alerted)
            VALUES (%s, %s, TRUE, FALSE)
            ON CONFLICT (chat_id, device_pk) DO UPDATE SET
                subscribed = TRUE,
                offline_alerted = FALSE
            """,
            (chat_id, dev["id"]),
        )
        # Позначаємо вже існуючі завершені вимірювання як переглянуті, щоб не спамити старим
        db.execute(
            """
            INSERT INTO bot_alert_log (chat_id, measurement_id, alert_type)
            SELECT %s, m.id, 'disease'
            FROM measurements m
            JOIN photos p ON p.measurement_id = m.id
            JOIN ai_results a ON a.photo_id = p.id
            WHERE m.device_pk = %s AND a.status = 'done'
            ON CONFLICT DO NOTHING
            """,
            (chat_id, dev["id"]),
        )
    label = dev["name"] or clean_id
    return True, f"Пристрій {clean_id} ({label}) успішно підключено!"


def unpair_user_device(chat_id: int, device_id: str) -> bool:
    with _db() as db:
        res = db.execute(
            """
            DELETE FROM user_devices
            WHERE chat_id = %s
              AND device_pk = (SELECT id FROM devices WHERE device_id = %s)
            """,
            (chat_id, device_id.strip()),
        )
    return res.rowcount > 0


def get_user_devices(chat_id: int) -> list[dict]:
    with _db() as db:
        rows = db.execute(
            """
            SELECT d.device_id, d.name, ud.subscribed, ud.offline_alerted, ud.paired_at
            FROM user_devices ud
            JOIN devices d ON d.id = ud.device_pk
            WHERE ud.chat_id = %s
            ORDER BY ud.id
            """,
            (chat_id,),
        ).fetchall()
    return list(rows)


def set_user_subscription(chat_id: int, subscribed: bool) -> int:
    with _db() as db:
        res = db.execute(
            "UPDATE user_devices SET subscribed = %s WHERE chat_id = %s",
            (subscribed, chat_id),
        )
    return res.rowcount


def collect_bot_notifications(offline_minutes: int = 45) -> list[dict]:
    """Збирає нові AI-сповіщення та події втрати/відновлення зв'язку для всіх підписників."""
    alert_categories = ("fungal", "bacterial", "viral", "pest")
    events: list[dict] = []

    with _db() as db:
        # 1. Нові ознаки хвороб на фото (з фіксацією в bot_alert_log)
        disease_rows = db.execute(
            """
            SELECT ud.chat_id,
                   d.device_id,
                   d.name AS device_name,
                   m.id AS measurement_id,
                   m.created_at,
                   p.file_name AS photo,
                   a.status AS ai_status,
                   a.label AS ai_label,
                   a.category AS ai_category,
                   a.confidence AS ai_confidence
            FROM user_devices ud
            JOIN devices d ON d.id = ud.device_pk
            JOIN measurements m ON m.device_pk = d.id
            JOIN photos p ON p.measurement_id = m.id
            JOIN ai_results a ON a.photo_id = p.id
            WHERE ud.subscribed = TRUE
              AND a.status = 'done'
              AND a.category = ANY(%s)
              AND NOT EXISTS (
                  SELECT 1 FROM bot_alert_log bal
                  WHERE bal.chat_id = ud.chat_id
                    AND bal.measurement_id = m.id
                    AND bal.alert_type = 'disease'
              )
            ORDER BY m.id ASC
            """,
            (list(alert_categories),),
        ).fetchall()

        for row in disease_rows:
            db.execute(
                """
                INSERT INTO bot_alert_log (chat_id, measurement_id, alert_type)
                VALUES (%s, %s, 'disease')
                ON CONFLICT DO NOTHING
                """,
                (row["chat_id"], row["measurement_id"]),
            )
            cleaned = _clean(dict(row))
            cleaned["type"] = "disease"
            events.append(cleaned)

        # 2. Offline-моніторинг камер (якщо немає нових записів понад offline_minutes)
        status_rows = db.execute(
            """
            SELECT ud.id AS ud_id,
                   ud.chat_id,
                   ud.offline_alerted,
                   d.device_id,
                   d.name AS device_name,
                   MAX(m.created_at) AS last_seen,
                   EXTRACT(EPOCH FROM (NOW() - MAX(m.created_at))) / 60.0 AS minutes_ago
            FROM user_devices ud
            JOIN devices d ON d.id = ud.device_pk
            JOIN measurements m ON m.device_pk = d.id
            WHERE ud.subscribed = TRUE
            GROUP BY ud.id, ud.chat_id, ud.offline_alerted, d.device_id, d.name
            """
        ).fetchall()

        for row in status_rows:
            minutes_ago = float(row["minutes_ago"] or 0)
            is_offline = minutes_ago > offline_minutes
            last_seen_iso = (
                row["last_seen"].astimezone(timezone.utc).isoformat(timespec="seconds")
                if isinstance(row["last_seen"], datetime)
                else str(row["last_seen"])
            )
            if is_offline and not row["offline_alerted"]:
                db.execute(
                    "UPDATE user_devices SET offline_alerted = TRUE WHERE id = %s",
                    (row["ud_id"],),
                )
                events.append(
                    {
                        "type": "offline",
                        "chat_id": row["chat_id"],
                        "device_id": row["device_id"],
                        "device_name": row["device_name"],
                        "last_seen": last_seen_iso,
                        "minutes_ago": int(minutes_ago),
                    }
                )
            elif not is_offline and row["offline_alerted"]:
                db.execute(
                    "UPDATE user_devices SET offline_alerted = FALSE WHERE id = %s",
                    (row["ud_id"],),
                )
                events.append(
                    {
                        "type": "back_online",
                        "chat_id": row["chat_id"],
                        "device_id": row["device_id"],
                        "device_name": row["device_name"],
                        "last_seen": last_seen_iso,
                    }
                )

    return events