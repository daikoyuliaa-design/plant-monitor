"""Сервер моніторингу рослин. Запуск: uvicorn main:app --host 0.0.0.0 --port 8000"""
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

import ai
import storage

MAX_PHOTO_BYTES = 500_000

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Plant Monitor API")

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _split_secrets(*env_names: str) -> list[str]:
    result: list[str] = []
    for name in env_names:
        for part in os.getenv(name, "").split(","):
            token = part.strip()
            if token and token not in result:
                result.append(token)
    return result


def _match_any_secret(provided: str, allowed: list[str]) -> bool:
    if not provided or not allowed:
        return False
    provided_bytes = provided.encode("utf-8")
    return any(secrets.compare_digest(provided_bytes, item.encode("utf-8")) for item in allowed)


def _check_upload_auth(device_id: str, provided_key: str) -> bool:
    """Перевіряє індивідуальний ключ пристрою в БД, інакше — спільний ключ."""
    device_auth = storage.verify_device_key(device_id, provided_key)
    if device_auth is not None:
        return device_auth
    require_device_key = os.getenv("REQUIRE_DEVICE_KEY", "").strip().lower() in {"1", "true", "yes"}
    if require_device_key:
        return False
    fallback_keys = _split_secrets("API_KEY", "API_KEY_NEXT")
    if not fallback_keys:
        return True
    return _match_any_secret(provided_key, fallback_keys)


def _require_global_read_key(provided_read_key: str) -> None:
    """Перевіряє глобальний X-Read-Key (для бота та адмін-запитів)."""
    read_keys = _split_secrets("READ_KEY", "READ_KEY_NEXT")
    require_read = os.getenv("REQUIRE_READ_KEY", "").strip().lower() in {"1", "true", "yes"}
    if not read_keys and not require_read:
        return
    if not _match_any_secret(provided_read_key, read_keys):
        raise HTTPException(401, "Неправильний або відсутній X-Read-Key")


def _authorize_read(
    target_device_id: str | None,
    x_read_key: str,
    x_device_token: str,
    key_query: str,
    token_query: str,
) -> None:
    """Дозволяє читання за глобальним X-Read-Key або за токеном конкретного пристрою."""
    read_key = x_read_key or key_query
    device_token = x_device_token or token_query

    read_keys = _split_secrets("READ_KEY", "READ_KEY_NEXT")
    if read_keys and _match_any_secret(read_key, read_keys):
        return

    if target_device_id and device_token:
        if storage.verify_device_read_token(target_device_id, device_token):
            return
        raise HTTPException(401, "Неправильний X-Device-Token для цього пристрою")

    require_read = os.getenv("REQUIRE_READ_KEY", "").strip().lower() in {"1", "true", "yes"}
    if not read_keys and not require_read:
        return

    raise HTTPException(401, "Потрібен X-Read-Key або X-Device-Token")


def run_ai(row_id: int, photo: bytes) -> None:
    try:
        result = ai.analyze(photo)
        storage.set_ai(row_id, "done", result)
        log.info("AI #%s: %s", row_id, result)
    except Exception:
        log.exception("AI помилка для запису #%s", row_id)
        storage.set_ai(row_id, "error")


@app.get("/")
def health():
    return {"status": "ok", "model_loaded_file": ai.model_available()}


@app.post("/upload")
async def upload(
    request: Request,
    background: BackgroundTasks,
    x_device_id: str = Header(min_length=1, max_length=64),
    x_temperature: float = Header(ge=-40, le=125),
    x_humidity: float = Header(ge=0, le=100),
    x_age_seconds: int = Header(default=0, ge=0, le=31_536_000),
    x_simulated: int = Header(default=0, ge=0, le=1),
    x_api_key: str = Header(default=""),
):
    if not _check_upload_auth(x_device_id, x_api_key):
        raise HTTPException(401, "Неправильний X-Api-Key для цього пристрою")
    if request.headers.get("content-type", "").split(";")[0] != "image/jpeg":
        raise HTTPException(415, "Потрібен Content-Type: image/jpeg")

    photo = bytearray()
    async for chunk in request.stream():
        photo.extend(chunk)
        if len(photo) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "Фото завелике")
    photo = bytes(photo)
    if not photo.startswith(b"\xff\xd8"):
        raise HTTPException(400, "Це не JPEG-фото")

    has_model = ai.model_available()
    taken_at = datetime.now(timezone.utc) - timedelta(seconds=x_age_seconds)
    row_id = storage.add(
        {
            "device_id": x_device_id,
            "created_at": taken_at.isoformat(timespec="seconds"),
            "temperature": x_temperature,
            "humidity": x_humidity,
            "soil": None,
            "soil_raw": None,
            "simulated": x_simulated,
            "ai_status": "pending" if has_model else "no_model",
        },
        photo,
    )
    log.info(
        "#%s %s T=%s H=%s age=%ss photo=%s bytes",
        row_id,
        x_device_id,
        x_temperature,
        x_humidity,
        x_age_seconds,
        len(photo),
    )
    if has_model:
        background.add_task(run_ai, row_id, photo)
    return {"ok": True, "id": row_id}


@app.get("/api/latest")
def latest(
    device_id: str | None = None,
    x_read_key: str = Header(default=""),
    x_device_token: str = Header(default=""),
    key: str = Query(default=""),
    token: str = Query(default=""),
):
    _authorize_read(device_id, x_read_key, x_device_token, key, token)
    rows = storage.history(device_id, 1)
    if not rows:
        raise HTTPException(404, "Даних ще немає")
    return rows[0]


@app.get("/api/history")
def history(
    device_id: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    x_read_key: str = Header(default=""),
    x_device_token: str = Header(default=""),
    key: str = Query(default=""),
    token: str = Query(default=""),
):
    _authorize_read(device_id, x_read_key, x_device_token, key, token)
    return storage.history(device_id, limit)


@app.get("/api/photos/{row_id}")
def photo(
    row_id: int,
    x_read_key: str = Header(default=""),
    x_device_token: str = Header(default=""),
    key: str = Query(default=""),
    token: str = Query(default=""),
):
    owner_device_id = storage.get_photo_device_id(row_id)
    if owner_device_id is None:
        raise HTTPException(404, "Фото не знайдено")
    _authorize_read(owner_device_id, x_read_key, x_device_token, key, token)
    data = storage.get_photo(row_id)
    if data is None:
        raise HTTPException(404, "Фото не знайдено")
    return Response(content=data, media_type="image/jpeg")


# ---------- Внутрішнє API для Telegram-бота (Multi-tenancy + стан у БД) ----------

class PairRequest(BaseModel):
    chat_id: int
    device_id: str
    pair_code: str


class UnpairRequest(BaseModel):
    chat_id: int
    device_id: str


class SubscriptionRequest(BaseModel):
    chat_id: int
    subscribed: bool


@app.post("/api/bot/pair")
def bot_pair(body: PairRequest, x_read_key: str = Header(default="")):
    _require_global_read_key(x_read_key)
    ok, message = storage.pair_user_device(body.chat_id, body.device_id, body.pair_code)
    return {"ok": ok, "message": message}


@app.post("/api/bot/unpair")
def bot_unpair(body: UnpairRequest, x_read_key: str = Header(default="")):
    _require_global_read_key(x_read_key)
    removed = storage.unpair_user_device(body.chat_id, body.device_id)
    return {"ok": removed}


@app.get("/api/bot/devices")
def bot_devices(chat_id: int, x_read_key: str = Header(default="")):
    _require_global_read_key(x_read_key)
    return storage.get_user_devices(chat_id)


@app.post("/api/bot/subscription")
def bot_subscription(body: SubscriptionRequest, x_read_key: str = Header(default="")):
    _require_global_read_key(x_read_key)
    updated = storage.set_user_subscription(body.chat_id, body.subscribed)
    return {"ok": True, "updated": updated}


@app.post("/api/bot/poll")
def bot_poll(
    offline_minutes: int = Query(45, ge=5, le=10080),
    x_read_key: str = Header(default=""),
):
    _require_global_read_key(x_read_key)
    return storage.collect_bot_notifications(offline_minutes=offline_minutes)