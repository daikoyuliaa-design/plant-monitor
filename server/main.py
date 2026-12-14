"""Сервер моніторингу рослин. Запуск: uvicorn main:app --host 0.0.0.0 --port 8000"""
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

import ai
import storage

MAX_PHOTO_BYTES = 500_000

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Plant Monitor API")
# Дозволяємо сайту (учасник №3) читати дані з іншої адреси
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])


def _load_fallback_api_keys() -> list[str]:
    """Повертає список спільних ключів для перехідного періоду."""
    raw_keys = [
        os.getenv("API_KEY", ""),
        os.getenv("API_KEY_NEXT", ""),
    ]
    keys: list[str] = []
    for item in raw_keys:
        for part in item.split(","):
            token = part.strip()
            if token and token not in keys:
                keys.append(token)
    return keys


def _is_valid_fallback_key(provided: str, allowed_keys: list[str]) -> bool:
    """Перевіряє спільний ключ (коли індивідуальний ще не призначено)."""
    if not allowed_keys:
        return True
    if not provided:
        return False
    provided_bytes = provided.encode("utf-8")
    return any(secrets.compare_digest(provided_bytes, key.encode("utf-8")) for key in allowed_keys)


def _check_upload_auth(device_id: str, provided_key: str) -> bool:
    """Спочатку перевіряє індивідуальний ключ пристрою в БД, інакше — спільний ключ."""
    device_auth = storage.verify_device_key(device_id, provided_key)
    if device_auth is not None:
        return device_auth
    require_device_key = os.getenv("REQUIRE_DEVICE_KEY", "").strip().lower() in {"1", "true", "yes"}
    if require_device_key:
        return False
    return _is_valid_fallback_key(provided_key, _load_fallback_api_keys())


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
    # Дані ґрунту ігноруються (передаємо None для сумісності з таблицею в БД)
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
        # Відповідаємо пристрою одразу, а AI працює після відповіді
        background.add_task(run_ai, row_id, photo)
    return {"ok": True, "id": row_id}


@app.get("/api/latest")
def latest(device_id: str | None = None):
    rows = storage.history(device_id, 1)
    if not rows:
        raise HTTPException(404, "Даних ще немає")
    return rows[0]


@app.get("/api/history")
def history(device_id: str | None = None, limit: int = Query(50, ge=1, le=500)):
    return storage.history(device_id, limit)


@app.get("/api/photos/{row_id}")
def photo(row_id: int):
    data = storage.get_photo(row_id)
    if data is None:
        raise HTTPException(404, "Фото не знайдено")
    return Response(content=data, media_type="image/jpeg")