"""Сервер моніторингу рослин. Запуск: uvicorn main:app --host 0.0.0.0 --port 8000"""
import csv
import io
import logging
import os
import secrets
import zipfile
from datetime import datetime, timedelta, timezone

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

import ai
import storage

API_KEY = os.getenv("API_KEY", "")  # порожній = перевірка вимкнена
MAX_PHOTO_BYTES = 500_000

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Plant Monitor API")
# Дозволяємо сайту (учасник №3) читати дані з іншої адреси
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])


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
    x_soil: float | None = Header(default=None, ge=0, le=100),
    x_soil_raw: int | None = Header(default=None, ge=0, le=4095),
    x_simulated: int = Header(default=0, ge=0, le=1),
    # Скільки секунд тому зроблено фото (для знімків, відкладених на SD-карту)
    x_age_seconds: int = Header(default=0, ge=0, le=7 * 24 * 3600),
    x_api_key: str = Header(default=""),
):
    if API_KEY and not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(401, "Неправильний X-Api-Key")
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
    row_id = storage.add(
        {
            "device_id": x_device_id,
            "created_at": (datetime.now(timezone.utc) - timedelta(seconds=x_age_seconds))
            .isoformat(timespec="seconds"),
            "temperature": x_temperature,
            "humidity": x_humidity,
            "soil": x_soil,
            "soil_raw": x_soil_raw,
            "simulated": x_simulated,
            "ai_status": "pending" if has_model else "no_model",
        },
        photo,
    )
    log.info("#%s %s T=%s H=%s soil=%s raw=%s photo=%s bytes",
             row_id, x_device_id, x_temperature, x_humidity, x_soil, x_soil_raw, len(photo))
    if x_soil_raw == 4095:
        log.warning("soil_raw=4095 - перевірте датчик ґрунту")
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
    row = storage.get(row_id)
    if not row or not row["photo"]:
        raise HTTPException(404, "Фото не знайдено")
    path = storage.PHOTO_DIR / row["photo"]
    if not path.is_file():
        raise HTTPException(404, "Фото не знайдено")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/export")
def export(key: str = ""):
    """ZIP з усіма фото й таблицею data.csv. Відкрийте в браузері: /api/export?key=КЛЮЧ"""
    if API_KEY and not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(401, "Потрібен ?key=...")
    rows = storage.all_rows()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        table = io.StringIO()
        if rows:
            writer = csv.DictWriter(table, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        archive.writestr("data.csv", table.getvalue())
        for row in rows:
            if row["photo"] and (storage.PHOTO_DIR / row["photo"]).is_file():
                archive.write(storage.PHOTO_DIR / row["photo"], f"photos/{row['photo']}")
    return Response(
        buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="plant-monitor-export.zip"'},
    )
