"""Telegram-бот моніторингу рослин.

Бере дані з API сервера (docs/API.md): /api/latest, /api/history, /api/photos/{id}.
Адресу сервера задайте в .env або змінних середовища хостингу (SERVER_URL).
Запуск (із папки web/bot):  python bot.py
"""
import json
import logging
import os
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

load_dotenv()  # читає .env поруч із bot.py, якщо файл існує

TOKEN = os.environ.get("BOT_TOKEN", "").strip()
if not TOKEN:
    raise SystemExit("Не задано BOT_TOKEN. Задайте змінну оточення BOT_TOKEN або файл .env")

# ЄДИНЕ місце, де вказана адреса сервера.
SERVER_URL = os.environ.get("SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
DEVICE_ID = os.environ.get("DEVICE_ID", "").strip()  # порожньо = усі пристрої

# Дозволені chat_id через кому. Порожньо = доступ закритий для всіх у @guard.
ALLOWED = {
    int(x.strip())
    for x in os.environ.get("ALLOWED_CHAT_IDS", "").split(",")
    if x.strip()
}
CHECK_INTERVAL = int(os.environ.get("CHECK_INTERVAL", "60"))  # секунд між перевірками
STALE_MINUTES = int(os.environ.get("STALE_MINUTES", "60"))    # поріг застарілих даних (хв)
HTTP_TIMEOUT = float(os.environ.get("HTTP_TIMEOUT", "60"))    # таймаут запитів до сервера (с)

KYIV = ZoneInfo("Europe/Kyiv")
BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = Path(os.environ.get("BOT_STATE_FILE", str(BASE_DIR / "bot_state.json")))

ALERT_CATEGORIES = {"fungal", "bacterial", "viral", "pest"}
CATEGORY_UA = {
    "fungal": "грибкове",
    "bacterial": "бактеріальне",
    "viral": "вірусне",
    "pest": "шкідники",
    "other": "інше",
}

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("plant-bot")


# ---------- робота з API ----------

async def api_get(path: str, **params):
    """GET до сервера. Повертає JSON, None (404) або піднімає виняток, якщо сервер недоступний."""
    clean_params = {k: v for k, v in params.items() if v not in (None, "")}
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.get(SERVER_URL + path, params=clean_params)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


async def api_photo(row_id: int) -> bytes | None:
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.get(f"{SERVER_URL}/api/photos/{row_id}")
    return response.content if response.status_code == 200 else None


# ---------- допоміжні функції ----------

def load_state() -> dict:
    try:
        raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        state = raw if isinstance(raw, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        state = {}
    state.setdefault("subscribers", [])
    state.setdefault("alerted_ids", None)  # None = перший запуск
    return state


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = STATE_FILE.with_suffix(f"{STATE_FILE.suffix}.tmp")
    tmp_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_file.replace(STATE_FILE)


def parse_time(value: str) -> datetime:
    """Сервер віддає UTC (ISO). Користувачу показуємо київський час."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(KYIV)


def fmt(value, unit=""):
    return "—" if value is None else f"{value:.1f}{unit}"


def describe_ai(row: dict) -> str:
    status = row.get("ai_status")
    if status == "no_model":
        return "Модель AI ще не підключена, аналізу немає."
    if status == "pending":
        return "Аналіз AI ще не завершено."
    if status == "error":
        return "Помилка під час аналізу AI."
    pct = f"{(row.get('ai_confidence') or 0) * 100:.0f}%"
    label, category = row.get("ai_label"), row.get("ai_category")
    if category == "healthy":
        text = f"Ознак хвороби не виявлено ({label}, впевненість {pct})"
    elif category == "uncertain":
        text = f"Модель не впевнена у результаті ({pct}). Спробуйте інше фото."
    else:
        kind = CATEGORY_UA.get(category, "")
        text = f"Можливі ознаки хвороби: {label}"
        text += f"\nТип: {kind}" if kind else ""
        text += f"\nВпевненість моделі: {pct}"
    return text + "\n\nЦе попередня оцінка AI, а не діагноз."


def guard(func_):
    """Пускає до команди лише дозволені чати."""
    @wraps(func_)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = update.effective_chat
        message = update.effective_message
        if chat is None or message is None:
            return
        if chat.id not in ALLOWED:
            await message.reply_text(
                f"Доступ закрито. Ваш chat ID: {chat.id}. "
                "Додайте його в ALLOWED_CHAT_IDS у змінних середовища або файлі .env"
            )
            return
        try:
            await func_(update, context)
        except httpx.HTTPError as e:
            log.warning("Сервер недоступний: %s", e)
            await message.reply_text(
                f"Не вдалося зв'язатися із сервером ({SERVER_URL}). Він запущений?"
            )
    return wrapper


async def send_photo_or_text(bot, chat_id, row_id, caption):
    photo_bytes = await api_photo(row_id) if row_id else None
    if photo_bytes:
        await bot.send_photo(chat_id=chat_id, photo=photo_bytes, caption=caption)
    else:
        await bot.send_message(chat_id=chat_id, text=caption + "\n\n(фото недоступне)")


# ---------- команди ----------

async def myid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_chat and update.effective_message:
        await update.effective_message.reply_text(f"Ваш chat ID: {update.effective_chat.id}")


@guard
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    state = load_state()
    chat_id = update.effective_chat.id
    if chat_id not in state["subscribers"]:
        state["subscribers"].append(chat_id)
        save_state(state)
    await update.effective_message.reply_text(
        "Привіт! Я бот моніторингу рослин 🌱\n"
        "Ви підписані на сповіщення: напишу, якщо AI знайде ознаки хвороби.\n\n"
        "/status — поточні показники\n"
        "/photo — остання фотографія та результат AI\n"
        "/history — останні 10 вимірювань\n"
        "/stop — вимкнути сповіщення\n"
        "/myid — показати ваш chat ID"
    )


@guard
async def stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    state = load_state()
    chat_id = update.effective_chat.id
    if chat_id in state["subscribers"]:
        state["subscribers"].remove(chat_id)
        save_state(state)
    await update.effective_message.reply_text("Сповіщення вимкнено. Щоб увімкнути знову, надішліть /start.")


@guard
async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    row = await api_get("/api/latest", device_id=DEVICE_ID)
    if row is None:
        await update.effective_message.reply_text("Даних поки немає.")
        return
    when = parse_time(row["created_at"])
    minutes = int((datetime.now(timezone.utc) - when.astimezone(timezone.utc)).total_seconds() // 60)
    text = (
        f"{row['device_id']}\n"
        f"{when:%d.%m.%Y %H:%M}\n\n"
        f"Температура: {fmt(row['temperature'], ' °C')}\n"
        f"Вологість повітря: {fmt(row['humidity'], ' %')}"
    )
    if row.get("simulated"):
        text += "\n\n Температура й вологість повітря тестові (датчик симулюється)."
    if minutes > STALE_MINUTES:
        text += f"\n\n Дані старі ({minutes // 60} год {minutes % 60} хв тому). Перевірте пристрій."
    await update.effective_message.reply_text(text)


@guard
async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    row = await api_get("/api/latest", device_id=DEVICE_ID)
    if row is None or not row.get("photo"):
        await update.effective_message.reply_text("Фотографій поки немає.")
        return
    caption = f" {parse_time(row['created_at']):%d.%m.%Y %H:%M}\n{describe_ai(row)}"
    await send_photo_or_text(context.bot, update.effective_chat.id, row["id"], caption)


@guard
async def history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    rows = await api_get("/api/history", device_id=DEVICE_ID, limit=10)
    if not rows:
        await update.effective_message.reply_text("Даних поки немає.")
        return
    lines = ["Час         T°C   Пов%"]
    for r in rows:
        lines.append(
            f"{parse_time(r['created_at']):%d.%m %H:%M}  "
            f"{fmt(r['temperature']):>5} {fmt(r['humidity']):>5}"
        )
    await update.effective_message.reply_text("<pre>" + "\n".join(lines) + "</pre>", parse_mode="HTML")


# ---------- автоматичні сповіщення ----------

async def check_updates(context: ContextTypes.DEFAULT_TYPE):
    """Раз на хвилину: перевірка нових результатів AI на ознаки хвороби."""
    try:
        rows = await api_get("/api/history", device_id=DEVICE_ID, limit=20) or []
    except httpx.HTTPError as e:
        log.warning("Сервер недоступний: %s", e)
        return

    state = load_state()
    alerts = []  # (id запису з фото або None, текст)

    # AI-результат приходить ПІСЛЯ запису, тому стежимо за списком уже оброблених id
    done = [r for r in rows if r.get("ai_status") == "done"]
    if state["alerted_ids"] is None:
        state["alerted_ids"] = [r["id"] for r in done]  # перший запуск: старе не розсилаємо
    else:
        for r in sorted(done, key=lambda item: item["id"]):
            if r["id"] in state["alerted_ids"]:
                continue
            state["alerted_ids"].append(r["id"])
            if r.get("ai_category") in ALERT_CATEGORIES:
                when = parse_time(r["created_at"])
                alerts.append((r["id"], f" Нове сповіщення ({when:%d.%m %H:%M})\n{describe_ai(r)}"))
        state["alerted_ids"] = state["alerted_ids"][-200:]

    save_state(state)

    for chat_id in state["subscribers"]:
        for row_id, text in alerts:
            try:
                await send_photo_or_text(context.bot, chat_id, row_id, text)
            except Exception as e:  # один недоступний чат не зупиняє решту
                log.warning("Не вдалося надіслати в чат %s: %s", chat_id, e)


def main():
    app = Application.builder().token(TOKEN).build()
    for name, handler in [
        ("start", start),
        ("stop", stop),
        ("status", status),
        ("photo", photo),
        ("history", history),
        ("myid", myid),
    ]:
        app.add_handler(CommandHandler(name, handler))

    if app.job_queue is None:
        raise SystemExit('Немає планувальника. Виконайте: pip install "python-telegram-bot[job-queue]"')
    app.job_queue.run_repeating(check_updates, interval=CHECK_INTERVAL, first=10)

    log.info("Бот запущено, сервер: %s, стан: %s", SERVER_URL, STATE_FILE)
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()