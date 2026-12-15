"""Telegram-бот моніторингу рослин.

Бере дані з API сервера (docs/API.md): /api/latest, /api/history, /api/photos/{id}.
Адресу сервера задайте в .env (SERVER_URL). Поки сервер локальний: http://127.0.0.1:8000
Запуск (із папки web/bot):  python bot.py
"""
import json
import logging
import os
from functools import wraps
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

load_dotenv()  # читає .env поруч із bot.py

TOKEN = os.environ.get("BOT_TOKEN")
if not TOKEN:
    raise SystemExit("Не задано BOT_TOKEN. Створіть файл .env (приклад: .env.example)")

# ЄДИНЕ місце, де вказана адреса сервера. Після переходу на хмару змініть лише тут.
SERVER_URL = os.environ.get("SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
DEVICE_ID = os.environ.get("DEVICE_ID", "")  # порожньо = усі пристрої

# Дозволені chat_id через кому. Порожньо = бот відповідає всім.
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_CHAT_IDS", "").replace(" ", "").split(",") if x}
DRY_THRESHOLD = float(os.environ.get("DRY_THRESHOLD", "30"))  # % вологості ґрунту
CHECK_INTERVAL = 60   # як часто (секунд) перевіряти сервер на нові події
STALE_MINUTES = 60    # після скількох хвилин дані вважаються застарілими
HTTP_TIMEOUT = 60     # хмарний сервер після простою прокидається близько хвилини

KYIV = ZoneInfo("Europe/Kyiv")
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot_state.json")
ALERT_CATEGORIES = {"fungal", "bacterial", "viral", "pest"}
CATEGORY_UA = {"fungal": "грибкове", "bacterial": "бактеріальне", "viral": "вірусне",
               "pest": "шкідники", "other": "інше"}

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("plant-bot")


# ---------- робота з API ----------

async def api_get(path: str, **params):
    """GET до сервера. Повертає JSON, None (404) або піднімає виняток, якщо сервер недоступний."""
    params = {k: v for k, v in params.items() if v not in (None, "")}
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.get(SERVER_URL + path, params=params)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


async def api_photo(row_id: int) -> bytes | None:
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.get(f"{SERVER_URL}/api/photos/{row_id}")
    return response.content if response.status_code == 200 else None


# ---------- допоміжні функції ----------

def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            s = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        s = {}
    s.setdefault("subscribers", [])
    s.setdefault("alerted_ids", None)  # None = перший запуск
    s.setdefault("dry_alert", False)
    return s


def save_state(s):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)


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
        return " Модель AI ще не підключена, аналізу немає."
    if status == "pending":
        return " Аналіз AI ще не завершено."
    if status == "error":
        return " Помилка під час аналізу AI."

    category = row.get("ai_category")
    if category == "bad_photo":
        return " Кадр занадто темний, засвічений або розмитий. Перезніміть за кращого освітлення."
    if category == "no_plant":
        return " У кадрі не виявлено листка рослини. Перевірте ракурс камери та зробіть нове фото."

    pct = f"{(row.get('ai_confidence') or 0) * 100:.0f}%"
    label = row.get("ai_label")
    if category == "healthy":
        text = f" Ознак хвороби не виявлено ({label}, впевненість {pct})"
    elif category == "uncertain":
        text = f" Модель не впевнена у результаті ({pct}). Спробуйте інше фото."
    else:
        kind = CATEGORY_UA.get(category, "")
        text = f" Можливі ознаки хвороби: {label}"
        text += f"\nТип: {kind}" if kind else ""
        text += f"\nВпевненість моделі: {pct}"
    return text + "\n\nЦе попередня оцінка AI, а не діагноз."

def guard(func_):
    """Пускає до команди лише дозволені чати."""
    @wraps(func_)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat_id = update.effective_chat.id
        if chat_id not in ALLOWED:
            await update.message.reply_text(
                f" Доступ закрито. Ваш chat ID: {chat_id}. "
                "Додайте його в ALLOWED_CHAT_IDS у файлі .env")
            return
        try:
            await func_(update, context)
        except httpx.HTTPError as e:
            log.warning("Сервер недоступний: %s", e)
            await update.message.reply_text(
                f"Не вдалося зв'язатися із сервером ({SERVER_URL}). Він запущений?")
    return wrapper

async def send_photo_or_text(bot, chat_id, row_id, caption):
    photo = await api_photo(row_id) if row_id else None
    if photo:
        await bot.send_photo(chat_id=chat_id, photo=photo, caption=caption)
    else:
        await bot.send_message(chat_id=chat_id, text=caption + "\n\n(фото недоступне)")


# ---------- команди ----------

async def myid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(f"Ваш chat ID: {update.effective_chat.id}")


@guard
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    state = load_state()
    chat_id = update.effective_chat.id
    if chat_id not in state["subscribers"]:
        state["subscribers"].append(chat_id)
        save_state(state)
    await update.message.reply_text(
        "Привіт! Я бот моніторингу рослин 🌱\n"
        "Ви підписані на сповіщення: напишу, якщо AI знайде ознаки хвороби "
        f"або ґрунт стане занадто сухим (< {DRY_THRESHOLD:.0f}%).\n\n"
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
    await update.message.reply_text("Сповіщення вимкнено. Щоб увімкнути знову, надішліть /start.")


@guard
async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    row = await api_get("/api/latest", device_id=DEVICE_ID)
    if row is None:
        await update.message.reply_text("Даних поки немає.")
        return
    when = parse_time(row["created_at"])
    minutes = int((datetime.now(timezone.utc) - when.astimezone(timezone.utc)).total_seconds() // 60)
    text = (
        f"🌿 {row['device_id']}\n"
        f"🕒 {when:%d.%m.%Y %H:%M}\n\n"
        f"🌡 Температура: {fmt(row['temperature'], ' °C')}\n"
        f"💧 Вологість повітря: {fmt(row['humidity'], ' %')}\n"
        f"🌱 Вологість ґрунту: {fmt(row['soil'], ' %')}"
    )
    if row.get("simulated"):
        text += "\n\nℹ️ Температура й вологість повітря тестові (датчик симулюється)."
    if minutes > STALE_MINUTES:
        text += f"\n\n⚠️ Дані старі ({minutes // 60} год {minutes % 60} хв тому). Перевірте пристрій."
    await update.message.reply_text(text)


@guard
async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    row = await api_get("/api/latest", device_id=DEVICE_ID)
    if row is None or not row.get("photo"):
        await update.message.reply_text("Фотографій поки немає.")
        return
    caption = f"🕒 {parse_time(row['created_at']):%d.%m.%Y %H:%M}\n{describe_ai(row)}"
    await send_photo_or_text(context.bot, update.effective_chat.id, row["id"], caption)


@guard
async def history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    rows = await api_get("/api/history", device_id=DEVICE_ID, limit=10)
    if not rows:
        await update.message.reply_text("Даних поки немає.")
        return
    lines = ["Час         T°C   Пов%  Ґрунт%"]
    for r in rows:
        lines.append(
            f"{parse_time(r['created_at']):%d.%m %H:%M}  "
            f"{fmt(r['temperature']):>5} {fmt(r['humidity']):>5} {fmt(r['soil']):>6}"
        )
    await update.message.reply_text("<pre>" + "\n".join(lines) + "</pre>", parse_mode="HTML")


# ---------- автоматичні сповіщення ----------

async def check_updates(context: ContextTypes.DEFAULT_TYPE):
    """Раз на хвилину: нові результати AI з хворобою та сухий ґрунт."""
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
        for r in sorted(done, key=lambda r: r["id"]):
            if r["id"] in state["alerted_ids"]:
                continue
            state["alerted_ids"].append(r["id"])
            if r.get("ai_category") in ALERT_CATEGORIES:
                when = parse_time(r["created_at"])
                alerts.append((r["id"], f"🚨 Нове сповіщення ({when:%d.%m %H:%M})\n{describe_ai(r)}"))
        state["alerted_ids"] = state["alerted_ids"][-200:]

    # Сухий ґрунт: один раз, поки вологість не відновиться
    if rows:
        soil = rows[0]["soil"]
        if soil < DRY_THRESHOLD and not state["dry_alert"]:
            state["dry_alert"] = True
            alerts.append((None, f"💧 Ґрунт сухий: {soil:.0f}% (поріг {DRY_THRESHOLD:.0f}%). Час поливати."))
        elif soil >= DRY_THRESHOLD + 5:
            state["dry_alert"] = False

    save_state(state)

    for chat_id in state["subscribers"]:
        for row_id, text in alerts:
            try:
                await send_photo_or_text(context.bot, chat_id, row_id, text)
            except Exception as e:  # один недоступний чат не зупиняє решту
                log.warning("Не вдалося надіслати в чат %s: %s", chat_id, e)


def main():
    app = Application.builder().token(TOKEN).build()
    for name, handler in [("start", start), ("stop", stop), ("status", status),
                          ("photo", photo), ("history", history), ("myid", myid)]:
        app.add_handler(CommandHandler(name, handler))

    if app.job_queue is None:
        raise SystemExit('Немає планувальника. Виконайте: pip install "python-telegram-bot[job-queue]"')
    app.job_queue.run_repeating(check_updates, interval=CHECK_INTERVAL, first=10)

    log.info("Бот запущено, сервер: %s. Зупинити: Ctrl+C", SERVER_URL)
    app.run_polling()


if __name__ == "__main__":
    main()
