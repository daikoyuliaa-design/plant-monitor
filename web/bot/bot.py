"""Telegram-бот моніторингу рослин.

Бере дані з API сервера (docs/API.md). Стан (підписки, прив'язки до камер, надіслані сповіщення)
зберігається в БАЗІ ДАНИХ на сервері, а не у файлі: на Render файли зникають при кожному перезапуску.

Доступ:
  * чати з ALLOWED_CHAT_IDS (адміністратори) бачать усе, що задано DEVICE_ID (порожньо = усі камери);
  * решта чатів бачать лише камери, які вони підключили командою /pair <device_id> <PIN>.

Сервер може вимагати ключ читання: задайте READ_KEY у .env (той самий, що READ_KEY на сервері).
Запуск (із папки web/bot):  python bot.py
"""
import logging
import os
from datetime import datetime, timezone
from functools import wraps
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
READ_KEY = os.environ.get("READ_KEY", "").strip()      # той самий, що READ_KEY на сервері
DEVICE_ID = os.environ.get("DEVICE_ID", "")             # для адміністраторів: порожньо = усі пристрої

# Адміністратори (chat_id через кому). Решта чатів працюють лише після /pair.
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_CHAT_IDS", "").replace(" ", "").split(",") if x}
CHECK_INTERVAL = 60                                      # як часто (секунд) питати сервер про нові події
OFFLINE_MINUTES = int(os.environ.get("OFFLINE_MINUTES", "45"))  # скільки хвилин тиші = камера «зникла»
STALE_MINUTES = 60                                       # після скількох хвилин дані в /status вважаються старими
HTTP_TIMEOUT = 60                                        # хмарний сервер після простою прокидається близько хвилини

KYIV = ZoneInfo("Europe/Kyiv")
CATEGORY_UA = {"fungal": "грибкове", "bacterial": "бактеріальне", "viral": "вірусне",
               "pest": "шкідники", "other": "інше"}

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("plant-bot")


# ---------- робота з API ----------

def _headers() -> dict:
    return {"X-Read-Key": READ_KEY} if READ_KEY else {}


async def api_get(path: str, **params):
    """GET до сервера. Повертає JSON, None (404) або піднімає виняток."""
    params = {k: v for k, v in params.items() if v not in (None, "")}
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.get(SERVER_URL + path, params=params, headers=_headers())
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


async def api_post(path: str, json_body: dict | None = None, **params):
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.post(SERVER_URL + path, json=json_body, params=params, headers=_headers())
    response.raise_for_status()
    return response.json()


async def api_photo(row_id: int) -> bytes | None:
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.get(f"{SERVER_URL}/api/photos/{row_id}", headers=_headers())
    return response.content if response.status_code == 200 else None


# ---------- допоміжні функції ----------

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


def format_event(event: dict) -> str:
    """Текст сповіщення за подією від сервера (/api/bot/poll)."""
    name = event.get("device_name") or event.get("device_id")
    kind = event.get("type")
    if kind == "disease":
        when = parse_time(event["created_at"])
        return f"🚨 Нове сповіщення: {name} ({when:%d.%m %H:%M})\n{describe_ai(event)}"
    if kind == "offline":
        last = parse_time(event["last_seen"])
        return (f"⚠️ Камера {name} не виходить на зв'язок уже {event.get('minutes_ago', '?')} хв "
                f"(останні дані {last:%d.%m %H:%M}). Перевірте живлення та Wi-Fi.")
    if kind == "back_online":
        last = parse_time(event["last_seen"])
        return f"✅ Зв'язок із камерою {name} відновлено ({last:%d.%m %H:%M})."
    return f"Подія: {kind}"


async def user_devices(chat_id: int) -> list[dict]:
    """Камери, підключені цим чатом (команда /pair)."""
    return await api_get("/api/bot/devices", chat_id=chat_id) or []


async def visible_device_ids(chat_id: int) -> list[str] | None:
    """Які камери показувати чату. None = адміністратор без прив'язок (див. DEVICE_ID / усі)."""
    paired = [d["device_id"] for d in await user_devices(chat_id)]
    if paired:
        return paired
    return None if chat_id in ALLOWED else []


def guard(func_):
    """Пускає до команди лише адміністраторів і чати з підключеною камерою."""
    @wraps(func_)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat_id = update.effective_chat.id
        try:
            if chat_id not in ALLOWED and not await user_devices(chat_id):
                await update.message.reply_text(
                    "У вас ще немає підключених камер. Підключіть камеру командою:\n"
                    "/pair <ID_камери> <PIN>\n"
                    "(ID і PIN вам дає постачальник камери). Ваш chat ID: " + str(chat_id))
                return
            await func_(update, context)
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            log.warning("Сервер відповів %s", code)
            if code in (401, 403):
                await update.message.reply_text("Бот не має доступу до сервера (перевірте READ_KEY).")
            else:
                await update.message.reply_text(f"Сервер повернув помилку {code}.")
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


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    try:
        paired = await user_devices(chat_id)
        if paired:
            await api_post("/api/bot/subscription", {"chat_id": chat_id, "subscribed": True})
    except httpx.HTTPError as e:
        log.warning("Сервер недоступний: %s", e)
    await update.message.reply_text(
        "Привіт! Я бот моніторингу рослин 🌱\n"
        "Напишу, якщо AI знайде ознаки хвороби або камера перестане виходити на зв'язок.\n\n"
        "/pair <ID_камери> <PIN> — підключити вашу камеру\n"
        "/devices — ваші камери\n"
        "/status — поточні показники\n"
        "/photo — остання фотографія та результат AI\n"
        "/history — останні 10 вимірювань\n"
        "/unpair <ID_камери> — відключити камеру\n"
        "/stop — вимкнути сповіщення\n"
        "/myid — показати ваш chat ID"
    )


async def pair(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args or []
    if len(args) != 2:
        await update.message.reply_text("Використання: /pair <ID_камери> <PIN>")
        return
    try:
        result = await api_post("/api/bot/pair", {"chat_id": update.effective_chat.id,
                                                   "device_id": args[0], "pair_code": args[1]})
    except httpx.HTTPError as e:
        log.warning("pair: %s", e)
        await update.message.reply_text("Не вдалося зв'язатися із сервером. Спробуйте за хвилину.")
        return
    await update.message.reply_text(result.get("message", "Готово."))
    # PIN у чаті: прибираємо повідомлення, якщо Telegram дозволяє
    try:
        await update.message.delete()
    except Exception:
        pass


@guard
async def unpair(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args or []
    if len(args) != 1:
        await update.message.reply_text("Використання: /unpair <ID_камери>")
        return
    result = await api_post("/api/bot/unpair", {"chat_id": update.effective_chat.id, "device_id": args[0]})
    await update.message.reply_text("Камеру відключено." if result.get("ok") else "Такої камери у вас немає.")


@guard
async def devices(update: Update, context: ContextTypes.DEFAULT_TYPE):
    items = await user_devices(update.effective_chat.id)
    if not items:
        await update.message.reply_text("Підключених камер немає (ви адміністратор).")
        return
    lines = [f"• {d['device_id']} ({d.get('name') or '—'}) — "
             f"{'сповіщення увімкнено' if d.get('subscribed') else 'сповіщення вимкнено'}" for d in items]
    await update.message.reply_text("\n".join(lines))


@guard
async def stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await api_post("/api/bot/subscription", {"chat_id": update.effective_chat.id, "subscribed": False})
    await update.message.reply_text("Сповіщення вимкнено. Щоб увімкнути знову, надішліть /start.")


async def _devices_to_query(chat_id: int) -> list[str | None]:
    ids = await visible_device_ids(chat_id)
    if ids is None:                       # адміністратор без прив'язок
        return [DEVICE_ID or None]
    return ids


@guard
async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    for dev in await _devices_to_query(update.effective_chat.id):
        row = await api_get("/api/latest", device_id=dev)
        if row is None:
            await update.message.reply_text(f"{dev or 'Пристрої'}: даних поки немає.")
            continue
        when = parse_time(row["created_at"])
        minutes = int((datetime.now(timezone.utc) - when.astimezone(timezone.utc)).total_seconds() // 60)
        text = f"🌿 {row['device_id']}\n🕒 {when:%d.%m.%Y %H:%M}\n"
        if row.get("simulated"):
            text += "\nℹ️ Температура й вологість повітря тестові (датчик симулюється), показувати їх не будемо."
        else:
            text += (f"\n🌡 Температура: {fmt(row.get('temperature'), ' °C')}"
                     f"\n💧 Вологість повітря: {fmt(row.get('humidity'), ' %')}")
        if row.get("soil") is not None:
            text += f"\n🌱 Вологість ґрунту: {fmt(row['soil'], ' %')}"
        if minutes > STALE_MINUTES:
            text += f"\n\n⚠️ Дані старі ({minutes // 60} год {minutes % 60} хв тому). Перевірте пристрій."
        await update.message.reply_text(text)


@guard
async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    dev = (await _devices_to_query(update.effective_chat.id))[0]
    row = await api_get("/api/latest", device_id=dev)
    if row is None or not row.get("photo"):
        await update.message.reply_text("Фотографій поки немає.")
        return
    caption = f"🕒 {parse_time(row['created_at']):%d.%m.%Y %H:%M}\n{describe_ai(row)}"
    await send_photo_or_text(context.bot, update.effective_chat.id, row["id"], caption)


@guard
async def history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    dev = (await _devices_to_query(update.effective_chat.id))[0]
    rows = await api_get("/api/history", device_id=dev, limit=10)
    if not rows:
        await update.message.reply_text("Даних поки немає.")
        return
    lines = ["Час         T°C   Пов%  Ґрунт%"]
    for r in rows:
        lines.append(
            f"{parse_time(r['created_at']):%d.%m %H:%M}  "
            f"{fmt(r.get('temperature')):>5} {fmt(r.get('humidity')):>5} {fmt(r.get('soil')):>6}"
        )
    await update.message.reply_text("<pre>" + "\n".join(lines) + "</pre>", parse_mode="HTML")


# ---------- автоматичні сповіщення ----------

async def check_updates(context: ContextTypes.DEFAULT_TYPE):
    """Раз на хвилину просить сервер зібрати нові події: хвороба, камера зникла, камера повернулась.
    Що вже надіслано, зберігає сервер у БД, тому перезапуск бота не дублює сповіщення."""
    try:
        events = await api_post("/api/bot/poll", offline_minutes=OFFLINE_MINUTES)
    except httpx.HTTPError as e:
        log.warning("Сервер недоступний: %s", e)
        return
    for event in events or []:
        chat_id = event.get("chat_id")
        try:
            row_id = event.get("measurement_id") if event.get("type") == "disease" else None
            await send_photo_or_text(context.bot, chat_id, row_id, format_event(event))
        except Exception as e:  # один недоступний чат не зупиняє решту
            log.warning("Не вдалося надіслати в чат %s: %s", chat_id, e)


def main():
    app = Application.builder().token(TOKEN).build()
    for name, handler in [("start", start), ("pair", pair), ("unpair", unpair), ("devices", devices),
                          ("stop", stop), ("status", status), ("photo", photo),
                          ("history", history), ("myid", myid)]:
        app.add_handler(CommandHandler(name, handler))

    if app.job_queue is None:
        raise SystemExit('Немає планувальника. Виконайте: pip install "python-telegram-bot[job-queue]"')
    app.job_queue.run_repeating(check_updates, interval=CHECK_INTERVAL, first=10)

    log.info("Бот запущено, сервер: %s. Зупинити: Ctrl+C", SERVER_URL)
    app.run_polling()


if __name__ == "__main__":
    main()
