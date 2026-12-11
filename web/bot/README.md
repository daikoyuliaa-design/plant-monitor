# Telegram-бот

Показує температуру, вологість, останнє фото, результат AI та історію. Дані бере з API
сервера (`docs/API.md`), тож працює і з локальним, і з хмарним сервером.

## Налаштування (один раз)
    cd web/bot
    python -m venv .venv
    .venv\Scripts\activate            # Windows
    pip install -r requirements.txt
    copy .env.example .env            # потім відкрийте .env і впишіть BOT_TOKEN

## Запуск
Термінал 1 (сервер):

    cd server
    uvicorn main:app --host 0.0.0.0 --port 8000

Термінал 2 (надіслати тестове фото й запустити бота):

    cd server
    python send_test.py фото.jpg
    cd ../web/bot
    python bot.py

У Telegram: `/start`, `/status`, `/photo`, `/history`. Команда `/myid` показує chat ID для `ALLOWED_CHAT_IDS`.

## Перевірка сповіщення про хворобу
    python test_alert.py

## Хмарна адреса
Змініть лише `SERVER_URL` у `.env`.

## Таблиці бази даних
Описані на початку `server/storage.py`: plants, devices, measurements, photos, ai_results.
