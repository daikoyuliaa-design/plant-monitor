# Plant Monitor

IoT-система моніторингу рослин і раннього виявлення грибкових захворювань:
ESP32-CAM -> HTTPS -> FastAPI (хмара) -> AI -> база даних -> телеграм бот.

| Папка | Хто | Що там |
|---|---|---|
| firmware/ | учасник №1 | прошивка ESP32-CAM |
| server/ | учасник №2 | API та AI |
| web/ | учасник №3 | тгбот і база даних |
| docs/ | усі | API та робота з Git |

## Запуск сервера локально (Python 3.12)

    cd server
    python -m venv .venv
    .venv\Scripts\activate            # Windows
    source .venv/bin/activate         # macOS / Linux
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000

Перевірка: http://127.0.0.1:8000/docs
У другому терміналі: `python send_test.py фото.jpg`

## Модель AI (один раз)

    pip install -r requirements-export.txt
    python export_model.py
    python predict.py фото.jpg

Модель: linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification (Hugging Face),
38 класів PlantVillage. Ліцензія на сторінці моделі позначена як "other" без пояснення.

## Розгортання на Render
New -> Web Service -> цей репозиторій:

| Поле | Значення |
|---|---|
| Root Directory | server |
| Build Command | pip install -r requirements.txt |
| Start Command | uvicorn main:app --host 0.0.0.0 --port $PORT |
| Instance Type | Free |
| Environment: PYTHON_VERSION | 3.12.8 |
| Environment: API_KEY | ваш довгий випадковий рядок |

## Обмеження
- Результат AI - попередня оцінка, а не діагноз.
- Модель знає лише культури з PlantVillage; на фото з теплиці точність може бути значно нижчою.
- На безкоштовному Render файли (фото, SQLite) зникають після перезапуску.
- GET-запити відкриті для всіх, хто знає адресу.
