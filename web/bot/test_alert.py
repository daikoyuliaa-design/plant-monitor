"""Імітує, що AI знайшов хворобу на останньому фото (поки справжньої моделі немає).

1. Запустіть сервер і надішліть фото:  python send_test.py фото.jpg
2. Запустіть бота:                     python bot.py
3. Запустіть цей файл (з папки web/bot): python test_alert.py
За хвилину бот надішле сповіщення. Працює лише з локальною базою server/data.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import storage  # noqa: E402

rows = storage.history(None, 1)
if not rows:
    sys.exit("У базі немає записів. Спершу: python send_test.py фото.jpg")
storage.set_ai(rows[0]["id"], "done",
               {"label": "Tomato with Late Blight", "category": "fungal", "confidence": 0.91})
print(f"Запису #{rows[0]['id']} додано тестовий результат AI. Чекайте сповіщення (до 1 хвилини).")
