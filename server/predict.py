"""Перевірка моделі на одному фото: python predict.py шлях/до/фото.jpg"""
import sys
from pathlib import Path

import ai

if len(sys.argv) != 2:
    sys.exit("Використання: python predict.py фото.jpg")
if not ai.model_available():
    sys.exit("Немає моделі. Спочатку запустіть export_model.py")
print(ai.analyze(Path(sys.argv[1]).read_bytes()))
