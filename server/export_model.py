"""Один раз запустити на своєму комп'ютері: завантажує готову модель і
зберігає models/plant.onnx та models/labels.json."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

import ai

NAME = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
OUT = Path(__file__).parent / "models"


class OnlyLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).logits


processor = AutoImageProcessor.from_pretrained(NAME)
model = OnlyLogits(AutoModelForImageClassification.from_pretrained(NAME)).eval()
labels = model.model.config.id2label

meta = {
    "source": NAME,
    "resize_shortest": processor.size["shortest_edge"],
    "crop": processor.crop_size["height"],
    "mean": list(processor.image_mean),
    "std": list(processor.image_std),
    "labels": [labels[i] for i in range(len(labels))],
}
OUT.mkdir(exist_ok=True)
crop = meta["crop"]
torch.onnx.export(
    model, torch.zeros(1, 3, crop, crop), str(OUT / "plant.onnx"),
    input_names=["pixel_values"], output_names=["logits"],
    opset_version=17, dynamo=False,
)
(OUT / "labels.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

# Перевірка: ONNX має давати той самий результат, що й оригінальна модель
test = np.random.rand(1, 3, crop, crop).astype(np.float32)
with torch.no_grad():
    expected = model(torch.from_numpy(test)).numpy()
session = ort.InferenceSession(str(OUT / "plant.onnx"), providers=["CPUExecutionProvider"])
actual = session.run(None, {"pixel_values": test})[0]
difference = float(np.abs(expected - actual).max())
assert difference < 1e-3, f"ONNX відрізняється від оригіналу: {difference}"
print(f"Готово! Класів: {len(meta['labels'])}, різниця з оригіналом: {difference:.6f}")
for label in meta["labels"]:
    print(f"  {ai.categorize(label):10} {label}")
