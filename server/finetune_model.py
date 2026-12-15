"""Донавчання MobileNetV2 на реальних фотографіях із теплиці та експорт в ONNX.

Структура папки dataset/:
  dataset/
    Tomato___healthy/
    Tomato___Early_blight/
    Tomato___Late_blight/
    ...

Запуск (локально, із залежностями з requirements-export.txt):
  python finetune_model.py ./dataset --epochs 8
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

try:
    import torch  # pyright: ignore[reportMissingImports]
    from torch import nn  # pyright: ignore[reportMissingImports]
    from torch.utils.data import DataLoader, random_split  # pyright: ignore[reportMissingImports]
    from torchvision import datasets, transforms  # pyright: ignore[reportMissingImports]
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "PyTorch is required. Install it with: pip install torch torchvision"
    ) from exc

try:
    from transformers import AutoImageProcessor, AutoModelForImageClassification  # pyright: ignore[reportMissingImports]
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Transformers is required. Install it with: pip install transformers"
    ) from exc

BASE_MODEL = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
OUT_DIR = Path(__file__).parent / "models"


class OnlyLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).logits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path, help="Шлях до папки з класами фото")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    processor = AutoImageProcessor.from_pretrained(BASE_MODEL)
    crop = processor.crop_size["height"]
    mean, std = list(processor.image_mean), list(processor.image_std)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(crop, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(processor.size["shortest_edge"]),
        transforms.CenterCrop(crop),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    full_ds = datasets.ImageFolder(args.data_dir, transform=train_tf)
    class_names = full_ds.classes
    val_len = max(1, int(0.2 * len(full_ds)))
    train_len = len(full_ds) - val_len
    train_ds, val_ds = random_split(full_ds, [train_len, val_len])
    val_ds.dataset = datasets.ImageFolder(args.data_dir, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(class_names),
        ignore_mismatched_sizes=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(pixel_values=x).logits, y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(pixel_values=x).logits.argmax(dim=1)
                correct += int((preds == y).sum())
                total += len(y)
        print(f"Епоха {epoch}/{args.epochs} — точність на валідації: {correct / max(1, total):.1%}")

    OUT_DIR.mkdir(exist_ok=True)
    export_model = OnlyLogits(model.cpu()).eval()
    onnx_path = OUT_DIR / "plant.onnx"
    torch.onnx.export(
        export_model,
        torch.zeros(1, 3, crop, crop),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    meta = {
        "source": f"finetuned:{BASE_MODEL}",
        "resize_shortest": processor.size["shortest_edge"],
        "crop": crop,
        "mean": mean,
        "std": std,
        "labels": class_names,
    }
    (OUT_DIR / "labels.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Перевірка ONNX
    test_in = np.random.rand(1, 3, crop, crop).astype(np.float32)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sess.run(None, {"pixel_values": test_in})
    print(f"Модель збережено: {onnx_path} ({len(class_names)} класів)")


if __name__ == "__main__":
    main()