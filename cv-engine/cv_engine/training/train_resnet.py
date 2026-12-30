"""PyTorch ResNet-18 Transfer-Learning Pipeline for Road Surface Severity Classification."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_resnet18(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_resnet(
    data_dir: Path,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 3e-4,
    output_dir: Path = Path("artifacts/resnet"),
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(str(data_dir / "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(str(data_dir / "val"), transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = build_resnet18(num_classes=len(train_ds.classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "resnet18_severity.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += int((preds == labels).sum())
                total += labels.size(0)
        acc = correct / max(total, 1)
        if acc >= best_acc:
            best_acc = acc
            torch.save(model.state_dict(), best_path)
        print(f"Epoch {epoch}/{epochs} - val_acc={acc:.4f} (best={best_acc:.4f})")

    # Export best ResNet checkpoint to ONNX
    model.load_state_dict(torch.load(best_path, map_location="cpu"))
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model.cpu(),
        dummy,
        str(output_dir / "resnet18_severity.onnx"),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
    )
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-18 road surface severity classifier")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train_resnet(args.data_dir, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
