import argparse
import copy
import json
import os
import torch
import torch.nn as nn
from torch.optim import SGD
from sklearn.metrics import confusion_matrix, classification_report

from models.Cnn import CNN
from data_preprocessing.cnn_dataloader import get_dataloader


def compute_metrics(preds, labels, num_classes=10):
    preds_class = torch.argmax(preds, dim=1)
    metrics = {}

    correct = (preds_class == labels).sum().item()
    metrics["accuracy"] = correct / len(labels)

    precision_list, recall_list, f1_list = [], [], []
    for cls in range(num_classes):
        TP = ((preds_class == cls) & (labels == cls)).sum().item()
        FP = ((preds_class == cls) & (labels != cls)).sum().item()
        FN = ((preds_class != cls) & (labels == cls)).sum().item()

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)

    metrics["precision"] = sum(precision_list) / num_classes
    metrics["recall"] = sum(recall_list) / num_classes
    metrics["macro_f1"] = sum(f1_list) / num_classes
    matrix = confusion_matrix(labels.cpu(), preds_class.cpu())
    return metrics, matrix


def train_one_epoch(train_loader, device, model, optimizer, criterion):
    model.train()
    running_loss = 0.0
    for data, labels in train_loader:
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    return model, running_loss / len(train_loader)


def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data, labels in loader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            all_preds.append(outputs)
            all_labels.append(labels)

    avg_loss = running_loss / len(loader)
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    metrics, matrix = compute_metrics(all_preds, all_labels, num_classes=num_classes)
    return avg_loss, metrics, matrix, all_preds, all_labels


def train_loop(sensor_type="acc", num_epochs=20, batch_size=64, lr=0.01, window_size=75, stride=19, seed=42):
    torch.manual_seed(seed)
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(
        f"Starte Training | Modus: {sensor_type} | Device: {device} "
        f"| Epochs: {num_epochs} | Batch: {batch_size} | Window: {window_size} | Stride: {stride}"
    )

    train_loader, val_loader, test_loader, label_map = get_dataloader(
        sensor_type=sensor_type,
        batch_size=batch_size,
        window_size=window_size,
        stride=stride,
        seed=seed,
    )
    num_classes = len(label_map)
    in_channels = train_loader.dataset.X.shape[1]  # 12 für acc/gyro, 24 für both

    y_train = train_loader.dataset.y
    class_counts = torch.bincount(y_train, minlength=num_classes).float()
    class_weights = len(y_train) / (num_classes * class_counts)

    model = CNN(in_channels=in_channels, num_classes=num_classes).to(device)
    optimizer = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    run_tag = f"{sensor_type}_w{window_size}_s{stride}"
    save_path = f"models/checkpoints/best_cnn_{run_tag}.pt"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None

    for epoch in range(num_epochs):
        model, train_loss = train_one_epoch(train_loader, device, model, optimizer, criterion)
        val_loss, val_metrics, _, _, _ = evaluate(model, val_loader, criterion, device, num_classes)

        marker = ""
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)
            marker = "  <-- best!"

        print(
            f"Epoch [{epoch+1:2d}/{num_epochs}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val Acc: {val_metrics['accuracy']:.3f} "
            f"| Val Macro-F1: {val_metrics['macro_f1']:.3f}{marker}"
        )

    model.load_state_dict(best_state)
    val_loss, val_metrics, val_matrix, val_preds, val_labels = evaluate(
        model, val_loader, criterion, device, num_classes
    )
    class_names = list(label_map.keys())
    preds_class = torch.argmax(val_preds, dim=1)

    print(f"\nBestes Modell ({sensor_type}) aus Epoch {best_epoch} gespeichert unter: {save_path}")
    print(
        f"- Val Loss:      {val_loss:.4f}\n"
        f"- Val Accuracy:  {val_metrics['accuracy']:.4f}\n"
        f"- Val Precision: {val_metrics['precision']:.4f}\n"
        f"- Val Recall:    {val_metrics['recall']:.4f}\n"
        f"- Val Macro-F1:  {val_metrics['macro_f1']:.4f}\n"
    )
    print(classification_report(val_labels.cpu(), preds_class.cpu(), target_names=class_names))
    print("Confusion Matrix (Val):\n", val_matrix)

    os.makedirs("evaluation", exist_ok=True)
    result_path = f"evaluation/val_results_{run_tag}.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "sensor_type": sensor_type,
                "in_channels": in_channels,
                "window_size": window_size,
                "stride": stride,
                "best_epoch": best_epoch,
                "val_loss": val_loss,
                "metrics": val_metrics,
                "classes": class_names,
                "confusion_matrix": val_matrix.tolist(),
            },
            f,
            indent=2,
        )
    print(f"Ergebnisse gespeichert unter: {result_path}")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Trainiere 1D-CNN für Human Activity Recognition")
    parser.add_argument("--sensor", type=str, default="acc", choices=["acc", "gyro", "both"], help="Sensor-Modus")
    parser.add_argument("--epochs", type=int, default=20, help="Anzahl Epochen")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch-Größe")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning Rate")
    parser.add_argument("--window-size", type=int, default=75, help="Fenstergröße in Zeitschritten (50 Hz)")
    parser.add_argument("--stride", type=int, default=19, help="Schrittweite (Stride) in Zeitschritten")
    parser.add_argument("--seed", type=int, default=42, help="Random Seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_loop(
        sensor_type=args.sensor,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        window_size=args.window_size,
        stride=args.stride,
        seed=args.seed,
    )
