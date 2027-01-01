"""Train the HAR LSTM: python -m train.train_lstm --sensor both."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.optim import Adam

from data_preprocessing.cnn_dataloader import get_dataloader
from data_preprocessing.cnn_preprocessing import activitys_dir, get_feature_cols
from models.Lstm import LSTMModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def compute_metrics(preds, labels, num_classes):
    predictions = preds.argmax(dim=1)
    class_ids = list(range(num_classes))
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels.numpy(), predictions.numpy(), labels=class_ids,
        average="macro", zero_division=0,
    )
    metrics = {
        "accuracy": (predictions == labels).float().mean().item(),
        "precision": float(precision),
        "recall": float(recall),
        "macro_f1": float(f1),
    }
    matrix = confusion_matrix(labels.numpy(), predictions.numpy(), labels=class_ids)
    return metrics, matrix


def train_one_epoch(train_loader, device, model, optimizer, criterion):
    model.train()
    loss_sum = 0.0
    weight_sum = 0.0
    for data, labels in train_loader:
        # The shared CNN loader returns (batch, channels, time).
        data = data.to(device).permute(0, 2, 1).contiguous()
        labels = labels.to(device)
        optimizer.zero_grad()
        logits, _, _ = model(data)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_weight = (
            criterion.weight[labels].sum().item()
            if criterion.weight is not None else labels.numel()
        )
        loss_sum += loss.item() * batch_weight
        weight_sum += batch_weight
    return model, loss_sum / weight_sum


def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    loss_sum = 0.0
    weight_sum = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data, labels in loader:
            data = data.to(device).permute(0, 2, 1).contiguous()
            labels = labels.to(device)
            logits, _, _ = model(data)
            loss = criterion(logits, labels)
            batch_weight = (
                criterion.weight[labels].sum().item()
                if criterion.weight is not None else labels.numel()
            )
            loss_sum += loss.item() * batch_weight
            weight_sum += batch_weight
            all_preds.append(logits.cpu())
            all_labels.append(labels.cpu())

    predictions = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    metrics, matrix = compute_metrics(predictions, labels, num_classes)
    return loss_sum / weight_sum, metrics, matrix, predictions, labels


def train_loop(
    sensor_type="acc", num_epochs=20, batch_size=50, lr=0.002,
    window_size=128, stride=19, seed=42, data_path=None, output_dir=PROJECT_ROOT,
    hidden_dim=30, layer_dim=2, dropout=0.2, recurrent_dropout=0.2, dense_dim=15,
    evaluate_test=False,
):
    if num_epochs < 1:
        raise ValueError("num_epochs must be at least 1")
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 for BatchNorm")
    if lr <= 0 or window_size < 1 or stride < 1:
        raise ValueError("lr, window_size and stride must be positive")

    if hidden_dim < 1 or layer_dim < 1 or dense_dim < 1:
        raise ValueError("hidden_dim, layer_dim and dense_dim must be positive")
    if not 0 <= dropout < 1 or not 0 <= recurrent_dropout < 1:
        raise ValueError("dropout and recurrent_dropout must be in [0, 1)")

    torch.manual_seed(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    data_path = Path(activitys_dir if data_path is None else data_path).resolve()
    print(
        f"Starte LSTM-Training | Modus: {sensor_type} | Device: {device} "
        f"| Epochs: {num_epochs} | Batch: {batch_size} "
        f"| Window: {window_size} | Stride: {stride}",
        flush=True,
    )
    train_loader, val_loader, test_loader, label_map, normalization = get_dataloader(
        sensor_type=sensor_type, batch_size=batch_size, window_size=window_size,
        stride=stride, seed=seed, data_path=data_path, return_stats=True,
    )
    if len(train_loader) == 0:
        raise ValueError("No complete training batch; reduce batch_size")
    print(
        f"Windows | Train: {len(train_loader.dataset)} "
        f"| Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}",
        flush=True,
    )

    num_classes = len(label_map)
    in_channels = train_loader.dataset.X.shape[1]
    class_counts = torch.bincount(train_loader.dataset.y, minlength=num_classes).float()
    if (class_counts == 0).any():
        missing = [name for name, label in label_map.items() if class_counts[label] == 0]
        raise ValueError(f"Classes without training windows: {missing}")
    class_weights = len(train_loader.dataset) / (num_classes * class_counts)
    model_config = {
        "input_dim": in_channels, "hidden_dim": hidden_dim, "layer_dim": layer_dim,
        "output_dim": num_classes, "dropout": dropout,
        "recurrent_dropout": recurrent_dropout, "dense_dim": dense_dim,
    }
    model = LSTMModel(**model_config).to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    output_dir = Path(output_dir).resolve()
    run_tag = f"{sensor_type}_w{window_size}_s{stride}_seed{seed}_{uuid4().hex}"
    run_dir = output_dir / "evaluation" / "lstm_runs" / run_tag
    run_dir.mkdir(parents=True, exist_ok=False)
    save_path = run_dir / "best_model.pt"
    result_path = run_dir / "results.json"
    print(f"Ausgabeordner: {run_dir}", flush=True)
    config = {
        "sensor_type": sensor_type, "num_epochs": num_epochs,
        "batch_size": batch_size, "lr": lr, "window_size": window_size,
        "stride": stride, "seed": seed, "data_path": str(data_path),
        "evaluate_test": evaluate_test, "run_id": run_tag,
    }
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, num_epochs + 1):
        model, train_loss = train_one_epoch(train_loader, device, model, optimizer, criterion)
        val_loss, val_metrics, _, _, _ = evaluate(
            model, val_loader, criterion, device, num_classes,
        )
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_metrics": val_metrics,
        })
        marker = ""
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            torch.save({
                "model_state_dict": best_state, "model_config": model_config,
                "label_map": label_map, "config": config,
                "best_epoch": best_epoch, "val_metrics": val_metrics,
                # Normalize (batch, channels, time) before the LSTM transpose.
                "normalization": normalization,
                "feature_cols": get_feature_cols(sensor_type),
            }, save_path)
            marker = "  <-- best!"
        print(
            f"Epoch [{epoch:2d}/{num_epochs}] | Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.3f} "
            f"| Val Macro-F1: {val_metrics['macro_f1']:.3f}{marker}",
            flush=True,
        )

    model.load_state_dict(best_state)
    class_names = [name for name, _ in sorted(label_map.items(), key=lambda item: item[1])]
    results = {
        "config": config, "model_config": model_config, "label_map": label_map,
        "best_epoch": best_epoch, "history": history,
    }
    evaluation_splits = [("validation", val_loader)]
    if evaluate_test:
        evaluation_splits.append(("test", test_loader))
    for split_name, loader in evaluation_splits:
        loss, metrics, matrix, predictions, labels = evaluate(
            model, loader, criterion, device, num_classes,
        )
        report_args = {
            "labels": list(range(num_classes)), "target_names": class_names,
            "zero_division": 0,
        }
        results[split_name] = {
            "loss": loss, "metrics": metrics, "confusion_matrix": matrix.tolist(),
            "classification_report": classification_report(
                labels.numpy(), predictions.argmax(dim=1).numpy(),
                output_dict=True, **report_args,
            ),
        }
        print(f"\n{split_name.capitalize()} | Loss: {loss:.4f} | Metrics: {metrics}")
        print(classification_report(
            labels.numpy(), predictions.argmax(dim=1).numpy(), **report_args,
        ))
        print(f"Confusion Matrix ({split_name}):\n{matrix}")

    with result_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"\nBestes Modell aus Epoch {best_epoch}: {save_path}")
    print(f"Ergebnisse: {result_path}")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Trainiere LSTM fuer Human Activity Recognition")
    parser.add_argument("--sensor", default="acc", choices=["acc", "gyro", "both"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=19)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=30)
    parser.add_argument("--layer-dim", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--recurrent-dropout", type=float, default=0.2)
    parser.add_argument("--dense-dim", type=int, default=15)
    parser.add_argument(
        "--evaluate-test", action="store_true",
        help="Testsplit nach abgeschlossener Modellauswahl explizit auswerten",
    )
    parser.add_argument("--data-path", type=Path, default=None, help="Pfad zum activity-Ordner")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_loop(
        sensor_type=args.sensor, num_epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, window_size=args.window_size, stride=args.stride, seed=args.seed,
        data_path=args.data_path, output_dir=args.output_dir,
        hidden_dim=args.hidden_dim, layer_dim=args.layer_dim,
        dropout=args.dropout, recurrent_dropout=args.recurrent_dropout,
        dense_dim=args.dense_dim, evaluate_test=args.evaluate_test,
    )
