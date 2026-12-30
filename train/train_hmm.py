import argparse
import json
import os
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data_preprocessing.hmm_preprocessing import get_hmm_data
from models.hmm import HMMClassifier

# Individuelle Anzahl Hidden States (Bewegungsphasen) pro Aktivitaet — hier beliebig anpassbar!
STATES_PER_ACTIVITY = {
    "sitting": 2,        # kaum Bewegung / statische Haltung
    "drinking": 3,       # heben -> trinken -> absetzen
    "shaking_hands": 3,  # ausstrecken -> schuetteln -> loesen
    "wash_hands": 3,     # gleichmaessiges Reiben/Drehen
    "walking": 4,        # zyklischer Gang-Ablauf
    "running": 4,        # zyklischer Lauf-Ablauf
    "stairs_up": 4,      # Treppen-Schrittzyklus hoch
    "stairs_down": 4,    # Treppen-Schrittzyklus runter
    "squats": 5,         # stehen -> runter -> tiefpunkt -> hoch -> stehen
    "jumping_jacks": 5,  # ausgang -> aufwaerts -> oben -> abwaerts -> ausgang
}


def train_hmm(
    sensor_type="acc",
    n_components=None,
    covariance_type="diag",
    n_iter=50,
    window_size=75,
    stride=19,
    seed=42,
):
    (X_train, y_train), (X_val, y_val), (X_test, y_test), label_map = get_hmm_data(
        sensor_type=sensor_type,
        window_size=window_size,
        stride=stride,
        seed=seed,
    )
    class_names = list(label_map.keys())

    # Wenn --n-components nicht explizit gesetzt ist, nutze STATES_PER_ACTIVITY
    if n_components is None:
        states_config = {label_idx: STATES_PER_ACTIVITY.get(act, 4) for act, label_idx in label_map.items()}
        states_tag = "custom"
    else:
        states_config = n_components
        states_tag = f"s{n_components}"

    print(
        f"Starte HMM-Training | Modus: {sensor_type} | States: {states_tag} "
        f"| Cov: {covariance_type} | Window: {window_size} | Stride: {stride}"
    )
    if isinstance(states_config, dict):
        print("States pro Aktivitaet:", {act: STATES_PER_ACTIVITY.get(act, 4) for act in class_names})

    clf = HMMClassifier(
        n_components=states_config,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision": float(precision_score(y_val, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
    }
    val_matrix = confusion_matrix(y_val, y_pred)

    run_tag = f"{sensor_type}_{states_tag}_{covariance_type}_w{window_size}_st{stride}"
    save_path = f"models/checkpoints/best_hmm_{run_tag}.joblib"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(clf, save_path)

    print(f"\nHMM ({sensor_type}) gespeichert unter: {save_path}")
    print(
        f"- Val Accuracy:  {metrics['accuracy']:.4f}\n"
        f"- Val Precision: {metrics['precision']:.4f}\n"
        f"- Val Recall:    {metrics['recall']:.4f}\n"
        f"- Val Macro-F1:  {metrics['macro_f1']:.4f}\n"
    )
    print(classification_report(y_val, y_pred, target_names=class_names, zero_division=0))
    print("Confusion Matrix (Val):\n", val_matrix)

    os.makedirs("evaluation", exist_ok=True)
    result_path = f"evaluation/val_results_hmm_{run_tag}.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "hmm",
                "sensor_type": sensor_type,
                "states": STATES_PER_ACTIVITY if n_components is None else n_components,
                "covariance_type": covariance_type,
                "window_size": window_size,
                "stride": stride,
                "metrics": metrics,
                "classes": class_names,
                "confusion_matrix": val_matrix.tolist(),
            },
            f,
            indent=2,
        )
    print(f"Ergebnisse gespeichert unter: {result_path}")
    return clf, metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Trainiere GaussianHMM-Klassifikator fuer HAR")
    parser.add_argument(
        "--sensor",
        type=str,
        default="all",
        choices=["all", "acc", "gyro", "both"],
        help="Sensor-Modus ('all' trainiert acc, gyro und both nacheinander)",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=None,
        help="Feste Anzahl Hidden States fuer alle Klassen (leer lassen = STATES_PER_ACTIVITY nutzen)",
    )
    parser.add_argument("--cov-type", type=str, default="diag", choices=["diag", "full", "spherical", "tied"])
    parser.add_argument("--n-iter", type=int, default=50, help="EM-Iterationen")
    parser.add_argument("--window-size", type=int, default=75)
    parser.add_argument("--stride", type=int, default=19)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sensor_modes = ["acc", "gyro", "both"] if args.sensor == "all" else [args.sensor]

    summary = {}
    for mode in sensor_modes:
        print("\n" + "=" * 60)
        _, metrics = train_hmm(
            sensor_type=mode,
            n_components=args.n_components,
            covariance_type=args.cov_type,
            n_iter=args.n_iter,
            window_size=args.window_size,
            stride=args.stride,
            seed=args.seed,
        )
        summary[mode] = metrics

    if len(summary) > 1:
        print("\n" + "=" * 60)
        print("HMM Gesamtvergleich (Validation):")
        for mode, m in summary.items():
            print(
                f"  {mode:4s} | Acc: {m['accuracy']:.4f} | Precision: {m['precision']:.4f} "
                f"| Recall: {m['recall']:.4f} | Macro-F1: {m['macro_f1']:.4f}"
            )
