import argparse
import json
from pathlib import Path
from shutil import copy2
from uuid import uuid4

import optuna

from train.train_lstm import PROJECT_ROOT, train_loop


def run_study(sensor_type="both", n_trials=20, num_epochs=20):
    study_dir = PROJECT_ROOT / "evaluation" / "lstm_tuning" / f"{sensor_type}_{uuid4().hex}"
    study_dir.mkdir(parents=True)
    trials = []

    def objective(trial):
        params = {
            "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
            "layer_dim": trial.suggest_int("layer_dim", 1, 2),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.2, 0.4]),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        }
        trial_dir = study_dir / f"trial_{trial.number}"
        train_loop(
            **params, sensor_type=sensor_type, num_epochs=num_epochs,
            window_size=75, stride=19, seed=42,
            output_dir=trial_dir, evaluate_test=False,
        )
        result_path = next(trial_dir.glob("evaluation/lstm_runs/*/results.json"))
        result = json.loads(result_path.read_text(encoding="utf-8"))
        score = result["validation"]["metrics"]["macro_f1"]
        trials.append({
            "trial": trial.number, "params": params, "macro_f1": score,
            "result_path": str(result_path),
        })
        summary = {
            "sensor": sensor_type, "epochs": num_epochs,
            "window_size": 75, "stride": 19, "seed": 42,
            "best": max(trials, key=lambda item: item["macro_f1"]),
            "trials": trials,
        }
        (study_dir / "results.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8",
        )
        return score

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials)
    best = max(trials, key=lambda item: item["macro_f1"])
    best_run = Path(best["result_path"]).parent
    model_dir = PROJECT_ROOT / "models" / "lstm_best" / sensor_type
    model_dir.mkdir(parents=True, exist_ok=True)
    copy2(best_run / "best_model.pt", model_dir / "best_model.pt")
    copy2(best_run / "results.json", model_dir / "results.json")
    print(f"Bester Validierungs-Macro-F1: {study.best_value:.4f}")
    print(f"Ergebnisse: {study_dir / 'results.json'}")
    print(f"Modell zum Teilen: {model_dir}")
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor", choices=["acc", "gyro", "both"], default="both")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    run_study(args.sensor, args.trials, args.epochs)
