# human_activity_recognition
Comparision between accelerometer data and gyroscope data in activity recognition. Does accelerometer data alone suffice for the acurate classification of activities and when does the classification of certain activities benefit from additional gyroscope data?

## LSTM hyperparameter tuning

```powershell
uv run python -m train.lstm_hyperparameter_tuning --sensor both --trials 20 --epochs 20
```

Optuna searches learning rate, hidden dimension, layer count, dropout and batch size to maximize validation Macro-F1. Person split (seed 42), window size (75) and stride (19) stay fixed. The test split is not evaluated.

Each search saves all trial scores and the best parameters in `evaluation/lstm_tuning/<run>/results.json`, alongside individual training reports and checkpoints. Results are saved after each completed trial. Each invocation starts a new in-memory study; JSON is an export, not a resumable Optuna study.
