# human_activity_recognition
Comparision between accelerometer data and gyroscope data in activity recognition. Does accelerometer data alone suffice for the acurate classification of activities and when does the classification of certain activities benefit from additional gyroscope data?

## LSTM sensor comparison

```powershell
uv run python -m train.train_lstm
```

Runs sequentially: evaluate the saved both-sensor model, train/evaluate acc, then train/evaluate gyro. Training parameters come from `models/lstm_best/results.json`. Each step prints the validation classification report and confusion matrix. The test split is not evaluated.
