import pandas as pd
import json
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

from data_preprocessing.cnn_preprocessing import split_persons
from data_preprocessing.svm_preprocessing import get_feature_cols
from sklearn.utils.class_weight import compute_sample_weight

path = "../data/activity"
csv_path = "../data/feature_extraction/feature_extraction_svm.csv"


def prepare_data(sensor_type="both", seed=42):
    df = pd.read_csv(csv_path)
    feature_cols = get_feature_cols(df, sensor_type)
    train_persons, val_persons, test_persons = split_persons(path, seed=seed)

    train_df = df[df["person"].isin(train_persons)]
    val_df = df[df["person"].isin(val_persons)]
    test_df = df[df["person"].isin(test_persons)]

    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train = train_df["activity"]
    y_val = val_df["activity"]
    y_test = test_df["activity"]

    return X_train, y_train, X_val, y_val, X_test, y_test


if __name__ == "__main__":
    sensor_type = "gyro"
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data(sensor_type=sensor_type)

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train)
    y_val = encoder.transform(y_val)
    y_test = encoder.transform(y_test)

    weights = compute_sample_weight("balanced", y_train)

    xgb = XGBClassifier(random_state=42)
    xgb.fit(X_train, y_train, sample_weight=weights)

    #no weights
    #xgb = XGBClassifier(random_state=42)
    #xgb.fit(X_train, y_train)

    y_pred = xgb.predict(X_val)

    print(classification_report(y_val, y_pred, labels=range(len(encoder.classes_)),target_names=encoder.classes_, zero_division=0,))
    print(confusion_matrix(y_val, y_pred, labels=range(len(encoder.classes_))))

    save_dir = Path(__file__).resolve().parents[1] / "models" / "xgboost" / sensor_type
    save_dir.mkdir(parents=True, exist_ok=True)
    xgb.save_model(save_dir / "model.json")
    metadata = {
        "sensor_type": sensor_type,
        "classes": encoder.classes_.tolist(),
        "feature_cols": X_train.columns.tolist(),
        "class_weight": "balanced",
        "seed": 42,
    }
    (save_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Modell gespeichert: {save_dir}")

# was ich noch machen muss:
# svm auch mit name is main und classification report auch bei zero divsion = 0 machen
