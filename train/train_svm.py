from sklearn.svm import SVC
from data_preprocessing.svm_preprocessing import prepare_data
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
import joblib

if __name__ == "__main__":
    sensor_type = "gyro"
    X_train, y_train, X_val, y_val, X_test, y_test, preprocessing = prepare_data(
        sensor_type=sensor_type, return_preprocessing=True,
    )

    #svm = SVC(kernel="rbf", class_weight="balanced")
    svm = SVC(kernel="rbf")
    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_val)

    print(classification_report(y_val, y_pred, zero_division=0))
    print(confusion_matrix(y_val, y_pred))

    save_dir = Path(__file__).resolve().parents[1] / "models" / "svm" / sensor_type
    save_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": svm, **preprocessing, "sensor_type": sensor_type, "seed": 42,
    }, save_dir / "model.joblib")
    print(f"Modell gespeichert: {save_dir}")
