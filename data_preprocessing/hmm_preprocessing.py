import numpy as np

from data_preprocessing.cnn_preprocessing import (
    get_label_map,
    load_split_data,
    normalize_splits,
    split_persons,
)


def to_hmm_sequences(X):
    """
    Konvertiert Fenster-Array (N, C, T) in das 2D-Sequenzformat fuer hmmlearn:
    - X_seq:   (N * T, C)  (alle Fenster untereinander gestapelt)
    - lengths: [T, T, ...] (Laenge jedes einzelnen Fensters)
    """
    n_samples, n_channels, seq_len = X.shape
    X_seq = np.transpose(X, (0, 2, 1)).reshape(-1, n_channels)
    lengths = [seq_len] * n_samples
    return X_seq, lengths


def get_hmm_data(sensor_type="acc", window_size=75, stride=19, seed=42):
    """
    Laedt und normalisiert die Daten mit exakt demselben Personen-Split,
    Label-Mapping und Windowing wie das CNN, damit alle Modelle 1:1 vergleichbar bleiben.
    """
    train_persons, val_persons, test_persons = split_persons(seed=seed)
    label_map = get_label_map()

    X_train, y_train = load_split_data(
        allowed_persons=train_persons,
        label_map=label_map,
        sensor_type=sensor_type,
        window_size=window_size,
        stride=stride,
    )
    X_val, y_val = load_split_data(
        allowed_persons=val_persons,
        label_map=label_map,
        sensor_type=sensor_type,
        window_size=window_size,
        stride=stride,
    )
    X_test, y_test = load_split_data(
        allowed_persons=test_persons,
        label_map=label_map,
        sensor_type=sensor_type,
        window_size=window_size,
        stride=stride,
    )

    X_train, X_val, X_test = normalize_splits(X_train, X_val, X_test)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), label_map


if __name__ == "__main__":
    (X_train, y_train), (X_val, y_val), (X_test, y_test), label_map = get_hmm_data(sensor_type="acc")
    X_seq, lengths = to_hmm_sequences(X_train)
    print("Train Fenster:", X_train.shape, "| Val:", X_val.shape, "| Test:", X_test.shape)
    print("HMM-Sequenzform:", X_seq.shape, "| Anzahl Sequenzen:", len(lengths), "| Laenge je Fenster:", lengths[0])
