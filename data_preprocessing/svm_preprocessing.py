# studie zeigt, dass z-score normalization für svm am besten klappt sowohl auf rohdaten
# als auch auf selected features -> https://pmc.ncbi.nlm.nih.gov/articles/PMC13568227/#sec3-sensors-26-05353

from data_preprocessing.cnn_preprocessing import split_persons
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

path = "../data/activity"
csv_path = "../data/feature_extraction/feature_extraction_svm.csv"
metadata_cols = ["id", "activity", "person", "file", "window_start"]

def get_feature_cols(df, sensor_type="both"):
    if sensor_type not in ("acc", "gyro", "both"):
        raise ValueError(f"Unbekannter Sensortyp: {sensor_type}")

    feature_cols = df.drop(columns=metadata_cols).columns
    if sensor_type == "both":
        return feature_cols.tolist()

    return [col for col in feature_cols if sensor_type in col.split("_")]


def prepare_data(sensor_type="both", seed=42, return_preprocessing=False):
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

    imputer = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()

    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    data = (X_train, y_train, X_val, y_val, X_test, y_test)
    if return_preprocessing:
        return (*data, {"imputer": imputer, "scaler": scaler, "feature_cols": feature_cols})
    return data
