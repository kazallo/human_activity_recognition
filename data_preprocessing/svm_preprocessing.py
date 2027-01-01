# studie zeigt, dass z-score normalization für svm am besten klappt sowohl auf rohdaten
# als auch auf selected features -> https://pmc.ncbi.nlm.nih.gov/articles/PMC13568227/#sec3-sensors-26-05353

from data_preprocessing.cnn_preprocessing import split_persons
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

path = "../data/activity"
csv_path = "../data/feature_extraction/feature_extraction_svm.csv"
metadata_cols = ["id", "activity", "person", "file", "window_start"]

imputer = SimpleImputer(strategy="median", add_indicator=True)
scaler = StandardScaler()

train_persons, val_persons, test_persons = split_persons(path)
df = pd.read_csv(csv_path)
print(df.columns)

train_mask = df["person"].isin(train_persons)
train_df = df[train_mask]
X_train = train_df.drop(columns=metadata_cols)
y_train = train_df["activity"]

val_mask = df["person"].isin(val_persons)
val_df = df[val_mask]
X_val = val_df.drop(columns=metadata_cols)
y_val = val_df["activity"]

test_mask = df["person"].isin(test_persons)
test_df = df[test_mask]
X_test = test_df.drop(columns=metadata_cols)
y_test = test_df["activity"]

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)