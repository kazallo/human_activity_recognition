# features extracted in this study: Fast Fourier Transform (FFT), 
# spectral energy, spectral entropy, and dominant frequency
import os
import pandas as pd 

from data_preprocessing.utils_feature_exctraction import *

folder_path = "../data/activity"

actvities = os.listdir(folder_path)

cntr = 0
sensor_locations = ["left_wrist", "right_wrist", "torso", "leg"]
rows = []


for act in actvities:
    path = folder_path + f"/{act}"
    content = os.listdir(path)

    if act in ["catch_ball", "throw_ball", "open_door"]:
        continue

    for csv in content:
        if not csv.endswith(".csv"):
            continue
        filepath = path + f"/{csv}"
        dfs = split_dataset_sensors(filepath)
        windows = [create_windows(dfs[0]), create_windows(dfs[1]), create_windows(dfs[2]), create_windows(dfs[3])]
        sampling_rate = 50  # Hz
        person = csv[9:12]

        if person == "P03":
            continue
        for window_idx in range(len(windows[0])):
            data = {
                    "id" : cntr,
                    "activity" : act,
                    "person" : person,
                    "file" : csv,
                    "window_start" : windows[0][window_idx].index[0]
                }

            for i, location  in enumerate(sensor_locations):
                window = windows[i][window_idx]

                static_vals_acc = basic_static_vals_per_ax(window, "acc", location)
                static_vals_gyro = basic_static_vals_per_ax(window, "gyro", location)
                spectral_vals_acc = spectral_vals_per_ax(window, "acc", location, sampling_rate)
                spectral_vals_gyro = spectral_vals_per_ax(window, "gyro", location, sampling_rate)
                magnitude_vals_acc = basic_static_vals_magnitude(window, "acc", location)
                magnitude_vals_gyro = basic_static_vals_magnitude(window, "gyro", location)

                vals = static_vals_acc | static_vals_gyro | spectral_vals_acc | spectral_vals_gyro | magnitude_vals_acc | magnitude_vals_gyro
                data |= vals

            sensor_windows = [windows[i][window_idx] for i in range(4)]

            corr_acc = correlation_sensor_locations(*sensor_windows, "acc")
            corr_gyro = correlation_sensor_locations(*sensor_windows, "gyro")

            data |= corr_acc | corr_gyro

            rows.append(data)
            cntr += 1

df = pd.DataFrame(rows)
print("Feature-Tabelle:", df.shape)
print("Spalten mit fehlenden Werten:")
print(df.isna().sum()[df.isna().any()])


save_path = "../data/feature_extraction/feature_extraction_svm.csv"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
df.to_csv(save_path, index=False)

print("Dataframe als .csv gespeichert.")