# features extracted in this study: Fast Fourier Transform (FFT), 
# spectral energy, spectral entropy, and dominant frequency
import os
import sklearn
import numpy as np 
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

    for csv in content:
        filepath = path + f"/{csv}"
        dfs = split_dataset_sensors(filepath)
        sampling_rate = 50  # Hz
        person = csv[9:12]

        if person == "P03":
            continue

        data = {
                "id" : cntr,
                "activity" : act,
                "person" : person
            }

        for i, location  in enumerate(sensor_locations):

            static_vals_acc = basic_static_vals_per_ax(dfs[i], "acc", location)
            static_vals_gyro = basic_static_vals_per_ax(dfs[i], "gyro", location)
            spectral_vals_acc = spectral_vals_per_ax(dfs[i], "acc", location, sampling_rate)
            spectral_vals_gyro = spectral_vals_per_ax(dfs[i], "gyro", location, sampling_rate)

            vals = static_vals_acc | static_vals_gyro | spectral_vals_acc | spectral_vals_gyro
            data |= vals

        rows.append(data)
        cntr += 1

df = pd.DataFrame(rows)
#path = "../data/activity/catch_ball/20261117_P03_S03_SC01_catch_ball_496.01_497.71.csv"



print(df.head(-10))
print(df.columns)
