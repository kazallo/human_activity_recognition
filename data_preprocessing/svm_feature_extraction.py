# features extracted in this study: Fast Fourier Transform (FFT), 
# spectral energy, spectral entropy, and dominant frequency
import os
import sklearn
import numpy as np 
import pandas as pd 

from data_preprocessing.utils_feature_exctraction import *

folder_path = "../data/activity"

actvities = os.listdir(folder_path)
df = pd.DataFrame(columns=["id", "activity", "person"])

cntr = 0
for act in actvities:
    path = folder_path + f"/{act}"
    content = os.listdir(path)

    for csv in content:
        df.loc[cntr] = {
            "id" : cntr,
            "activity" : act,
            "person" : csv[9:12]
        }
        cntr += 1

path = "../data/activity/catch_ball/20261117_P03_S03_SC01_catch_ball_496.01_497.71.csv"
df1, df2, df3, df4 = split_dataset_sensors(path)

x, y, z = basic_static_vals(df1, "acc")

print(df1.head())
print(x, y, z)