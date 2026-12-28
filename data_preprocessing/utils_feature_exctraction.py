import pandas as pd  
import numpy as np


def split_dataset_sensors(filepath):
    ra_df = pd.read_csv(filepath)
    left_wrist_cols = ra_df.columns[1:7]
    right_wrist_cols = ra_df.columns[7:13]
    torso_cols = ra_df.columns[13:19]
    leg_cols = ra_df.columns[19:]

    print(left_wrist_cols)

    left_wrist_data = ra_df[left_wrist_cols]
    right_wrist_data = ra_df[right_wrist_cols]
    torso_data = ra_df[torso_cols]
    leg_data = ra_df[leg_cols]

    return left_wrist_data, right_wrist_data, torso_data, leg_data


def basic_static_vals(df, sensor):
    df_cols = df.columns[:]
    if sensor == "acc":
        min_x = df[df_cols[0]].min()
        min_y = df[df_cols[1]].min()
        min_z = df[df_cols[2]].min()

        max_x = df[df_cols[0]].max()
        max_y = df[df_cols[1]].max()
        max_z = df[df_cols[2]].max()

        mean_x = df[df_cols[0]].mean()
        mean_y = df[df_cols[1]].mean()
        mean_z = df[df_cols[2]].mean()

        median_x = df[df_cols[0]].median()
        median_y = df[df_cols[1]].median()
        median_z = df[df_cols[2]].median()

        vals = {
                "min_acc_x" : min_x,
                "min_acc_y" : min_y,
                "min_acc_z" : min_z,
                "max_acc_x" : max_x,
                "max_acc_y" : max_y,
                "max_acc_z" : max_z,
                "mean_acc_x" : mean_x,
                "mean_acc_y" : mean_y,
                "mean_acc_z" : mean_z,
                "median_acc_x" : median_x,
                "median_acc_y" : median_y,
                "median_acc_z" : median_z,
            }
        return vals

    if sensor == "gyro":
        min_x = df[df_cols[-3]].min()
        min_y = df[df_cols[-2]].min()
        min_z = df[df_cols[-1]].min()

        max_x = df[df_cols[-3]].max()
        max_y = df[df_cols[-2]].max()
        max_z = df[df_cols[-1]].max()

        mean_x = df[df_cols[-3]].mean()
        mean_y = df[df_cols[-2]].mean()
        mean_z = df[df_cols[-1]].mean()

        median_x = df[df_cols[-3]].median()
        median_y = df[df_cols[-2]].median()
        median_z = df[df_cols[-1]].median()

        vals = {
                "min_gyro_x" : min_x,
                "min_gyro_y" : min_y,
                "min_gyro_z" : min_z,
                "max_gyro_x" : max_x,
                "max_gyro_y" : max_y,
                "max_gyro_z" : max_z,
                "mean_gyro_x" : mean_x,
                "mean_gyro_y" : mean_y,
                "mean_gyro_z" : mean_z,
                "median_gyro_x" : median_x,
                "median_gyro_y" : median_y,
                "median_gyro_z" : median_z,
            }
        
        return vals




