import pandas as pd  
import numpy as np
from scipy.stats import entropy


def split_dataset_sensors(filepath):
    ra_df = pd.read_csv(filepath)
    timestamps_col = ra_df.columns[0]
    left_wrist_cols = ra_df.columns[1:7]
    right_wrist_cols = ra_df.columns[7:13]
    torso_cols = ra_df.columns[13:19]
    leg_cols = ra_df.columns[19:]

    timestamps = ra_df[timestamps_col]
    left_wrist_data = ra_df[left_wrist_cols]
    right_wrist_data = ra_df[right_wrist_cols]
    torso_data = ra_df[torso_cols]
    leg_data = ra_df[leg_cols]

    return (left_wrist_data, right_wrist_data, torso_data, leg_data), timestamps 


def basic_static_vals_per_ax(df, sensor:str, sensor_location:str):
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

        std_x = df[df_cols[0]].std()
        std_y = df[df_cols[1]].std()
        std_z = df[df_cols[2]].std()

        range_x = max_x - min_x
        range_y = max_y - min_y
        range_z = max_z - min_z

        iqr_x = df[df_cols[0]].quantile(0.75) - df[df_cols[0]].quantile(0.25)
        iqr_y = df[df_cols[1]].quantile(0.75) - df[df_cols[1]].quantile(0.25)
        iqr_z = df[df_cols[2]].quantile(0.75) - df[df_cols[2]].quantile(0.25)

        var_x = df[df_cols[0]].var()
        var_y = df[df_cols[1]].var()
        var_z = df[df_cols[2]].var()

        skew_x = df[df_cols[0]].skew()
        skew_y = df[df_cols[1]].skew()
        skew_z = df[df_cols[2]].skew()

        kurt_x = df[df_cols[0]].kurt()
        kurt_y = df[df_cols[1]].kurt()
        kurt_z = df[df_cols[2]].kurt()

        rms_x = (df[df_cols[0]] ** 2).mean() ** 0.5
        rms_y = (df[df_cols[1]] ** 2).mean() ** 0.5
        rms_z = (df[df_cols[2]] ** 2).mean() ** 0.5

        mad_x = (df[df_cols[0]] - mean_x).abs().mean()
        mad_y = (df[df_cols[1]] - mean_y).abs().mean()
        mad_z = (df[df_cols[2]] - mean_z).abs().mean()

        counts_x, _ = np.histogram(df[df_cols[0]], bins=20)
        entropy_x = entropy(counts_x, base=2)
        counts_y, _ = np.histogram(df[df_cols[1]], bins=20)
        entropy_y = entropy(counts_y, base=2)
        counts_z, _ = np.histogram(df[df_cols[2]], bins=20)
        entropy_z = entropy(counts_z, base=2)

        corr_xy = df[df_cols[0]].corr(df[df_cols[1]], method="pearson")
        corr_xz = df[df_cols[0]].corr(df[df_cols[2]], method="pearson")
        corr_yz = df[df_cols[1]].corr(df[df_cols[2]], method="pearson")
        

        vals = {
                sensor_location + "_min_acc_x" : min_x,
                sensor_location + "_min_acc_y" : min_y,
                sensor_location + "_min_acc_z" : min_z,
                sensor_location + "_max_acc_x" : max_x,
                sensor_location + "_max_acc_y" : max_y,
                sensor_location + "_max_acc_z" : max_z,
                sensor_location + "_mean_acc_x" : mean_x,
                sensor_location + "_mean_acc_y" : mean_y,
                sensor_location + "_mean_acc_z" : mean_z,
                sensor_location + "_median_acc_x" : median_x,
                sensor_location + "_median_acc_y" : median_y,
                sensor_location + "_median_acc_z" : median_z,
                sensor_location + "_std_acc_x" : std_x,
                sensor_location + "_std_acc_y" : std_y,
                sensor_location + "_std_acc_z" : std_z,
                sensor_location + "_range_acc_x" : range_x,
                sensor_location + "_range_acc_y" : range_y,
                sensor_location + "_range_acc_z" : range_z,
                sensor_location + "_iqr_acc_x" : iqr_x,
                sensor_location + "_iqr_acc_y" : iqr_y,
                sensor_location + "_iqr_acc_z" : iqr_z,
                sensor_location + "_var_acc_x" : var_x,
                sensor_location + "_var_acc_y" : var_y,
                sensor_location + "_var_acc_z" : var_z,
                sensor_location + "_skew_acc_x" : skew_x,
                sensor_location + "_skew_acc_y" : skew_y,
                sensor_location + "_skew_acc_z" : skew_z,
                sensor_location + "_kurt_acc_x" : kurt_x,
                sensor_location + "_kurt_acc_y" : kurt_y,
                sensor_location + "_kurt_acc_z" : kurt_z,
                sensor_location + "_rms_acc_x" : rms_x,
                sensor_location + "_rms_acc_y" : rms_y,
                sensor_location + "_rms_acc_z" : rms_z,
                sensor_location + "_mad_acc_x" : mad_x,
                sensor_location + "_mad_acc_y" : mad_y,
                sensor_location + "_mad_acc_z" : mad_z,
                sensor_location + "_entropy_acc_x" : entropy_x,
                sensor_location + "_entropy_acc_y" : entropy_y,
                sensor_location + "_entropy_acc_z" : entropy_z,
                sensor_location + "_corr_acc_xy" : corr_xy,
                sensor_location + "_corr_acc_xz" : corr_xz,
                sensor_location + "_corr_acc_yz" : corr_yz,                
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

        std_x = df[df_cols[-3]].std()
        std_y = df[df_cols[-2]].std()
        std_z = df[df_cols[-1]].std()

        range_x = max_x - min_x
        range_y = max_y - min_y
        range_z = max_z - min_z

        iqr_x = df[df_cols[-3]].quantile(0.75) - df[df_cols[-3]].quantile(0.25)
        iqr_y = df[df_cols[-2]].quantile(0.75) - df[df_cols[-2]].quantile(0.25)
        iqr_z = df[df_cols[-1]].quantile(0.75) - df[df_cols[-1]].quantile(0.25)        

        var_x = df[df_cols[-3]].var()
        var_y = df[df_cols[-2]].var()
        var_z = df[df_cols[-1]].var()

        skew_x = df[df_cols[-3]].skew()
        skew_y = df[df_cols[-2]].skew()
        skew_z = df[df_cols[-1]].skew()

        kurt_x = df[df_cols[-3]].kurt()
        kurt_y = df[df_cols[-2]].kurt()
        kurt_z = df[df_cols[-1]].kurt()

        rms_x = (df[df_cols[-3]] ** 2).mean() ** 0.5
        rms_y = (df[df_cols[-2]] ** 2).mean() ** 0.5
        rms_z = (df[df_cols[-1]] ** 2).mean() ** 0.5

        mad_x = (df[df_cols[-3]] - mean_x).abs().mean()
        mad_y = (df[df_cols[-2]] - mean_y).abs().mean()
        mad_z = (df[df_cols[-1]] - mean_z).abs().mean()

        counts_x, _ = np.histogram(df[df_cols[-3]], bins=20)
        entropy_x = entropy(counts_x, base=2)
        counts_y, _ = np.histogram(df[df_cols[-2]], bins=20)
        entropy_y = entropy(counts_y, base=2)
        counts_z, _ = np.histogram(df[df_cols[-1]], bins=20)
        entropy_z = entropy(counts_z, base=2)

        corr_xy = df[df_cols[-3]].corr(df[df_cols[-2]], method="pearson")
        corr_xz = df[df_cols[-3]].corr(df[df_cols[-1]], method="pearson")
        corr_yz = df[df_cols[-2]].corr(df[df_cols[-1]], method="pearson")


        vals = {
                sensor_location + "_min_gyro_x" : min_x,
                sensor_location + "_min_gyro_y" : min_y,
                sensor_location + "_min_gyro_z" : min_z,
                sensor_location + "_max_gyro_x" : max_x,
                sensor_location + "_max_gyro_y" : max_y,
                sensor_location + "_max_gyro_z" : max_z,
                sensor_location + "_mean_gyro_x" : mean_x,
                sensor_location + "_mean_gyro_y" : mean_y,
                sensor_location + "_mean_gyro_z" : mean_z,
                sensor_location + "_median_gyro_x" : median_x,
                sensor_location + "_median_gyro_y" : median_y,
                sensor_location + "_median_gyro_z" : median_z,
                sensor_location + "_std_gyro_x" : std_x,
                sensor_location + "_std_gyro_y" : std_y,
                sensor_location + "_std_gyro_z" : std_z,
                sensor_location + "_range_gyro_x" : range_x,
                sensor_location + "_range_gyro_y" : range_y,
                sensor_location + "_range_gyro_z" : range_z,
                sensor_location + "_iqr_gyro_x" : iqr_x,
                sensor_location + "_iqr_gyro_y" : iqr_y,
                sensor_location + "_iqr_gyro_z" : iqr_z,
                sensor_location + "_var_gyro_x" : var_x,
                sensor_location + "_var_gyro_y" : var_y,
                sensor_location + "_var_gyro_z" : var_z,
                sensor_location + "_skew_gyro_x" : skew_x,
                sensor_location + "_skew_gyro_y" : skew_y,
                sensor_location + "_skew_gyro_z" : skew_z,
                sensor_location + "_kurt_gyro_x" : kurt_x,
                sensor_location + "_kurt_gyro_y" : kurt_y,
                sensor_location + "_kurt_gyro_z" : kurt_z,
                sensor_location + "_rms_gyro_x" : rms_x,
                sensor_location + "_rms_gyro_y" : rms_y,
                sensor_location + "_rms_gyro_z" : rms_z,
                sensor_location + "_mad_gyro_x" : mad_x,
                sensor_location + "_mad_gyro_y" : mad_y,
                sensor_location + "_mad_gyro_z" : mad_z,
                sensor_location + "_entropy_gyro_x" : entropy_x,
                sensor_location + "_entropy_gyro_y" : entropy_y,
                sensor_location + "_entropy_gyro_z" : entropy_z,
                sensor_location + "_corr_gyro_xy" : corr_xy,
                sensor_location + "_corr_gyro_xz" : corr_xz,
                sensor_location + "_corr_gyro_yz" : corr_yz,                

            }
        
        return vals






def basic_static_vals_magnitude(df, sensor:str, sensor_location:str):
    df_cols = df.columns[:]
    if sensor == "acc":
        magnitude = (df[df_cols[0]] ** 2 + df[df_cols[1]] ** 2 + df[df_cols[2]] ** 2) ** 0.5

        min_val = magnitude.min()
        max_val = magnitude.max()
        mean = magnitude.mean()
        median = magnitude.median()
        std = magnitude.std()
        range_val = max_val - min_val
        iqr = magnitude.quantile(0.75) - magnitude.quantile(0.25)
        var = magnitude.var()
        skew = magnitude.skew()
        kurt = magnitude.kurt()
        rms = (magnitude ** 2).mean() ** 0.5

        sma = ((df_cols[0]-df_cols[0].mean()).abs + (df_cols[1]-df_cols[1].mean()).abs + (df_cols[3]-df_cols[3].mean()).abs()).mean()

        energy = (magnitude**2).sum()

        vals = {
                sensor_location + "_min_acc_magnitude" : min_val,
                sensor_location + "_max_acc_magnitude" : max_val,
                sensor_location + "_mean_acc_magnitude" : mean,
                sensor_location + "_median_acc_magnitude" : median,
                sensor_location + "_std_acc_magnitude" : std,
                sensor_location + "_range_acc_magnitude" : range_val,
                sensor_location + "_iqr_acc_magnitude" : iqr,
                sensor_location + "_var_acc_magnitude" : var,
                sensor_location + "_skew_acc_magnitude" : skew,
                sensor_location + "_kurt_acc_magnitude" : kurt,
                sensor_location + "_rms_acc_magnitude" : rms,
                sensor_location + "_sma_acc" :sma, 
                sensor_location + "_energy_acc" : energy
            }
        return vals

    if sensor == "gyro":
        magnitude = (df[df_cols[-3]] ** 2 + df[df_cols[-2]] ** 2 + df[df_cols[-1]] ** 2) ** 0.5

        min_val = magnitude.min()
        max_val = magnitude.max()
        mean = magnitude.mean()
        median = magnitude.median()
        std = magnitude.std()
        range_val = max_val - min_val
        iqr = magnitude.quantile(0.75) - magnitude.quantile(0.25)
        var = magnitude.var()
        skew = magnitude.skew()
        kurt = magnitude.kurt()
        rms = (magnitude ** 2).mean() ** 0.5
        sma = ((df_cols[0]-df_cols[0].mean()).abs + (df_cols[1]-df_cols[1].mean()).abs + (df_cols[3]-df_cols[3].mean()).abs()).mean()

        energy = (magnitude**2).sum()

        vals = {
                sensor_location + "_min_gyro_magnitude" : min_val,
                sensor_location + "_max_gyro_magnitude" : max_val,
                sensor_location + "_mean_gyro_magnitude" : mean,
                sensor_location + "_median_gyro_magnitude" : median,
                sensor_location + "_std_gyro_magnitude" : std,
                sensor_location + "_range_gyro_magnitude" : range_val,
                sensor_location + "_iqr_gyro_magnitude" : iqr,
                sensor_location + "_var_gyro_magnitude" : var,
                sensor_location + "_skew_gyro_magnitude" : skew,
                sensor_location + "_kurt_gyro_magnitude" : kurt,
                sensor_location + "_rms_gyro_magnitude" : rms,
                sensor_location + "_sma_gyro" : sma,
                sensor_location + "_energy_gyro" : energy,


            }
        return vals

