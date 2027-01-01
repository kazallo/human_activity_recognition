import pandas as pd  
import numpy as np
from scipy.stats import entropy
from scipy.signal import find_peaks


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

    return (left_wrist_data, right_wrist_data, torso_data, leg_data)

def create_windows(df, window_size=75, stride=19):
    windows = []

    for start in range(0, len(df) - window_size + 1, stride):
        window = df.iloc[start:start + window_size]
        windows.append(window)

    return windows


def _fft_spectrum(signal, sampling_rate):
    """Einseitiges Spektrum nach Entfernen des Gleichanteils."""
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate muss positiv und endlich sein.")
    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        return None
    magnitudes = np.abs(np.fft.rfft(values - values.mean()))
    frequencies = np.fft.rfftfreq(len(values), d=1 / sampling_rate)
    return frequencies, magnitudes


def spectral_centroid(signal, sampling_rate):
    """Mit FFT-Magnituden gewichteter Frequenzmittelwert in Hz."""
    spectrum = _fft_spectrum(signal, sampling_rate)
    if spectrum is None:
        return np.nan
    frequencies, magnitudes = spectrum
    if magnitudes.sum() == 0:
        return np.nan
    return np.sum(frequencies * magnitudes) / magnitudes.sum()


def spectral_entropy(signal, sampling_rate):
    """Shannon-Entropie des Leistungsspektrums in Bit (unnormiert)."""
    spectrum = _fft_spectrum(signal, sampling_rate)
    if spectrum is None:
        return np.nan
    _, magnitudes = spectrum
    power = magnitudes ** 2
    if power.sum() == 0:
        return np.nan
    return entropy(power, base=2)


def spectral_variance(signal, sampling_rate):
    """Mit FFT-Magnituden gewichtete Frequenzvarianz in Hz hoch 2."""
    spectrum = _fft_spectrum(signal, sampling_rate)
    if spectrum is None:
        return np.nan
    frequencies, magnitudes = spectrum
    if magnitudes.sum() == 0:
        return np.nan
    centroid = np.sum(frequencies * magnitudes) / magnitudes.sum()
    return np.sum((frequencies - centroid) ** 2 * magnitudes) / magnitudes.sum()


def spectral_vals_per_ax(df, sensor:str, sensor_location:str, sampling_rate):
    df_cols = df.columns[:]
    if sensor == "acc":
        centroid_x = spectral_centroid(df[df_cols[0]], sampling_rate)
        centroid_y = spectral_centroid(df[df_cols[1]], sampling_rate)
        centroid_z = spectral_centroid(df[df_cols[2]], sampling_rate)

        entropy_x = spectral_entropy(df[df_cols[0]], sampling_rate)
        entropy_y = spectral_entropy(df[df_cols[1]], sampling_rate)
        entropy_z = spectral_entropy(df[df_cols[2]], sampling_rate)

        variance_x = spectral_variance(df[df_cols[0]], sampling_rate)
        variance_y = spectral_variance(df[df_cols[1]], sampling_rate)
        variance_z = spectral_variance(df[df_cols[2]], sampling_rate)

        vals = {
                sensor_location + "_spectral_centroid_acc_x" : centroid_x,
                sensor_location + "_spectral_centroid_acc_y" : centroid_y,
                sensor_location + "_spectral_centroid_acc_z" : centroid_z,
                sensor_location + "_spectral_entropy_acc_x" : entropy_x,
                sensor_location + "_spectral_entropy_acc_y" : entropy_y,
                sensor_location + "_spectral_entropy_acc_z" : entropy_z,
                sensor_location + "_spectral_variance_acc_x" : variance_x,
                sensor_location + "_spectral_variance_acc_y" : variance_y,
                sensor_location + "_spectral_variance_acc_z" : variance_z,
            }
        return vals

    if sensor == "gyro":
        centroid_x = spectral_centroid(df[df_cols[-3]], sampling_rate)
        centroid_y = spectral_centroid(df[df_cols[-2]], sampling_rate)
        centroid_z = spectral_centroid(df[df_cols[-1]], sampling_rate)

        entropy_x = spectral_entropy(df[df_cols[-3]], sampling_rate)
        entropy_y = spectral_entropy(df[df_cols[-2]], sampling_rate)
        entropy_z = spectral_entropy(df[df_cols[-1]], sampling_rate)

        variance_x = spectral_variance(df[df_cols[-3]], sampling_rate)
        variance_y = spectral_variance(df[df_cols[-2]], sampling_rate)
        variance_z = spectral_variance(df[df_cols[-1]], sampling_rate)

        vals = {
                sensor_location + "_spectral_centroid_gyro_x" : centroid_x,
                sensor_location + "_spectral_centroid_gyro_y" : centroid_y,
                sensor_location + "_spectral_centroid_gyro_z" : centroid_z,
                sensor_location + "_spectral_entropy_gyro_x" : entropy_x,
                sensor_location + "_spectral_entropy_gyro_y" : entropy_y,
                sensor_location + "_spectral_entropy_gyro_z" : entropy_z,
                sensor_location + "_spectral_variance_gyro_x" : variance_x,
                sensor_location + "_spectral_variance_gyro_y" : variance_y,
                sensor_location + "_spectral_variance_gyro_z" : variance_z,
            }
        return vals


def mean_peak_distance(signal):
    values = signal.to_numpy()
    if len(values) < 3 or not np.isfinite(values).all():
        return np.nan

    prominence = values.std()
    if prominence == 0:
        return np.nan

    peaks, _ = find_peaks(values, prominence=prominence)
    if len(peaks) < 2:
        return np.nan
    return np.diff(peaks).mean()


def correlation_sensor_locations(df_left_wrist, df_right_wrist, df_torso, df_leg, sensor):
    df_left_cols = df_left_wrist.columns[:]
    df_right_cols = df_right_wrist.columns[:]
    df_torso_cols = df_torso.columns[:]
    df_leg_cols = df_leg.columns[:]

    if sensor == "acc":
        magnitude_left_wrist = (df_left_wrist[df_left_cols[0]]**2 + df_left_wrist[df_left_cols[1]]**2 + df_left_wrist[df_left_cols[2]]**2)**0.5
        magnitude_right_wrist = (df_right_wrist[df_right_cols[0]]**2 + df_right_wrist[df_right_cols[1]]**2 + df_right_wrist[df_right_cols[2]]**2)**0.5
        magnitude_torso = (df_torso[df_torso_cols[0]]**2 + df_torso[df_torso_cols[1]]**2 + df_torso[df_torso_cols[2]]**2)**0.5
        magnitude_leg = (df_leg[df_leg_cols[0]]**2 + df_leg[df_leg_cols[1]]**2 + df_leg[df_leg_cols[2]]**2)**0.5

        corr_lr = magnitude_left_wrist.corr(magnitude_right_wrist, method="pearson")
        corr_ltorso = magnitude_left_wrist.corr(magnitude_torso, method="pearson")
        corr_lleg = magnitude_left_wrist.corr(magnitude_leg, method="pearson")
        corr_rtorso = magnitude_right_wrist.corr(magnitude_torso, method="pearson")
        corr_rleg = magnitude_right_wrist.corr(magnitude_leg, method="pearson")
        corr_torsoleg = magnitude_torso.corr(magnitude_leg, method="pearson")

        data = {
            "corr_left_right_acc" : corr_lr,
            "corr_left_torso_acc" : corr_ltorso,
            "corr_left_leg_acc" : corr_lleg,
            "corr_right_torso_acc" : corr_rtorso,
            "corr_right_leg_acc" : corr_rleg,
            "corr_torso_leg_acc" : corr_torsoleg
            
        }
        return data

    if sensor == "gyro":
        magnitude_left_wrist = (df_left_wrist[df_left_cols[-3]]**2 + df_left_wrist[df_left_cols[-2]]**2 + df_left_wrist[df_left_cols[-1]]**2)**0.5
        magnitude_right_wrist = (df_right_wrist[df_right_cols[-3]]**2 + df_right_wrist[df_right_cols[-2]]**2 + df_right_wrist[df_right_cols[-1]]**2)**0.5
        magnitude_torso = (df_torso[df_torso_cols[-3]]**2 + df_torso[df_torso_cols[-2]]**2 + df_torso[df_torso_cols[-1]]**2)**0.5
        magnitude_leg = (df_leg[df_leg_cols[-3]]**2 + df_leg[df_leg_cols[-2]]**2 + df_leg[df_leg_cols[-1]]**2)**0.5

        corr_lr = magnitude_left_wrist.corr(magnitude_right_wrist, method="pearson")
        corr_ltorso = magnitude_left_wrist.corr(magnitude_torso, method="pearson")
        corr_lleg = magnitude_left_wrist.corr(magnitude_leg, method="pearson")
        corr_rtorso = magnitude_right_wrist.corr(magnitude_torso, method="pearson")
        corr_rleg = magnitude_right_wrist.corr(magnitude_leg, method="pearson")
        corr_torsoleg = magnitude_torso.corr(magnitude_leg, method="pearson")

        data = {
            "corr_left_right_gyro" : corr_lr,
            "corr_left_torso_gyro" : corr_ltorso,
            "corr_left_leg_gyro" : corr_lleg,
            "corr_right_torso_gyro" : corr_rtorso,
            "corr_right_leg_gyro" : corr_rleg,
            "corr_torso_leg_gyro" : corr_torsoleg
            
        }
        return data
    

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

        peak_distance_x = mean_peak_distance(df[df_cols[0]])
        peak_distance_y = mean_peak_distance(df[df_cols[1]])
        peak_distance_z = mean_peak_distance(df[df_cols[2]])
        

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
                sensor_location + "_peak_distance_acc_x" : peak_distance_x,
                sensor_location + "_peak_distance_acc_y" : peak_distance_y,
                sensor_location + "_peak_distance_acc_z" : peak_distance_z,                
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

        peak_distance_x = mean_peak_distance(df[df_cols[-3]])
        peak_distance_y = mean_peak_distance(df[df_cols[-2]])
        peak_distance_z = mean_peak_distance(df[df_cols[-1]])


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
                sensor_location + "_peak_distance_gyro_x" : peak_distance_x,
                sensor_location + "_peak_distance_gyro_y" : peak_distance_y,
                sensor_location + "_peak_distance_gyro_z" : peak_distance_z,                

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

        sma = (df[df_cols[0]].abs() + df[df_cols[1]].abs() + df[df_cols[2]].abs()).mean()

        energy = (magnitude**2).sum()

        dynamic_x = df[df_cols[0]] - df[df_cols[0]].mean()
        dynamic_y = df[df_cols[1]] - df[df_cols[1]].mean()
        dynamic_z = df[df_cols[2]] - df[df_cols[2]].mean()

        odba = (dynamic_x.abs() + dynamic_y.abs() + dynamic_z.abs()).sum()
        vedba_mean = ((dynamic_x ** 2 + dynamic_y ** 2 + dynamic_z ** 2) ** 0.5).mean()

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
                sensor_location + "_energy_acc" : energy,
                sensor_location + "_odba_acc" : odba,
                sensor_location + "_vedba_mean_acc" : vedba_mean,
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
        sma = (df[df_cols[-3]].abs() + df[df_cols[-2]].abs() + df[df_cols[-1]].abs()).mean()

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

