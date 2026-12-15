import pandas as pd
import os as os
import random
import numpy as np

base_dir="/Users/theozech/Documents/Projects/human_activity_recognition/Data"
activitys_dir=os.path.join(base_dir, "activity")
activities = os.listdir(activitys_dir)

def split_persons(base_dir, seed=42):
    excluded = {"catch_ball", "throw_ball", "open_door"}
    clean_persons = set()
    nan_persons = set()
    for activity in os.listdir(base_dir):
        activity_dir = os.path.join(base_dir, activity)
        if not os.path.isdir(activity_dir) or activity in excluded:
            continue
        for file in os.listdir(activity_dir):
            if file.endswith(".csv"):
                file_path = os.path.join(activity_dir, file)
                data = pd.read_csv(file_path)
                person_id = file.split("_")[1]  # Annahme: Person-ID ist der erste Teil des Dateinamens
                if data.isna().any().any():  # Überprüfen, ob es fehlende Werte gibt
                    nan_persons.add(person_id)
                else:
                    clean_persons.add(person_id)

    # Entfernen der Personen mit fehlenden Werten aus der Menge der sauberen Personen
    clean_persons -= nan_persons

    # Aufteilen der sauberen Personen in Trainings- und Testsets
    clean_persons = sorted(list(clean_persons))
    random.seed(seed)
    random.shuffle(clean_persons)
    split_index = int(0.70 * len(clean_persons))  # 70% Training, 30% Test/Validation
    train_persons = set(clean_persons[:split_index])
    hold_up = clean_persons[split_index:]
    split_index_val = int(0.5 * len(hold_up))  # 15% Validation, 15% Test
    val_persons = set(hold_up[:split_index_val])
    test_persons = set(hold_up[split_index_val:])

    return train_persons, val_persons, test_persons

    

def create_windows(df, feature_cols, window_size=75, stride=19):
    data = df[feature_cols].to_numpy(dtype=np.float32)  # (L, C)
    windows = []
    for start in range(0, len(data) - window_size + 1, stride):
        window = data[start : start + window_size].T    # (C, T) für PyTorch Conv1d
        windows.append(window)
    return windows

def get_feature_cols(sensor_type):
    if sensor_type == "acc":
        feature_cols=["left_wrist_acc_x_g","left_wrist_acc_y_g","left_wrist_acc_z_g","right_wrist_acc_x_g","right_wrist_acc_y_g","right_wrist_acc_z_g","right_thigh_acc_x_g","right_thigh_acc_y_g","right_thigh_acc_z_g","torso_acc_x_g","torso_acc_y_g","torso_acc_z_g"]
        return feature_cols
    elif sensor_type == "gyro":
        feature_cols=["left_wrist_gyro_x_dps","left_wrist_gyro_y_dps","left_wrist_gyro_z_dps","right_wrist_gyro_x_dps","right_wrist_gyro_y_dps","right_wrist_gyro_z_dps","right_thigh_gyro_x_dps","right_thigh_gyro_y_dps","right_thigh_gyro_z_dps","torso_gyro_x_dps","torso_gyro_y_dps","torso_gyro_z_dps"]
        return feature_cols
    elif sensor_type == "both":
        feature_cols = ["left_wrist_acc_x_g","left_wrist_acc_y_g","left_wrist_acc_z_g","right_wrist_acc_x_g","right_wrist_acc_y_g","right_wrist_acc_z_g","right_thigh_acc_x_g","right_thigh_acc_y_g","right_thigh_acc_z_g","torso_acc_x_g","torso_acc_y_g","torso_acc_z_g","left_wrist_gyro_x_dps","left_wrist_gyro_y_dps","left_wrist_gyro_z_dps","right_wrist_gyro_x_dps","right_wrist_gyro_y_dps","right_wrist_gyro_z_dps","right_thigh_gyro_x_dps","right_thigh_gyro_y_dps","right_thigh_gyro_z_dps","torso_gyro_x_dps","torso_gyro_y_dps","torso_gyro_z_dps"]
        return feature_cols
    else:
        raise ValueError(f"Unbekannter Sensor Type:{sensor_type}")

def load_split_data(base_dir,activitys_dir, allowed_persons, label_map, sensor_type="acc", window_size=75, stride=19):
    feature_cols=get_feature_cols(sensor_type)
    X_list=[]
    y_list=[]
    for activity, label in label_map.items():
        activity_list=os.listdir(os.path.join(base_dir,activitys_dir,activity))
        for file in activity_list:
           if file.endswith(".csv"):
               person_id= file.split("_")[1] 
               if person_id not in allowed_persons:
                   continue
               df=pd.read_csv(os.path.join(activitys_dir,activity, file))
               windows = create_windows(df, feature_cols, window_size, stride)
               X_list.extend(windows)
               y_list.extend(len(windows)*[label])
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)
               















if __name__ == "__main__":
    train_persons, val_persons, test_persons = split_persons(activitys_dir)
    print("Train Persons:", train_persons)
    print("Validation Persons:", val_persons)
    print("Test Persons:", test_persons)