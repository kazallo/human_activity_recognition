import pandas as pd
import os as os
import random
import numpy as np
from pathlib import Path

base_dir = Path(__file__).resolve().parents[2] / "data"
activitys_dir=os.path.join(base_dir, "activity")

EXCLUDED_ACTIVITIES = {"catch_ball", "throw_ball", "open_door"}

def get_label_map(data_path=activitys_dir, excluded=EXCLUDED_ACTIVITIES):
    activities = sorted([
        a for a in os.listdir(data_path)
        if os.path.isdir(os.path.join(data_path, a)) and a not in excluded
    ])
    return {act: idx for idx, act in enumerate(activities)}

def split_persons(data_path=activitys_dir, seed=42):
    excluded = {"catch_ball", "throw_ball", "open_door"}
    clean_persons = set()
    nan_persons = set()
    for activity in os.listdir(data_path):
        activity_dir = os.path.join(data_path, activity)
        if not os.path.isdir(activity_dir) or activity in excluded:
            continue
        for file in os.listdir(activity_dir):
            if file.endswith(".csv"):
                file_path = os.path.join(activity_dir, file)
                data = pd.read_csv(file_path)
                person_id = file.split("_")[1]  
                if data.isna().any().any():  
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

    

def create_windows(df, feature_cols, window_size=75, stride=30):
    data = df[feature_cols].to_numpy(dtype=np.float32)  
    windows = []
    for start in range(0, len(data) - window_size + 1, stride):
        window = data[start : start + window_size].T    
        windows.append(window)
    return windows

def get_feature_cols(sensor_type):
    #für die verschiedenen versuche haben wir verschiedene modi bzw sensor types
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

def load_split_data( allowed_persons, label_map,data_path=activitys_dir, sensor_type="both", window_size=75, stride=19):
    feature_cols=get_feature_cols(sensor_type)
    X_list=[]
    y_list=[]
    for activity, label in label_map.items():
        activity_list=os.listdir(os.path.join(data_path,activity))
        for file in activity_list:
           if file.endswith(".csv"):
               person_id= file.split("_")[1] 
               if person_id not in allowed_persons:
                   continue
               df=pd.read_csv(os.path.join(data_path,activity, file))
               windows = create_windows(df, feature_cols, window_size, stride)
               X_list.extend(windows)
               y_list.extend(len(windows)*[label])
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)
               

def normalize_splits(X_train, X_val, X_test, return_stats=False):
    # 1. Mittelwert & Std NUR auf X_train pro Kanal berechnen → Shape (1, C, 1)
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8  # +1e-8 verhindert Division durch 0
    # 2. Exakt dieselben mean & std auf alle 3 Splits anwenden (kein Data Leakage!)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std
    if return_stats:
        return X_train, X_val, X_test, mean, std
    return X_train, X_val, X_test













if __name__ == "__main__":
    train_person,val_person,test_person=split_persons(activitys_dir)
    label_map=get_label_map(activitys_dir)
    X_train,y_train=load_split_data(data_path=activitys_dir, allowed_persons=train_person, label_map=label_map)
    X_val,y_val=load_split_data(data_path=activitys_dir, allowed_persons=val_person, label_map=label_map)
    X_test,y_test=load_split_data(data_path=activitys_dir, allowed_persons=test_person, label_map=label_map)
    print("Train:", X_train.shape, y_train.shape, "| NaNs:", np.isnan(X_train).any())
    print("Val:  ", X_val.shape,   y_val.shape,   "| NaNs:", np.isnan(X_val).any())
    print("Test: ", X_test.shape,  y_test.shape,  "| NaNs:", np.isnan(X_test).any())
    print(X_test)
    X_train_norm, X_val_norm, X_test_norm=normalize_splits(X_train, X_val, X_test)
