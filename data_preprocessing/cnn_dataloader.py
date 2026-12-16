from torch.utils.data import Dataset, DataLoader
from torch import from_numpy
import torch
from data_preprocessing.cnn_preprocessing import split_persons,normalize_splits,load_split_data,get_label_map,EXCLUDED_ACTIVITIES

class HARDataset(Dataset):
    def __init__(self, X, y):
        super().__init__()
        self.X=torch.from_numpy(X)
        self.y=torch.from_numpy(y)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, index):
        return self.X[index], self.y[index]

def get_dataloader(sensor_type="acc", batch_size=64, window_size=75, stride=19, seed=42):
    train_person, val_person, test_person = split_persons(seed=seed)
    label_map = get_label_map()
    X_train, y_train = load_split_data(allowed_persons=train_person, label_map=label_map, sensor_type=sensor_type, window_size=window_size, stride=stride)
    X_val, y_val = load_split_data(allowed_persons=val_person, label_map=label_map, sensor_type=sensor_type, window_size=window_size, stride=stride)
    X_test, y_test = load_split_data(allowed_persons=test_person, label_map=label_map, sensor_type=sensor_type, window_size=window_size, stride=stride)
    X_train_norm, X_val_norm, X_test_norm = normalize_splits(X_train, X_val, X_test)
    train = HARDataset(X_train_norm, y_train)
    val = HARDataset(X_val_norm, y_val)
    test = HARDataset(X_test_norm, y_test)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, drop_last=False)

    return train_loader, val_loader, test_loader, label_map

if __name__ == "__main__":
    train_loader, val_loader, test_loader, label_map=get_dataloader()
    xb, yb = next(iter(train_loader))
    print("Batch X:", xb.shape, xb.dtype)
    print("Batch y:", yb.shape, yb.dtype)
    print("Labels im Batch:", yb[:15])