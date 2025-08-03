import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

class CWRUSegLoader(object):
    def __init__(self, train_folder, test_folder, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()

        # --- Load and reshape training data ---
        train_data = [
            np.load(os.path.join(train_folder, f)).reshape(-1, 1)
            for f in os.listdir(train_folder)
            if f.endswith('.npy')
        ]
        train_data = np.concatenate(train_data, axis=0)

        # --- Load and reshape testing data ---
        test_data = [
            np.load(os.path.join(test_folder, f)).reshape(-1, 1)
            for f in os.listdir(test_folder)
            if f.endswith('.npy')
        ]
        test_data = np.concatenate(test_data, axis=0)

        # --- Normalize ---
        self.scaler.fit(train_data)
        self.train = self.scaler.transform(train_data)
        self.test = self.scaler.transform(test_data)
        self.val = self.test  # optional use

        # --- Dummy labels (all zeros) ---
        self.test_labels = np.zeros((self.test.shape[0], 1))  # placeholder

        print("✅ CWRU train shape:", self.train.shape)
        print("✅ CWRU test shape:", self.test.shape)

    def __len__(self):
        data_len = {
            "train": self.train,
            "val": self.val,
            "test": self.test
        }.get(self.mode, self.test)

        return (data_len.shape[0] - self.win_size) // self.step + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif self.mode == "val":
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif self.mode == "test":
            return np.float32(self.test[index:index + self.win_size]), np.float32(self.test_labels[index:index + self.win_size])
        else:
            raise ValueError("Invalid mode")

def get_loader_segment(train_folder, test_folder, batch_size, win_size=100, step=100, mode='train'):
    dataset = CWRUSegLoader(train_folder, test_folder, win_size, step, mode)

    shuffle = mode == 'train'

    return DataLoader(dataset=dataset,
                      batch_size=batch_size,
                      shuffle=shuffle,
                      num_workers=0)
