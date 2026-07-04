import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, Optional, Tuple


class ElectronicNoseDataset(Dataset):
    def __init__(self, data_dir: str, include_clinical: bool = False):
        self.data_dir = data_dir
        self.include_clinical = include_clinical
        self.file_list = sorted(f for f in os.listdir(data_dir) if f.endswith('.npz'))

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx) -> Tuple:
        data = np.load(os.path.join(self.data_dir, self.file_list[idx]), allow_pickle=True)
        X = torch.tensor(np.asarray(data['sensor_features']), dtype=torch.float32)
        label_str = str(data['label'])
        y = torch.tensor([1 if '肺癌' in label_str else 0], dtype=torch.float32)
        if self.include_clinical:
            clinical = dict(data['clinical_features'].item())
            return (X, clinical), y
        return X, y

    def get_label_distribution(self) -> Dict[str, int]:
        dist = {"lung_cancer": 0, "healthy": 0}
        for i in range(len(self)):
            _, y = self[i]
            if int(y.item()) == 1:
                dist["lung_cancer"] += 1
            else:
                dist["healthy"] += 1
        return dist
