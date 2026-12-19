"""PneumoniaMNIST (MedMNIST v2, CC BY 4.0): pediatric chest X-rays, normal vs pneumonia,
224x224 grayscale. Official splits: 4,708 train / 524 val / 624 test."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

LABELS = ["normal", "pneumonia"]
# ImageNet statistics, collapsed to one channel (the backbones are ImageNet-pretrained).
MEAN, STD = 0.449, 0.226


def load_split(split: str, root: str = "data", size: int = 224):
    from medmnist import PneumoniaMNIST
    ds = PneumoniaMNIST(split=split, download=True, size=size, root=root)
    return ds.imgs, ds.labels.ravel().astype(np.int64)


def train_transform():
    # Mild, anatomy-preserving augmentation: no horizontal flips (heart position matters).
    return T.Compose([
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.ColorJitter(brightness=0.2, contrast=0.2),
    ])


class XrayDataset(Dataset):
    def __init__(self, imgs: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.imgs, self.labels = imgs, labels
        self.aug = train_transform() if augment else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.imgs[i]).unsqueeze(0)  # 1xHxW uint8
        if self.aug is not None:
            x = self.aug(x)
        x = (x.float() / 255.0 - MEAN) / STD
        return x, int(self.labels[i])


def make_loader(imgs, labels, batch_size: int, train: bool, workers: int = 0, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(XrayDataset(imgs, labels, augment=train), batch_size=batch_size,
                      shuffle=train, generator=g, num_workers=workers, pin_memory=True)


def preprocess_uint8(img: np.ndarray) -> np.ndarray:
    """Same normalisation as training, for inference/ONNX: HxW uint8 -> 1x1xHxW float32."""
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return x[None, None]
