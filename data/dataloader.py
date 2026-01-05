import pytorch_lightning as L
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
import torch
import numpy as np
import random
import os
from tqdm import tqdm

CAMVID_COLORMAP = [
    (64, 128, 64),       # 0: Animal
    (192, 0, 128),       # 1: Archway
    (0, 128, 192),       # 2: Bicyclist
    (0, 128, 64),        # 3: Bridge
    (128, 0, 0),         # 4: Building
    (64, 0, 128),        # 5: Car
    (64, 0, 192),        # 6: CartLuggagePram
    (192, 128, 64),      # 7: Child
    (192, 192, 128),     # 8: Column_Pole
    (64, 64, 128),       # 9: Fence
    (128, 0, 192),       # 10: LaneMkgsDriv
    (192, 0, 64),        # 11: LaneMkgsNonDriv
    (128, 128, 64),      # 12: Misc_Text
    (192, 0, 192),       # 13: MotorcycleScooter
    (128, 64, 64),       # 14: OtherMoving
    (64, 192, 128),      # 15: ParkingBlock
    (64, 64, 0),         # 16: Pedestrian
    (128, 64, 128),      # 17: Road
    (128, 128, 192),     # 18: RoadShoulder
    (0, 0, 192),         # 19: Sidewalk
    (192, 128, 128),     # 20: SignSymbol
    (128, 128, 128),     # 21: Sky
    (64, 128, 192),      # 22: SUVPickupTruck
    (0, 0, 64),          # 23: TrafficCone
    (0, 64, 64),         # 24: TrafficLight
    (192, 64, 128),      # 25: Train
    (128, 128, 0),       # 26: Tree
    (192, 128, 192),     # 27: Truck_Bus
    (64, 0, 64),         # 28: Tunnel
    (192, 192, 0),       # 29: VegetationMisc
    (0, 0, 0),           # 30: Void
    (64, 192, 0)         # 31: Wall
]

CM2LABEL = {color: idx for idx, color in enumerate(CAMVID_COLORMAP)}

def rgb_to_label(mask):
    mask = np.array(mask)
    h, w, _ = mask.shape
    label_mask = np.zeros((h, w), dtype=np.int64) 

    for rgb, idx in CM2LABEL.items():
        matches = np.all(mask == rgb, axis=-1)
        label_mask[matches] = idx

    return label_mask

class CamVidDataset(Dataset):
    def __init__(self, cfg, split):
        self.split = split
        self.data_path = cfg.dataset.dataset_settings.data_path
        self.num_classes = cfg.dataset.dataset_settings.num_classes
        self.mean = cfg.dataset.dataset_settings.mean
        self.std = cfg.dataset.dataset_settings.std
        self.aug_cfg = cfg.dataset.dataset_settings.augmentations
        

        list_file = os.path.join(self.data_path, cfg.dataset.dataset_settings[f"{split}_list"])
        with open(list_file, "r") as f:
            self.samples = [line.strip() for line in f.readlines()]

        self.img_transform = T.Compose([
            T.Resize((352, 480)),
            T.ToTensor(),
            #T.Normalize(mean=self.mean, std=self.std)
        ])
        self.mask_transform = T.Compose([
            T.Resize((352, 480), interpolation=T.InterpolationMode.NEAREST)
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx].split()
        img = Image.open(os.path.join(self.data_path, img_path)).convert("RGB")
        mask = Image.open(os.path.join(self.data_path, mask_path)).convert("RGB")

        img = self.img_transform(img)
        mask = self.mask_transform(mask)

        mask_tensor = torch.from_numpy(rgb_to_label(mask)).long()
        return img, mask_tensor

class CamVidDataModule(L.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.batch_size = cfg.training_hyperparameters.batch_size
        self.num_workers = cfg.training_hyperparameters.num_workers
        self.num_classes = cfg.dataset.dataset_settings.num_classes
        self.class_weights = None

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_set = CamVidDataset(self.cfg, "train")
            self.val_set = CamVidDataset(self.cfg, "val")
            self.compute_class_weights()
        if stage == "test" or stage is None:
            self.test_set = CamVidDataset(self.cfg, "test")
    
    def compute_class_weights(self):
        print("Computing class weights...")
        counts = np.zeros(self.num_classes, dtype=np.int64)
        for _, mask in tqdm(self.train_set):
            mask_np = mask.numpy()
            for c in range(self.num_classes):
                counts[c] += np.sum(mask_np == c)
        freq = counts / counts.sum()
        weights = 1.0 / (np.sqrt(freq) + 1e-6)
        weights = weights / weights.sum() * self.num_classes
        self.class_weights = torch.tensor(weights, dtype=torch.float32)
        return weights

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
