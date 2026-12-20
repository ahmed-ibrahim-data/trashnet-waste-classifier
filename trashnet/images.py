import csv
import hashlib

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from .config import CLASSES, DATA, IMAGE_SIZE, MANIFEST

BACKGROUND = (246, 246, 246)
NORMALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])
AUGMENT = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=16, translate=(0.07, 0.07), scale=(0.90, 1.07), fill=BACKGROUND),
    transforms.ColorJitter(brightness=0.18, contrast=0.17, saturation=0.12),
])


def prepare_image(image):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(rgb, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR, color=BACKGROUND)


def read_image(path):
    with Image.open(path) as image:
        return prepare_image(image)


def read_splits():
    if not MANIFEST.is_file():
        raise FileNotFoundError("Run python -m trashnet.prepare to build the image splits.")
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {split: [row for row in rows if row["split"] == split] for split in ("train", "val", "test")}


def split_hash():
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


class TrashImages(Dataset):
    def __init__(self, rows):
        self.images = [read_image(DATA / row["path"]) for row in rows]
        self.targets = torch.tensor([CLASSES.index(row["label"]) for row in rows], dtype=torch.long)
        self.augment = False

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = self.images[index]
        if self.augment:
            image = AUGMENT(image)
        return NORMALIZE(image), self.targets[index]
