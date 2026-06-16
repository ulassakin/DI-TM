import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from augmentation.augment import HDRAugmentor


def load_hdr(path: str) -> np.ndarray:
    """Load 16-bit PNG HDR image → float32 [H, W, 3] in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load HDR image: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = img.astype(np.float32) / 65535.0
    img = np.log1p(img) / np.log1p(1.0)  # compress linear HDR to perceptual range
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def load_ldr(path: str) -> np.ndarray:
    """Load 8-bit PNG LDR image → float32 [H, W, 3] in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot load LDR image: {path}")
    img = img.astype(np.float32) / 255.0
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _match_paths(hdr_dir: str, ldr_dir: str):
    """Return sorted (hdr_path, ldr_path) pairs matched by stem."""
    hdr_files = {Path(f).stem: os.path.join(hdr_dir, f)
                 for f in os.listdir(hdr_dir)
                 if f.lower().endswith('.png')}
    ldr_files = {Path(f).stem: os.path.join(ldr_dir, f)
                 for f in os.listdir(ldr_dir)
                 if f.lower().endswith('.png')}
    common = sorted(set(hdr_files) & set(ldr_files))
    return [(hdr_files[s], ldr_files[s]) for s in common]


def _load_annotations(ann_file: str):
    """
    Parse plain-text annotation file.
    Each line: image_name.png x1 y1 x2 y2
    Returns dict: filename_stem → list of [x1, y1, x2, y2]
    """
    boxes = defaultdict(list)
    with open(ann_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            name = Path(parts[0]).stem
            x1, y1, x2, y2 = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            boxes[name].append([x1, y1, x2, y2])
    return boxes


class HDRLDRDataset(Dataset):
    def __init__(self, hdr_dir: str, ldr_dir: str,
                 ann_file: str = None,
                 augmentor: HDRAugmentor = None,
                 crop_size: int = 128,
                 global_size: int = 256,
                 is_train: bool = True):
        self.pairs = _match_paths(hdr_dir, ldr_dir)
        if len(self.pairs) == 0:
            raise RuntimeError(f"No matching HDR/LDR pairs in {hdr_dir} / {ldr_dir}")

        self.augmentor = augmentor
        self.crop_size = crop_size
        self.global_size = global_size
        self.is_train = is_train
        self.annotations = _load_annotations(ann_file) if ann_file else {}

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        hdr_path, ldr_path = self.pairs[idx]
        stem = Path(hdr_path).stem

        hdr = load_hdr(hdr_path)   # float32 [H, W, 3] in [0,1]
        ldr = load_ldr(ldr_path)   # float32 [H, W, 3] in [0,1]

        if self.augmentor is not None:
            hdr, ldr = self.augmentor(hdr, ldr)

        # Global branch input: resize full HDR to global_size × global_size
        hdr_global = cv2.resize(hdr, (self.global_size, self.global_size))

        # Local branch input: crop
        hdr_crop, ldr_crop = self._sample_crop(hdr, ldr, stem)

        hdr_global = torch.from_numpy(hdr_global.transpose(2, 0, 1)).float()
        hdr_crop   = torch.from_numpy(hdr_crop.transpose(2, 0, 1)).float()
        ldr_crop   = torch.from_numpy(ldr_crop.transpose(2, 0, 1)).float()

        return hdr_global, hdr_crop, ldr_crop

    def _sample_crop(self, hdr: np.ndarray, ldr: np.ndarray, stem: str):
        H, W = hdr.shape[:2]
        cs = self.crop_size

        # Ensure the image is large enough to crop
        if H < cs or W < cs:
            hdr = cv2.resize(hdr, (max(W, cs), max(H, cs)))
            ldr = cv2.resize(ldr, (max(W, cs), max(H, cs)))
            H, W = hdr.shape[:2]

        cx, cy = None, None

        if self.is_train and stem in self.annotations:
            bboxes = self.annotations[stem]
            x1, y1, x2, y2 = random.choice(bboxes)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

        if cx is not None and cy is not None:
            # Centre crop at bbox centre, clamped to image boundary
            x_start = max(0, min(cx - cs // 2, W - cs))
            y_start = max(0, min(cy - cs // 2, H - cs))
        else:
            x_start = random.randint(0, W - cs)
            y_start = random.randint(0, H - cs)

        hdr_crop = hdr[y_start:y_start + cs, x_start:x_start + cs]
        ldr_crop = ldr[y_start:y_start + cs, x_start:x_start + cs]
        return hdr_crop, ldr_crop
