"""Load TGS images and masks, resize to 202 × 202, and pad to 256 × 256."""
import glob
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path):
    """Read the grayscale channel from an image with redundant RGB channels."""
    a = np.array(Image.open(path))
    if a.ndim == 3:
        a = a[..., 0]
    return a


def load_mask(path):
    """Convert nonzero foreground values to a binary mask."""
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


class TGSDataset(Dataset):
    """Read sample IDs without file extensions and augment training pairs."""

    def __init__(self, img_dir, mask_dir, ids, img_size=256, aux_size=202,
                 train=False, aug=True, seed=0):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.ids = list(ids)
        self.img_size = img_size
        self.aux_size = aux_size
        self.train = train
        self.aug = aug and train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.ids)

    def _resize(self, arr, is_mask):
        s = min(self.aux_size, self.img_size)
        img = Image.fromarray(arr)
        return np.array(img.resize((s, s), Image.NEAREST if is_mask else Image.BILINEAR))

    def _pad(self, arr):
        out = np.zeros((self.img_size, self.img_size), dtype=arr.dtype)
        h, w = arr.shape
        out[:h, :w] = arr
        return out

    def _augment(self, img, mask):
        if self.rng.random() < 0.5:
            img = img[:, ::-1]
            mask = mask[:, ::-1]
        if self.rng.random() < 0.5:
            k = int(self.rng.integers(1, 4))
            img = np.rot90(img, k)
            mask = np.rot90(mask, k)
        if self.rng.random() < 0.5:
            f = float(self.rng.uniform(0.9, 1.1))
            img = np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    def __getitem__(self, i):
        fid = self.ids[i]
        img = self._resize(load_image(os.path.join(self.img_dir, fid + ".png")),
                           is_mask=False)
        mask = self._resize(load_mask(os.path.join(self.mask_dir, fid + ".png")),
                            is_mask=True)
        if self.aug:
            img, mask = self._augment(img, mask)
        img = self._pad(img)
        mask = self._pad(mask)

        x = img.astype(np.float32) / 255.0
        x = np.repeat(x[None], 3, axis=0)
        x = (x - np.array(IMAGENET_MEAN, np.float32).reshape(3, 1, 1)) / \
            np.array(IMAGENET_STD, np.float32).reshape(3, 1, 1)
        return torch.from_numpy(x), torch.from_numpy(mask.astype(np.int64))


def list_ids(img_dir):
    return sorted(os.path.splitext(os.path.basename(p))[0]
                  for p in glob.glob(os.path.join(img_dir, "*.png")))
