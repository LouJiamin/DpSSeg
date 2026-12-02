"""TGS mask loading and probability resizing shared by training and evaluation."""

import os

import numpy as np
from PIL import Image


def load_gt(mask_dir, fid):
    m = np.array(Image.open(os.path.join(mask_dir, fid + ".png")))
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


CROP = int(os.environ.get("TGS_CROP", "202"))


def resize_prob(p, size):
    """Remove padding before resizing predictions to the mask resolution."""
    h, w = p.shape
    if 0 < CROP < h:
        p = p[:CROP, :CROP]
    return np.array(Image.fromarray(p.astype(np.float32)).resize(size, Image.BILINEAR))
