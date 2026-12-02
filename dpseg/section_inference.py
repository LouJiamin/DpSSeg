"""Tiled inference and salt-mask scoring for SEAM sections."""

import numpy as np
import torch
from PIL import Image

from dpseg.data import IMAGENET_MEAN, IMAGENET_STD
from dpseg.evaluate import resize_prob


TILE_SIZE = 101
STRIDE = 50
RESIZED = 202
PADDED = 256
THRESHOLD = 0.5


def axis_starts(length):
    last = length - TILE_SIZE
    return sorted({0, last} | set(range(0, last + 1, STRIDE)))


def section_tiles(shape):
    height, width = shape
    return [(y, x) for y in axis_starts(height) for x in axis_starts(width)]


def prepare_tile(tile):
    resized = np.asarray(Image.fromarray(tile).resize((RESIZED, RESIZED), Image.Resampling.BILINEAR))
    padded = np.zeros((PADDED, PADDED), dtype=np.float32)
    padded[:RESIZED, :RESIZED] = resized / np.float32(255)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return (padded[None] - mean) / std


@torch.inference_mode()
def predict_section(model, seismic, tiles, device, batch_size):
    probability_sum = np.zeros(seismic.shape, dtype=np.float32)
    weight_sum = np.zeros(seismic.shape, dtype=np.float32)
    for index in range(0, len(tiles), batch_size):
        batch = tiles[index:index + batch_size]
        windows = [(slice(y, y + TILE_SIZE), slice(x, x + TILE_SIZE)) for y, x in batch]
        tensor = torch.from_numpy(np.stack([prepare_tile(seismic[window]) for window in windows])).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            output = model(tensor)
        logits = output[0] if isinstance(output, (tuple, list)) else output
        probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        for window, probability in zip(windows, probabilities):
            probability_sum[window] += resize_prob(probability, (TILE_SIZE, TILE_SIZE))
            weight_sum[window] += 1.0
    if np.any(weight_sum == 0):
        raise ValueError("The tile grid leaves uncovered pixels.")
    return probability_sum / weight_sum


def measure(prediction, target, valid):
    tp = int(np.count_nonzero(prediction & target & valid))
    fp = int(np.count_nonzero(prediction & ~target & valid))
    fn = int(np.count_nonzero(~prediction & target & valid))
    return {
        "salt_iou": tp / (tp + fp + fn),
        "salt_dice": 2 * tp / (2 * tp + fp + fn),
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
    }
