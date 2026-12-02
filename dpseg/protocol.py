"""Shared data checks, scoring, and process helpers for the final experiments."""

import csv
import json
import subprocess
import sys
import zipfile

from PIL import Image


def pixel_count(path):
    with Image.open(path) as mask:
        return mask.width * mask.height


def dataset_counts(data, split, archive):
    ids = read_json(split)
    train, val = set(ids["train_ids"]), set(ids["val_ids"])
    if len(train) != 3200 or len(val) != 800 or train & val:
        raise ValueError("Expected disjoint TGS training and validation sets of 3200 and 800.")
    tgs_pixels = sum(pixel_count(data / "train" / "masks" / f"{image_id}.png") for image_id in val)
    with zipfile.ZipFile(archive) as source:
        metadata = source.read("SaltBody/seam/checkMeta.txt").decode("utf-8")
        masks = {line.split("\t")[3] for line in metadata.splitlines()}
        if len(masks) != 202:
            raise ValueError("Expected 202 distinct SEAM masks.")
        seam_pixels = 0
        for name in masks:
            with source.open(name) as mask:
                seam_pixels += pixel_count(mask)
    return tgs_pixels, seam_pixels


def scores(result, pixels):
    tp, fp, fn = (result[key] for key in ("true_positive", "false_positive", "false_negative"))
    tn = pixels - tp - fp - fn
    if min(tp, tn, fp, fn) < 0:
        raise ValueError("Invalid confusion matrix.")
    salt_iou = tp / (tp + fp + fn)
    background_iou = tn / (tn + fp + fn)
    return {"miou": (salt_iou + background_iou) / 2, "salt_iou": salt_iou,
            "background_iou": background_iou, "salt_precision": tp / (tp + fp) if tp + fp else 0.0,
            "salt_recall": tp / (tp + fn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(module, options, log):
    print(f"Starting {module} | {log.name}", flush=True)
    with log.open("a", encoding="utf-8", buffering=1) as output:
        subprocess.run([sys.executable, "-B", "-u", "-m", module, *map(str, options)],
                       check=True, stdout=output, stderr=subprocess.STDOUT)


def write_comparison(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
