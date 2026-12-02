"""Evaluate a fixed checkpoint on the labeled TGS validation split."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dpseg.data import TGSDataset
from dpseg.evaluate import load_gt, resize_prob
from dpseg.metrics import image_tiou
from dpseg.model import build_from_ckpt


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@torch.inference_mode()
def score(model, loader, ids, mask_dir, device):
    rows = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            output = model(images)
        logits = output[0] if isinstance(output, (tuple, list)) else output
        foreground = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        for probability in foreground:
            image_id = ids[len(rows)]
            target = load_gt(mask_dir, image_id).astype(bool)
            size = (target.shape[1], target.shape[0])
            prediction = resize_prob(probability, size) > 0.5
            tiou, iou = image_tiou(prediction, target)
            true_positive = int(np.count_nonzero(prediction & target))
            row = {
                "id": image_id,
                "softmax_tiou": tiou,
                "softmax_iou": iou,
                "true_positive": true_positive,
                "false_positive": int(prediction.sum()) - true_positive,
                "false_negative": int(target.sum()) - true_positive,
            }
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "split", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    ids = split["val_ids"]
    if len(ids) != 800 or len(set(ids)) != 800 or set(ids).intersection(split["train_ids"]):
        raise ValueError("The validation split must contain 800 unique, held-out IDs.")

    image_dir = args.data / "train" / "images"
    mask_dir = args.data / "train" / "masks"
    for directory in (image_dir, mask_dir):
        missing = [image_id for image_id in ids if not (directory / f"{image_id}.png").is_file()]
        if missing:
            raise FileNotFoundError(f"{directory}: missing {len(missing)} PNG files, first ID {missing[0]}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run.")
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint["cfg"] = {**checkpoint.get("cfg", {}), "pretrained": False}
    model = build_from_ckpt(checkpoint)
    model.load_state_dict(checkpoint["model"])
    model = model.eval().to(device)

    dataset = TGSDataset(image_dir, mask_dir, ids, train=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    rows = score(model, loader, ids, mask_dir, device)
    averages = {key: float(np.mean([row[key] for row in rows]))
                for key in rows[0] if key.endswith(("_iou", "_tiou"))}
    counts = {key: sum(row[key] for row in rows)
              for key in ("true_positive", "false_positive", "false_negative")}
    tp, fp, fn = counts.values()
    union = tp + fp + fn
    summary = {
        "images": len(rows),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_sha256": sha256(args.checkpoint),
        "split": str(args.split),
        "split_sha256": sha256(args.split),
        "data": str(args.data),
        "pytorch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
        "batch_size": args.batch_size,
        "probability_dtype": "float32",
        **averages,
        **counts,
        "softmax_micro_iou": tp / union if union else 1.0,
        "softmax_micro_dice": 2 * tp / (union + tp) if union else 1.0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "per_image.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
