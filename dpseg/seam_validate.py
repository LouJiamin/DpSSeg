"""Score frozen TGS checkpoints on the published SAG SEAM sections."""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dpseg.model import build_from_ckpt
from dpseg.rescore import sha256
from dpseg.section_inference import STRIDE, THRESHOLD, TILE_SIZE, measure, predict_section, section_tiles


def read_sections(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        metadata = archive.read("SaltBody/seam/checkMeta.txt").decode("utf-8")
        members = set(archive.namelist())
        section_paths = {}
        for line in metadata.splitlines():
            _, _, image_path, mask_path, _, volume, name = line.split("\t")
            key = (volume, name)
            previous = section_paths.setdefault(key, (image_path, mask_path))
            if previous != (image_path, mask_path):
                raise ValueError(f"Inconsistent image and mask paths for {name}")
        expected = {path for pair in section_paths.values() for path in pair}
        available = {name for name in members if name.startswith("SaltBody/seam/") and name.endswith(".png")}
        if expected != available or len(section_paths) != 202 or len(available) != 404:
            raise ValueError("Expected exactly 202 distinct SEAM image–mask pairs.")

        sections = []
        mask_codes = set()
        for (_, name), (image_path, mask_path) in section_paths.items():
            with Image.open(io.BytesIO(archive.read(image_path))) as source:
                seismic = np.array(source.convert("L"))
            with Image.open(io.BytesIO(archive.read(mask_path))) as source:
                mask = np.asarray(source.convert("RGB"))
            if seismic.shape != mask.shape[:2] or not np.all(mask == mask[..., :1]):
                raise ValueError(f"Unexpected image or mask geometry for {name}")
            codes = set(np.unique(mask[..., 0]).tolist())
            if not codes <= {0, 50, 100, 150, 200} or 0 not in codes or len(codes) < 2:
                raise ValueError(f"Unexpected instance codes for {name}: {codes}")
            mask_codes.update(codes)
            sections.append((name, seismic, mask[..., 0] > 0))
    return sections, sorted(mask_codes)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, name, direction):
    tp, fp, fn = (sum(row[key] for row in rows) for key in
                  ("true_positive", "false_positive", "false_negative"))
    return {
        "checkpoint": name, "direction": direction, "sections": len(rows),
        "micro_iou": tp / (tp + fp + fn),
        "micro_dice": 2 * tp / (2 * tp + fp + fn),
        "macro_iou": float(np.mean([row["salt_iou"] for row in rows])),
        "macro_dice": float(np.mean([row["salt_dice"] for row in rows])),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn), "true_positive": tp, "false_positive": fp, "false_negative": fn,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.batch_size < 1 or not torch.cuda.is_available():
        parser.error("A positive batch size and CUDA are required.")

    weights = {}
    for entry in args.checkpoint:
        tag, separator, path = entry.partition("=")
        if not separator or not path or not tag or not tag.replace("-", "").replace("_", "").isalnum() or tag in weights:
            parser.error("Use a unique alphanumeric NAME=PATH for each checkpoint.")
        weights[tag] = Path(path)
    sections, mask_codes = read_sections(args.archive)
    grids = {shape: section_tiles(shape) for shape in {seismic.shape for _, seismic, _ in sections}}
    device = torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    provenance, results = {}, []
    for tag, weight in weights.items():
        checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
        checkpoint["cfg"] = {**checkpoint["cfg"], "pretrained": False}
        model = build_from_ckpt(checkpoint)
        model.load_state_dict(checkpoint["model"])
        model.eval().to(device)
        provenance[tag] = {"path": str(weight), "epoch": checkpoint["epoch"], "sha256": sha256(weight)}

        print(f"[{tag}] TGS checkpoint epoch {checkpoint['epoch']} | {len(sections)} SEAM sections", flush=True)
        rows = []
        for index, (name, seismic, target) in enumerate(sections, 1):
            probability = predict_section(model, seismic, grids[seismic.shape], device, args.batch_size)
            scores = measure(probability > THRESHOLD, target, np.ones_like(target))
            rows.append({"section": name, "direction": name.split("_")[0], **scores})
            if index == 1 or index % 10 == 0 or index == len(sections):
                print(f"[{tag}] {index}/{len(sections)} | {name} | IoU {scores['salt_iou']:.4f}", flush=True)
        write_csv(args.output / f"{tag}_per_section.csv", rows)
        results.append(aggregate(rows, tag, "all"))
        for direction in ("iline", "xline"):
            results.append(aggregate([row for row in rows if row["direction"] == direction], tag, direction))
        del model, checkpoint
        torch.cuda.empty_cache()

    write_csv(args.output / "comparison.csv", results)
    summary = {
        "archive": str(args.archive),
        "archive_sha256": sha256(args.archive),
        "device": torch.cuda.get_device_name(),
        "batch_size": args.batch_size,
        "tile_size": TILE_SIZE,
        "tile_stride": STRIDE,
        "tile_blend": "uniform",
        "probability_threshold": THRESHOLD,
        "horizontal_flip_tta": False,
        "amplitude": "grayscale from published PNG, no extra contrast clipping",
        "salt_mask": {"background": 0, "salt_instances": mask_codes[1:]},
        "checkpoints": provenance,
        "results": results,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {args.output / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
