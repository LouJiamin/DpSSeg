"""Measure steady-state FPS for epoch-100 evaluation checkpoints."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import torch

from dpseg.protocol import write_comparison
from dpseg.model import build_from_ckpt
from dpseg.rescore import sha256


BATCHES = (1, 8, 32)
SIZE = 256
WARMUP = 20
ITERATIONS = 100


def load_models(accuracy_path, paths):
    with accuracy_path.open(encoding="utf-8", newline="") as stream:
        accuracy = {row["model"]: row for row in csv.DictReader(stream)}
    models, checkpoints = {}, {}
    for name, path in paths.items():
        digest = sha256(path)
        if digest != accuracy[name]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint differs from the accuracy table: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["args"]["seed"], checkpoint["epoch"]) != (42, 100):
            raise ValueError(f"Expected seed 42, epoch 100: {path}")
        checkpoint["cfg"]["pretrained"] = False
        model = build_from_ckpt(checkpoint)
        model.load_state_dict(checkpoint["model"])
        models[name] = model.eval().to(device="cuda", dtype=torch.float32)
        checkpoints[name] = {"path": str(path), "sha256": digest, "seed": 42, "epoch": 100,
                             "parameters": sum(parameter.numel() for parameter in model.parameters())}
    return models, checkpoints


@torch.inference_mode()
def measure(model, images):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Materialize the timing events and warm up this exact model and batch before timing.
    start.record()
    end.record()
    for _ in range(WARMUP):
        model(images)
    torch.cuda.synchronize()
    start.record()
    for _ in range(ITERATIONS):
        model(images)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / ITERATIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accuracy", type=Path, required=True, help="Matched main comparison CSV")
    parser.add_argument("--checkpoint", action="append", required=True, metavar="MODEL=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {}
    for entry in args.checkpoint:
        model, separator, path = entry.partition("=")
        if not separator or not model or not path or model in paths:
            parser.error("Provide unique MODEL=PATH entries matching the comparison CSV.")
        paths[model] = Path(path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    models, checkpoints = load_models(args.accuracy, paths)
    order = list(models)
    protocol = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "precision": "FP32, TF32 off", "size": SIZE, "batches": BATCHES,
                "warmup_for_each_model_and_trial": WARMUP, "timed_forwards_per_trial": ITERATIONS,
                "trials": 5, "timing": "CUDA events around consecutive GPU model forwards",
                "scope": "Model forward, input already on GPU. Excludes loading, preprocessing, transfers, "
                         "warm-up, TTA, and post-processing.",
                "order": "Cyclic rotation across five trials per batch.",
                "checkpoints": checkpoints}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    generator = torch.Generator(device="cuda").manual_seed(42)
    raw, summary = [], []
    for batch in BATCHES:
        images = torch.randn(batch, 3, SIZE, SIZE, generator=generator, device="cuda", dtype=torch.float32)
        for trial in range(5):
            start = trial % len(order)
            for position, name in enumerate(order[start:] + order[:start], start=1):
                ms = measure(models[name], images)
                raw.append({"model": name, "batch": batch, "trial": trial + 1, "position": position,
                            "batch_ms": ms, "ms_per_image": ms / batch, "fps": 1000 * batch / ms})
                print(f"batch {batch:2} | trial {trial + 1}/5 | {name:13} | {raw[-1]['fps']:.1f} FPS",
                      flush=True)
            write_comparison(out / "trials.csv", raw)
        for name in order:
            measurements = [row for row in raw if row["model"] == name and row["batch"] == batch]
            fps = [row["fps"] for row in measurements]
            ms = median(row["batch_ms"] for row in measurements)
            summary.append({"model": name, "batch": batch, "fps": median(fps), "batch_ms": ms,
                            "ms_per_image": ms / batch, "fps_min": min(fps), "fps_max": max(fps),
                            "checkpoint_sha256": checkpoints[name]["sha256"]})
    write_comparison(out / "comparison.csv", summary)
    print(f"Complete: {out / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
