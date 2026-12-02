"""Train the two core ablations against an existing complete gated model."""

import argparse
import os
from pathlib import Path

from dpseg.protocol import pixel_count, read_json, run, scores, write_comparison
from dpseg.rescore import sha256


def score(source, tag, split, pixels, expected_config):
    folder = source / "runs" / tag
    config = read_json(folder / "config.json")
    for key, value in expected_config.items():
        if key not in {"out", "tag"} and config[key] != value:
            raise ValueError(f"{tag}: unexpected training setting {key}")
    result = read_json(source / "tgs" / tag / "summary.json")
    digest = sha256(folder / "best.pth")
    if (result["images"], result["checkpoint_epoch"], result["split_sha256"], result["checkpoint_sha256"]) != (
        800, 100, sha256(split), digest
    ):
        raise ValueError(f"{tag}: evaluation must match the fixed TGS split and epoch-100 weights")
    metrics = scores(result, pixels)
    return {"model": tag, "epoch": 100, **metrics, "checkpoint_sha256": digest}


def training_args(cfg, output):
    options = ["--data", cfg["data"], "--split", cfg["split"], "--out", output]
    for key in ("arch", "encoder", "epochs", "schedule_epochs", "bs", "lr", "min_lr", "wd", "seed",
                "workers", "img_size", "aux_weights", "loss", "select"):
        options.extend(("--" + key.replace("_", "-"), cfg[key]))
    return [*options, "--gated-context", "--resumable", "--final-only"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference, output = args.reference.resolve(), args.output.resolve()
    if reference == output:
        parser.error("Use a separate output directory for ablations")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["TORCH_HOME"] = str(reference.parent / "torch_cache")
    cfg = read_json(reference / "runs/gated/config.json")
    if not cfg["gated_context"] or cfg["no_aux"] or cfg["no_fusion"] or not cfg["final_only"]:
        raise ValueError("Reference must be the complete gated model evaluated at its final epoch")
    data, split = Path(cfg["data"]), Path(cfg["split"])
    partition = read_json(split)
    train, val = set(partition["train_ids"]), set(partition["val_ids"])
    if len(train) != 3200 or len(val) != 800 or train & val:
        raise ValueError("Expected disjoint training and validation sets of 3200 and 800")
    pixels = sum(pixel_count(data / "train" / "masks" / f"{image_id}.png") for image_id in val)
    rows = [score(reference, "gated", split, pixels, cfg)]
    write_comparison(output / "progress.csv", rows)
    print(f"Reused complete gated reference: TGS mIoU {rows[0]['miou']:.4f}", flush=True)
    training_options = training_args(cfg, output)
    for tag, option in (("gated_no_fusion", "--no-fusion"), ("gated_no_aux", "--no-aux")):
        folder = output / "runs" / tag
        if not (folder / "summary.json").is_file():
            run("dpseg.train", [*training_options, "--tag", tag, option], output / f"{tag}_train.log")
        predictions = output / "tgs" / tag
        if not (predictions / "summary.json").is_file():
            run("dpseg.rescore", ["--data", data, "--split", split, "--out", predictions, "--batch-size", 24,
                                  "--checkpoint", folder / "best.pth"], output / f"{tag}_tgs.log")
        rows.append(score(output, tag, split, pixels, {**cfg, option[2:].replace("-", "_"): True}))
        write_comparison(output / "progress.csv", rows)
        print(f"{tag}: TGS mIoU {rows[-1]['miou']:.4f}", flush=True)
    write_comparison(output / "comparison.csv", rows)
    print(f"Complete: {output / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
