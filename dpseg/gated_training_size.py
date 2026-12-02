"""Measure gated DpSSeg's sensitivity to the number of labeled TGS images."""

import argparse
import os
from pathlib import Path

from dpseg.protocol import pixel_count, read_json, run, write_comparison
from dpseg.gated_ablations import score, training_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    ref, out = args.reference.resolve(), args.output.resolve()
    if out == ref:
        parser.error("Use a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(PYTHONUTF8="1", TORCH_HOME=str(ref.parent / "torch_cache"))
    cfg = read_json(ref / "runs/gated/config.json")
    if (not cfg["gated_context"] or cfg["no_fusion"] or cfg["no_aux"] or cfg["subset"] is not None
            or (cfg["loss"], cfg["bs"], cfg["n_train"], cfg["n_select"]) != ("ce_dice", 8, 3200, 800)):
        raise ValueError("Expected the complete gated CE+Dice reference")
    data, split = Path(cfg["data"]), Path(cfg["split"])
    partition = read_json(split)
    train, val = set(partition["train_ids"]), set(partition["val_ids"])
    if len(train) != 3200 or len(val) != 800 or train & val:
        raise ValueError("Expected disjoint TGS datasets of 3200 and 800 images")
    pixels = sum(pixel_count(data / "train" / "masks" / f"{i}.png") for i in val)
    rows = [{"training_images": 3200, **score(ref, "gated", split, pixels, cfg)}]
    write_comparison(out / "progress.csv", rows)
    for count in (640, 1600, 2560):
        tag = f"gated_{count}"
        folder = out / "runs" / tag
        if not (folder / "summary.json").is_file():
            run("dpseg.train", [*training_args(cfg, out), "--tag", tag, "--subset", count],
                out / f"{tag}_train.log")
        predictions = out / "tgs" / tag
        if not (predictions / "summary.json").is_file():
            run("dpseg.rescore", ["--data", data, "--split", split, "--out", predictions, "--batch-size", 24,
                                  "--checkpoint", folder / "best.pth"], out / f"{tag}_tgs.log")
        result = score(out, tag, split, pixels, {**cfg, "subset": count, "n_train": count})
        rows.append({"training_images": count, **result})
        write_comparison(out / "progress.csv", rows)
        print(f"{count} training images: TGS two-class mIoU {result['miou']:.4f}", flush=True)
    write_comparison(out / "comparison.csv", sorted(rows, key=lambda row: row["training_images"]))
    print(f"Complete: {out / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
