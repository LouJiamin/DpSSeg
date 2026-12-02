"""Compare four auxiliary loss settings on the final gated architecture."""

import argparse
import os
from pathlib import Path
from statistics import mean, stdev

from dpseg.protocol import pixel_count, read_json, run, write_comparison
from dpseg.gated_ablations import score, training_args


SEEDS = (42, 43, 44)
WEIGHTS = {"fine_weighted": "0.1,0.1,0.2,0.6", "uniform": "0.25,0.25,0.25,0.25",
           "coarse_weighted": "0.4,0.3,0.2,0.1", "no_aux": "0"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference", "repeats", "ablations", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    references = {("fine_weighted", 42): (args.reference, "gated"),
                  ("fine_weighted", 43): (args.repeats / "seed_43", "gated"),
                  ("fine_weighted", 44): (args.repeats / "seed_44", "gated"),
                  ("no_aux", 42): (args.ablations, "gated_no_aux")}
    if out in {folder.resolve() for folder, _ in references.values()}:
        parser.error("Use a separate output directory for the sensitivity experiment")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(PYTHONUTF8="1", TORCH_HOME=str(args.reference.resolve().parent / "torch_cache"))
    template = read_json(args.reference / "runs/gated/config.json")
    if (template["aux_weights"] != WEIGHTS["fine_weighted"] or not template["gated_context"]
            or template["no_aux"] or template["no_fusion"] or template["loss"] != "ce_dice"):
        raise ValueError("Reference must use the complete gated model and the declared training protocol")
    split, data = Path(template["split"]), Path(template["data"])
    partition = read_json(split)
    train, val = set(partition["train_ids"]), set(partition["val_ids"])
    if len(train) != 3200 or len(val) != 800 or train & val:
        raise ValueError("Expected the fixed, disjoint TGS 3200/800 split")
    pixels = sum(pixel_count(data / "train" / "masks" / f"{i}.png") for i in val)
    rows = []

    def add(setting, seed, folder, tag, cfg):
        result = score(folder, tag, split, pixels, cfg)
        rows.append({"setting": setting, "seed": seed, "aux_weights_coarse_to_fine": WEIGHTS[setting],
                     **result})
        write_comparison(out / "per_run.csv", rows)
        print(f"{setting}, run {seed}: two-class TGS mIoU {result['miou']:.4f}", flush=True)

    for (setting, seed), (folder, tag) in references.items():
        # The existing no-aux run used the default weight argument, which is ignored when disabled.
        add(setting, seed, folder, tag, {**template, "seed": seed, "no_aux": setting == "no_aux"})

    for seed in SEEDS:
        for setting, weights in WEIGHTS.items():
            if (setting, seed) in references:
                continue
            tag = f"{setting}_s{seed}"
            cfg = {**template, "seed": seed, "aux_weights": weights, "no_aux": setting == "no_aux"}
            folder = out / "runs" / tag
            if not (folder / "summary.json").is_file():
                flags = ["--no-aux"] if cfg["no_aux"] else []
                run("dpseg.train", [*training_args(cfg, out), "--tag", tag, *flags], out / f"{tag}_train.log")
            predictions = out / "tgs" / tag
            if not (predictions / "summary.json").is_file():
                run("dpseg.rescore", ["--data", data, "--split", split, "--out", predictions, "--batch-size", 24,
                                      "--checkpoint", folder / "best.pth"], out / f"{tag}_tgs.log")
            add(setting, seed, out, tag, cfg)

    summary = []
    for setting, weights in WEIGHTS.items():
        values = [row["miou"] for row in rows if row["setting"] == setting]
        summary.append({"setting": setting, "aux_weights_coarse_to_fine": weights, "n": len(values),
                        "mean_tgs_miou": mean(values), "sample_sd_tgs_miou": stdev(values)})
    write_comparison(out / "summary.csv", summary)
    print(f"Complete: {out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
