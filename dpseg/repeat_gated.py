"""Repeat the matched original and gated-pooling experiment on two new seeds."""

import argparse
import os
from pathlib import Path
from statistics import mean, stdev
from time import time_ns

from dpseg.protocol import dataset_counts, read_json, run, scores, write_comparison
from dpseg.rescore import sha256


MODELS = ("control", "gated")
METRICS = ("tgs_miou", "seam_miou")


def score_run(source, model, seed, split_digest, archive_digest, pixel_totals):
    folder = source / "runs" / model
    config = read_json(folder / "config.json")
    summary = read_json(folder / "summary.json")
    expected = {"arch": "dpseg", "seed": seed, "bs": 8, "loss": "ce_dice", "img_size": 256,
                "schedule_epochs": 100, "final_only": True, "aux_weights": "0.1,0.1,0.2,0.6",
                "lr": 0.001, "min_lr": 0.0001, "wd": 0.00001}
    disabled = ("pyramid_context", "slim_decoder", "detail_fusion", "no_scse", "no_fusion", "no_aux",
                "no_pretrained", "init_checkpoint")
    if (any(config[key] != value for key, value in expected.items()) or any(config[key] for key in disabled)
            or config.get("gated_context", False) != (model == "gated")
            or (summary["epochs"], summary["best_epoch"], summary["n_train"], summary["n_select"])
               != (100, 100, 3200, 800)):
        raise ValueError(f"Unexpected training protocol for {model}, seed {seed}")
    return score_evaluation(source, folder / "best.pth", model, seed, split_digest, archive_digest, pixel_totals)


def score_evaluation(source, checkpoint, model, seed, split_digest, archive_digest, pixel_totals):
    tgs = read_json(source / "tgs" / model / "summary.json")
    seam = read_json(source / "seam" / model / "summary.json")
    seam_all = next(row for row in seam["results"] if row["direction"] == "all")
    weight = seam["checkpoints"][model]
    digest = sha256(checkpoint)
    if ((tgs["images"], seam_all["sections"], tgs["checkpoint_epoch"], weight["epoch"]) != (800, 202, 100, 100)
            or tgs["split_sha256"] != split_digest or seam["archive_sha256"] != archive_digest
            or tgs["checkpoint_sha256"] != digest or weight["sha256"] != digest
            or (seam["tile_size"], seam["tile_stride"], seam["tile_blend"], seam["probability_threshold"],
                seam["horizontal_flip_tta"]) != (101, 50, "uniform", 0.5, False)):
        raise ValueError(f"Unexpected evaluation protocol for {model}, seed {seed}")
    return {"seed": seed, "model": model, "checkpoint_sha256": digest,
            "tgs_miou": scores(tgs, pixel_totals[0])["miou"],
            "seam_miou": scores(seam_all, pixel_totals[1])["miou"]}


def update_results(out, rows):
    write_comparison(out / "per_seed.csv", rows)
    pairs = {(row["seed"], row["model"]): row for row in rows}
    deltas = []
    for seed in (42, 43, 44):
        if all((seed, model) in pairs for model in MODELS):
            deltas.append({"seed": seed, **{
                metric: pairs[seed, "gated"][metric] - pairs[seed, "control"][metric] for metric in METRICS}})
    if deltas:
        write_comparison(out / "paired_deltas.csv", deltas)
    if len(deltas) == 3:
        summary = []
        for group in (*MODELS, "gated_minus_control"):
            observations = deltas if group == "gated_minus_control" else [r for r in rows if r["model"] == group]
            for metric in METRICS:
                values = [row[metric] for row in observations]
                summary.append({"group": group, "metric": metric, "n": len(values),
                                "mean": mean(values), "sample_sd": stdev(values)})
        write_comparison(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "output", "control-reference", "gated-reference"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(out.parent / "torch_cache"))
    os.environ["PYTHONUTF8"] = "1"
    references = {"control": args.control_reference.resolve(), "gated": args.gated_reference.resolve()}
    config = read_json(references["control"] / "runs/control/config.json")
    split, data = Path(config["split"]), Path(config["data"])
    archive = args.archive.resolve()
    split_digest, archive_digest = sha256(split), sha256(archive)
    pixel_totals = dataset_counts(data, split, archive)
    rows = [score_run(references[model], model, 42, split_digest, archive_digest, pixel_totals) for model in MODELS]
    update_results(out, rows)
    print("Reused seed 42; training order: control 43, gated 43, control 44, gated 44.", flush=True)
    for seed in (43, 44):
        source = out / f"seed_{seed}"
        source.mkdir(exist_ok=True)
        for model in MODELS:
            print(f"Seed {seed} | {model}", flush=True)
            folder = source / "runs" / model
            if not (folder / "summary.json").is_file():
                flags = ["--gated-context"] if model == "gated" else []
                run("dpseg.train", ["--data", data, "--out", source, "--split", split, "--tag", model,
                                    "--epochs", 100, "--schedule-epochs", 100, "--loss", "ce_dice",
                                    "--bs", 8, "--workers", 2, "--seed", seed, "--final-only",
                                    "--resumable", *flags], source / f"{model}_train.log")
            checkpoint = folder / "best.pth"
            tgs, seam = source / "tgs" / model, source / "seam" / model
            if not (tgs / "summary.json").is_file():
                run("dpseg.rescore", ["--data", data, "--checkpoint", checkpoint, "--split", split,
                                      "--out", tgs, "--batch-size", 24], source / f"{model}_tgs.log")
            if not (seam / "summary.json").is_file():
                if seam.exists():
                    seam.rename(seam.with_name(f"{model}_incomplete_{time_ns()}"))
                run("dpseg.seam_validate", ["--archive", archive, "--output", seam, "--checkpoint",
                                            f"{model}={checkpoint}", "--batch-size", 24], source / f"{model}_seam.log")
            rows.append(score_run(source, model, seed, split_digest, archive_digest, pixel_totals))
            update_results(out, rows)
    print(f"Complete: {out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
