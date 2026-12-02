"""Run the final DpSSeg experiments from a clean checkout."""

import argparse
import os
from pathlib import Path
from shlex import join
import subprocess
import sys
from time import time_ns

from dpseg.protocol import read_json, run


SPLIT = Path(__file__).resolve().parents[1] / "splits/split_3200_800_k5.json"
STAGES = ("main", "ablations", "repeats", "weights", "size", "fps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *STAGES))
    parser.add_argument("--data", type=Path, default=Path("data/tgs"))
    parser.add_argument("--archive", type=Path, default=Path("data/seam/SaltBody.zip"))
    parser.add_argument("--output", type=Path, default=Path("runs/final"))
    parser.add_argument("--plan", action="store_true", help="Print commands without training or scoring")
    args = parser.parse_args()
    data, archive, output = args.data.resolve(), args.archive.resolve(), args.output.resolve()
    stages = STAGES if args.stage == "all" else (args.stage,)
    if not args.plan and "main" in stages and not all(
        (data / "train" / name).is_dir() for name in ("images", "masks")
    ):
        parser.error(f"Expected train/images and train/masks under {data}")
    if not args.plan and {"main", "repeats"}.intersection(stages) and not archive.is_file():
        parser.error(f"SEAM archive not found: {archive}")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("TORCH_HOME", str(output / "torch_cache"))
    os.environ["TGS_CROP"] = "202"

    reference = output / "reference"
    comparison = output / "matched"
    repeats = output / "repeats"
    ablations = output / "ablations"
    def weights(tag):
        return reference / "runs" / tag / "best.pth"

    def command(module, options, *, log=None):
        if args.plan:
            invocation = [sys.executable, "-m", module, *map(str, options)]
            if os.name == "nt":
                quoted = ["'" + part.replace("'", "''") + "'" for part in invocation]
                print("& " + " ".join(quoted))
            else:
                print(join(invocation))
        elif log is not None:
            log.parent.mkdir(parents=True, exist_ok=True)
            run(module, options, log)
        else:
            subprocess.run([sys.executable, "-B", "-u", "-m", module, *map(str, options)], check=True)

    if "main" in stages:
        for tag, flags in (("control", []), ("gated", ["--gated-context"])):
            folder = reference / "runs" / tag
            if not args.plan and (folder / "config.json").is_file():
                existing = read_json(folder / "config.json")
                if (existing["data"], existing["split"]) != (str(data), str(SPLIT)):
                    parser.error(f"{folder} uses different input paths. Choose a fresh --output.")
            if args.plan or not (folder / "summary.json").is_file():
                command("dpseg.train", ["--data", data, "--split", SPLIT, "--out", reference,
                        "--tag", tag, "--epochs", 100, "--schedule-epochs", 100, "--bs", 8,
                        "--loss", "ce_dice", "--workers", 2, "--seed", 42, "--final-only",
                        "--resumable", *flags], log=reference / f"{tag}_train.log")
            tgs = reference / "tgs" / tag
            if args.plan or not (tgs / "summary.json").is_file():
                command("dpseg.rescore", ["--data", data, "--split", SPLIT, "--checkpoint",
                        weights(tag), "--out", tgs, "--batch-size", 24],
                        log=reference / f"{tag}_tgs.log")
            seam = reference / "seam" / tag
            if args.plan or not (seam / "summary.json").is_file():
                if not args.plan and seam.exists():
                    seam.rename(seam.with_name(f"{tag}_incomplete_{time_ns()}"))
                command("dpseg.seam_validate", ["--archive", archive, "--checkpoint",
                        f"{tag}={weights(tag)}", "--output", seam, "--batch-size", 24],
                        log=reference / f"{tag}_seam.log")
        command("dpseg.compare_matched_dice", ["--archive", archive, "--gated-reference",
                reference, "--control-reference", reference, "--output", comparison])
    elif not args.plan and not (comparison / "comparison.csv").is_file():
        parser.error(f"Run the main stage first to generate {comparison / 'comparison.csv'}")

    if "ablations" in stages:
        command("dpseg.gated_ablations", ["--reference", reference, "--output", ablations])
    if "repeats" in stages:
        command("dpseg.repeat_gated", ["--archive", archive, "--control-reference", reference,
                "--gated-reference", reference, "--output", repeats])
    if "weights" in stages:
        if not args.plan and not all(path.is_file() for path in
                                    (repeats / "summary.csv", ablations / "comparison.csv")):
            parser.error("Run the ablations and repeats stages before weights.")
        command("dpseg.gated_aux_sensitivity", ["--reference", reference, "--repeats", repeats,
                "--ablations", ablations, "--output", output / "weights"])
    if "size" in stages:
        command("dpseg.gated_training_size", ["--reference", reference,
                "--output", output / "training_size"])
    if "fps" in stages:
        command("dpseg.bench_comparison", ["--accuracy", comparison / "comparison.csv",
                "--checkpoint", f"control={weights('control')}", "--checkpoint",
                f"gated={weights('gated')}", "--output", output / "fps"])


if __name__ == "__main__":
    main()
