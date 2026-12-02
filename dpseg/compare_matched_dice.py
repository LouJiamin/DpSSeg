"""Run the three external baselines with the final DpSSeg training protocol."""

import argparse
import os
from pathlib import Path
from time import time_ns

from dpseg.protocol import dataset_counts, read_json, run, write_comparison
from dpseg.gated_ablations import training_args
from dpseg.repeat_gated import score_evaluation, score_run
from dpseg.rescore import sha256


BASELINES = ("unet", "deeplabv3plus", "pspnet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "gated-reference", "control-reference", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    temp = out / "tmp"
    temp.mkdir(exist_ok=True)
    os.environ.update(PYTHONUTF8="1", TORCH_HOME=str(out.parent / "torch_cache"),
                      TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp))
    ref = read_json(args.gated_reference / "runs/gated/config.json")
    data, split = Path(ref["data"]), Path(ref["split"])
    archive = args.archive.resolve()
    evidence = sha256(split), sha256(archive), dataset_counts(data, split, archive)
    rows = [score_run(args.gated_reference, "gated", 42, *evidence),
            score_run(args.control_reference, "control", 42, *evidence)]
    write_comparison(out / "progress.csv", rows)
    for model in BASELINES:
        cfg = {**ref, "arch": model}
        options = [option for option in training_args(cfg, out) if option != "--gated-context"]
        folder = out / "runs" / model
        if not (folder / "summary.json").is_file():
            run("dpseg.train", [*options, "--tag", model], out / f"{model}_train.log")
        actual = read_json(folder / "config.json")
        expected = {**cfg, "tag": model, "out": str(out), "gated_context": False}
        if actual != expected:
            raise ValueError(f"{model}: settings differ from the matched training protocol")
        checkpoint = folder / "best.pth"
        tgs, seam = out / "tgs" / model, out / "seam" / model
        if not (tgs / "summary.json").is_file():
            run("dpseg.rescore", ["--data", data, "--split", split, "--checkpoint", checkpoint,
                                  "--out", tgs, "--batch-size", 24], out / f"{model}_tgs.log")
        if not (seam / "summary.json").is_file():
            if seam.exists():
                seam.rename(seam.with_name(f"{model}_incomplete_{time_ns()}"))
            run("dpseg.seam_validate", ["--archive", archive, "--output", seam, "--checkpoint",
                                        f"{model}={checkpoint}", "--batch-size", 24], out / f"{model}_seam.log")
        rows.append(score_evaluation(out, checkpoint, model, ref["seed"], *evidence))
        write_comparison(out / "progress.csv", rows)
    write_comparison(out / "comparison.csv", rows)
    print(f"Complete: {out / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
