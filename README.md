# DpSSeg

DpSSeg segments salt in 2D seismic images. It fuses features from four decoder stages and supervises each stage with an auxiliary segmentation head. The gated model adds residual pyramid pooling at the encoder bottleneck.

## Setup

Run from the repository root with Python 3.12 and a CUDA-capable PyTorch installation. The reference environment used an RTX 5060 Ti, PyTorch 2.7.1, torchvision 0.22.1, and CUDA 12.8.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-baselines.txt
```

Install `requirements.txt` alone if you only need DpSSeg without the three `segmentation-models-pytorch` baselines. The first training run retrieves ImageNet encoder weights through torchvision or `segmentation-models-pytorch`.

## Data

- **TGS.** Download the labeled training archive from the [TGS Salt Identification Challenge](https://www.kaggle.com/competitions/tgs-salt-identification-challenge/data). Place PNGs under `data/tgs/train/images` and `data/tgs/train/masks`. The included split fixes 3,200 training images and 800 validation images. All reported TGS mIoU values use the 800 held-out labels.
- **SEAM.** Download `SaltBody.zip` from the [SAG dataset record](https://doi.org/10.5281/zenodo.13892216) and place it under `data/seam`. The evaluator reads only the 202 labeled SEAM sections under `SaltBody/seam/`. The archive used in this study has SHA-256 `2f40d75c03aa840fe3f5871f1666b90e9c2c4a39df5109d8651327437126bcf5`.

## Reproduce the experiments

```sh
python -m dpseg.reproduce all --plan
python -m dpseg.reproduce main
python -m dpseg.reproduce ablations
python -m dpseg.reproduce repeats
python -m dpseg.reproduce weights
python -m dpseg.reproduce size
python -m dpseg.reproduce fps
```

`all` runs these stages in order. Use `--data`, `--archive`, and `--output` for custom paths. Training and evaluation stages reuse their completed checkpoints and scores. Per-model training logs and checkpoints are saved under `runs/final/` by default. Use a fresh output directory when changing inputs.

| Stage | Experiment | Output under `runs/final/` |
| --- | --- | --- |
| `main` | Gated DpSSeg, original DpSSeg, U-Net, DeepLabV3+, and PSPNet | `matched/comparison.csv` |
| `ablations` | Remove multi-scale fusion or deep supervision from gated DpSSeg | `ablations/comparison.csv` |
| `repeats` | Three paired runs of gated and original DpSSeg | `repeats/per_seed.csv`, `repeats/summary.csv` |
| `weights` | Three paired runs for each of four auxiliary supervision settings | `weights/per_run.csv`, `weights/summary.csv` |
| `size` | 640, 1,600, 2,560, and 3,200 training images with the same validation split | `training_size/comparison.csv` |
| `fps` | GPU forward throughput for gated and original DpSSeg at batch sizes 1, 8, and 32 | `fps/comparison.csv`, `fps/protocol.json` |

The matched five-model experiment uses ResNet-34 encoders initialized with ImageNet weights, 100 epochs, training batch size 8, SGD with momentum 0.9 and weight decay 0.00001, and a cosine schedule from 0.001 to 0.0001. Main supervision uses cross-entropy plus 0.5 times the foreground soft Dice loss. DpSSeg adds auxiliary cross-entropy at four decoder stages, with normalized weights 0.1, 0.1, 0.2, and 0.6 from coarse to fine. Training uses random horizontal flips, right-angle rotations, and brightness perturbations. The final-epoch checkpoint is used for both datasets.

The TGS evaluator computes foreground softmax probabilities, crops the padded region, resizes to the original mask, and thresholds at 0.5. The SEAM evaluator uses the same trained checkpoint with 101-pixel tiles, stride 50, uniform overlap averaging, and threshold 0.5. Mask codes 50, 100, 150, and 200 are combined into the salt class. The main scores use a single orientation on both datasets. Two-class mIoU averages salt and background IoUs after pooling pixel confusion counts over the evaluation set. The checkpoint hash links each model's TGS and SEAM results.

Timing uses FP32 with TF32 disabled, 256 × 256 inputs on the GPU, 20 warm-up forwards and 100 timed forwards per trial, and the median of five trials. CUDA events measure model forward only. The paper's DpSSeg timings came from a five-model session. The `fps` command times gated and original DpSSeg using the same per-trial settings.
