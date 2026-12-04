# DpSSeg

DpSSeg segments salt in 2D seismic images. It combines features from four decoder stages and supervises each with an auxiliary segmentation head. The gated variant adds gated residual pyramid pooling at the encoder bottleneck.

## Setup

Run the commands from the repository root. We ran the experiments with Python 3.12, PyTorch 2.7.1, torchvision 0.22.1, and CUDA 12.8 on an NVIDIA RTX 5060 Ti.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-baselines.txt
```

For DpSSeg alone, use `requirements.txt` in the second command. The first training run downloads ImageNet encoder weights through torchvision or `segmentation-models-pytorch`.

## Data

- **TGS.** Download the labeled training archive from the [TGS Salt Identification Challenge](https://www.kaggle.com/competitions/tgs-salt-identification-challenge/data). Put the PNG images in `data/tgs/train/images` and the masks in `data/tgs/train/masks`. The supplied split uses 3,200 images for training and 800 for validation. The TGS mIoU scores are computed on those 800 validation images.
- **SEAM.** Download `SaltBody.zip` from the [SAG dataset record](https://doi.org/10.5281/zenodo.13892216) and save it as `data/seam/SaltBody.zip`. Evaluation uses the 202 labeled SEAM sections in the archive.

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

Use `--plan` to print the commands without running them. The `all` command runs the experiments in the order shown. If you run them individually, start with `main`, and run `ablations` and `repeats` before `weights`.

Use `--data`, `--archive`, and `--output` to set the TGS directory, SEAM archive, and output directory. Training logs and checkpoints are saved under `runs/final/` by default. The scripts reuse completed checkpoints and scores, so use a fresh output directory when changing the inputs.

| Stage | Experiment | Output under `runs/final/` |
| --- | --- | --- |
| `main` | One training run per model for gated DpSSeg, original DpSSeg, U-Net, DeepLabV3+, and PSPNet | `matched/comparison.csv` |
| `ablations` | Remove multi-scale fusion or deep supervision from gated DpSSeg | `ablations/comparison.csv` |
| `repeats` | Three paired runs comparing gated and original DpSSeg | `repeats/per_seed.csv`, `repeats/summary.csv` |
| `weights` | Three runs per auxiliary supervision setting, with the same random seeds across all four settings | `weights/per_run.csv`, `weights/summary.csv` |
| `size` | Train on 640, 1,600, 2,560, or 3,200 images using the same validation split | `training_size/comparison.csv` |
| `fps` | Measure GPU forward throughput for gated and original DpSSeg at batch sizes 1, 8, and 32 | `fps/comparison.csv`, `fps/protocol.json` |

All five models in the main comparison use ImageNet-pretrained ResNet-34 encoders. We train for 100 epochs with a batch size of 8 using SGD with momentum 0.9 and weight decay 0.00001. The learning rate follows a cosine schedule from 0.001 to 0.0001. Training augmentation consists of random horizontal flips, right-angle rotations, and brightness perturbations. The main segmentation loss is cross-entropy plus 0.5 times the foreground soft Dice loss. DpSSeg also uses auxiliary cross-entropy at four decoder stages, with normalized weights of 0.1, 0.1, 0.2, and 0.6 from coarse to fine.

For each model, we evaluate the weights from the final training epoch on TGS and apply the same weights to SEAM without fine-tuning. On TGS, we remove padding from the foreground softmax probabilities, resize them to the original mask size, and threshold at 0.5. On SEAM, we use 101-pixel tiles with a stride of 50, average overlapping predictions uniformly, and threshold at 0.5. We treat mask codes 50, 100, 150, and 200 as salt. The main scores on both datasets use a single input orientation. For each dataset, we pool the pixel counts across the evaluation set and average the IoU for salt and background.

We measure GPU forward throughput with 256 × 256 inputs in FP32 with TF32 disabled. Each trial uses 20 warm-up passes and 100 timed passes. CUDA events time only the forward passes, and we report the median of five trials. The DpSSeg timings in the paper came from a session that included all five models. The `fps` command uses the same timing settings for the original and gated DpSSeg models.
