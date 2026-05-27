# Retinal Layer Segmentation (U-Net)

PyTorch implementation of the U-Net retinal-layer segmentation model used by the DSM pipeline. The model takes a single-channel grayscale OCT B-scan and produces a 6-class semantic segmentation, from which the retinal pigment epithelium (RPE) outer border is post-processed into a one-pixel-wide boundary curve for downstream geometric analysis.

## Architecture

Standard U-Net (Ronneberger et al., 2015):

```
Input  : (B, 1, 512, 512)  grayscale OCT B-scan

Encoder (contracting path)
  DoubleConv(1   → 64)      → (B,  64, 512, 512)
  Down(64       → 128)      → (B, 128, 256, 256)
  Down(128      → 256)      → (B, 256, 128, 128)
  Down(256      → 512)      → (B, 512,  64,  64)
  Down(512      → 1024)     → (B, 1024, 32,  32)   bottleneck

Decoder (expanding path)
  Up(1024 + 512 → 512)      → (B, 512,  64,  64)
  Up(512  + 256 → 256)      → (B, 256, 128, 128)
  Up(256  + 128 → 128)      → (B, 128, 256, 256)
  Up(128  + 64  → 64)       → (B,  64, 512, 512)

Output : Conv(64 → 6)       → (B,   6, 512, 512)   per-class logits
```

≈ 31 M parameters. All convolutions are 3×3 with BatchNorm + ReLU; downsampling is by 2×2 max-pool; upsampling uses transposed convolutions with skip connections from the corresponding encoder stage.

## Datasets used in the manuscript

The model was trained in two stages:

1. **Pre-training: OCTA-500 (OCTA-3M subset)**
   Public retinal OCT/OCTA dataset by Li et al. (*Med Image Anal* 2024).
   Download: [https://ieee-dataport.org/open-access/octa-500](https://ieee-dataport.org/open-access/octa-500).
   Splits are constructed at the volume level (not the B-scan level) to prevent leakage between adjacent slices.

2. **Fine-tuning: SCALE-HM pediatric cohort (private)**
   200 annotated B-scans (160 train / 40 internal validation), one representative B-scan per eye, hand-corrected on top of an OCTSEG initial segmentation. This subset is not publicly redistributable, but the same fine-tuning recipe transfers to any institutional cohort with comparable annotation density.

## Files

| File | Purpose |
|------|---------|
| `model.py` | U-Net implementation |
| `dataset.py` | Dataset / DataLoader; expects `images/` + `masks/` per source |
| `config.py` | Hyperparameters, paths, and dataset list |
| `train.py` | Training entry point (single-GPU or DDP via `torchrun`) |
| `inference.py` | Run a trained checkpoint on a single image or a directory |
| `utils.py` | Combined CE + Dice loss, IoU/Dice metrics, visualization helpers |
| `add_noise.py` | Optional noise-injection utility (not used in main training) |
| `requirements.txt` | Segmentation-specific Python deps |

## Setup

```bash
cd segmentation
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10–3.13 and PyTorch ≥ 2.6 (single NVIDIA RTX 4090).

## Data layout

`dataset.py` expects each data source to be organized as:

```
DATA_ROOT/
├── <source-name-1>/
│   ├── images/
│   │   ├── 0001.png
│   │   ├── 0002.png
│   │   └── ...
│   └── masks/
│       ├── 0001.png    (8-bit indexed mask with class labels 0..K-1)
│       ├── 0002.png
│       └── ...
└── <source-name-2>/
    ├── images/
    └── masks/
```

For OCTA-500 pre-training, list the OCTA-3M source name in `config.py`'s `DATASETS` and point `DATA_ROOT` at your local OCTA-500 root after downloading and unpacking.

## Training

Edit `config.py`:

```python
DATA_ROOT     = "/path/to/OCTA-500"  # or pediatric dataset root
DATASETS      = ["OCTA-3M"]          # which subfolders to include
BATCH_SIZE    = 8
LEARNING_RATE = 1e-4
NUM_EPOCHS    = 100                  # early stopping caps this in practice
```

Run training:

```bash
python train.py
```

Distributed (2 GPUs):

```bash
torchrun --nproc_per_node=2 train.py
```

Outputs written during training:

- `checkpoints/best_model.pth` — lowest validation-loss checkpoint
- `checkpoints/final_model.pth` — model at the last epoch
- `logs/training_curves.png` — loss/IoU/Dice over epochs
- `logs/val_vis_epoch_N.png` — periodic validation-set sanity-check images

### Default training recipe (matches the manuscript)

| Knob | Value |
|------|-------|
| Loss | 0.5 × CrossEntropy + 0.5 × Dice |
| Optimizer | Adam |
| Initial LR | 1 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁵ |
| Batch size | 8 |
| LR schedule | `ReduceLROnPlateau`, patience 5, factor 0.5 |
| Early stopping | Patience 15 (max 100 epochs) |
| Augmentation | **None** (rotation/flip would break OCT anatomical orientation) |
| Train/val/test split | 7 : 1 : 2 at the volume level; seed 42 |

A single train/validation/test partition was used rather than k-fold cross-validation; the OCTA-500 held-out test split and the pediatric held-out test subset together provide the out-of-sample performance estimates reported in the manuscript.

## Inference

Single image:

```bash
python inference.py --mode single \
    --input  /path/to/scan.png \
    --model  checkpoints/best_model.pth \
    --threshold 0.5
```

Directory of scans:

```bash
python inference.py --mode batch \
    --input  /path/to/scan_dir \
    --output predictions/
```

Inference flags:

- `--mode {single,batch}` — single image vs directory
- `--model PATH` — checkpoint path (default `checkpoints/best_model.pth`)
- `--threshold T` — sigmoid threshold for binary mask, 0–1 (default 0.5)
- `--no-vis` — skip the side-by-side visualization PNG in batch mode

Outputs per image:

- `*_mask.png` — binarized mask
- `*_vis.png` — 3-panel side-by-side (input, probability, mask)
- `*_overlay.png` — input with mask overlay

## Evaluation metrics

During training the following are tracked on the validation set every epoch:

- Combined loss (CE + Dice)
- IoU (intersection over union)
- Dice coefficient
- Precision / Recall

Final test-set metrics in the manuscript were computed with the scripts in `../analysis/`, particularly `evaluate_segmentation.py` (pediatric test subset) and `eval_bm_mae_octa500.py` (OCTA-500 held-out split, RPE outer border MAE).

## Reproducibility notes

- The split is randomized with `seed=42` (set in `config.py`). Re-running with the same seed should reproduce the exact same train/val/test partition.
- The U-Net uses no test-time augmentation or ensembling; inference on a fixed input returns the same output to machine precision.
- The OCTA-500 pre-training checkpoint and the fine-tuned pediatric checkpoint together are required to reproduce the manuscript's geometric-pipeline numbers. The pre-training checkpoint can be reproduced from public data; the fine-tuning step depends on private annotations.

## Citation

If you use this segmentation code, please cite the manuscript (see the root `README.md`) and the OCTA-500 dataset:

> Li M, Huang K, Xu Q, et al. OCTA-500: a retinal dataset for optical coherence tomography angiography study. *Med Image Anal.* 2024;93:103092.

> Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. *MICCAI* 2015. LNCS 9351:234–241.

## License

MIT (see root `LICENSE`). The OCTA-500 dataset and the SCALE-HM pediatric cohort are governed by their respective license/data-sharing terms.
