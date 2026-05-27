# Automatic Dome-shaped Macula Detection

Interpretable automated pipeline for detection and measurement of dome-shaped macula (DSM) from radial optical coherence tomography (OCT) scans in pediatric high myopia.

This repository accompanies the manuscript:

> *Interpretable Automated Measurement of Dome-Shaped Macula in Pediatric High Myopia* (under review, *Ophthalmology Retina*).

## Overview

The pipeline takes a 12-meridian radial OCT acquisition (Topcon DRI OCT Triton, swept-source) and outputs:

- An eye-level DSM detection (positive / negative at a 50 μm dome-height threshold)
- Continuous morphological features per eye: maximum dome height, maximum projected base width, steepness index, and DSM orientation
- Per-scan visualizations with the segmented retinal pigment epithelium (RPE) outer border, tangent-line baseline, contact points, dome apex, and perpendicular dome-height line overlaid on the source B-scan

The two-stage design is:

1. **Segmentation** — a U-Net pre-trained on the public OCTA-500 dataset (OCTA-3M subset) and fine-tuned on annotated pediatric OCT B-scans extracts the RPE outer border.
2. **Geometric analysis** — a deterministic rule-based module fits a tangent-line baseline, identifies the dome apex, and computes per-scan dome height; eye-level features are aggregated across the 12 meridians.

The geometric analysis is fully deterministic: the same input B-scan returns the same numeric output to machine precision, with no test-time augmentation, ensembling, or stochastic component.

## Repository layout

```
code_release/
├── pipeline/
│   ├── extract_essential.py          OCT/fundus/contour extraction from .fda files
│   ├── dsm_detection.py              Single-eye DSM detection + per-scan analysis
│   └── dsm_batch_detection.py        Batch detection over a directory of eyes
├── segmentation/
│   ├── model.py                      U-Net implementation
│   ├── dataset.py                    Dataset / DataLoader for OCT B-scans
│   ├── config.py                     Hyperparameters / paths
│   ├── train.py                      Training entry point
│   ├── inference.py                  Run a trained checkpoint on a folder of scans
│   ├── utils.py                      Loss, metrics, helpers
│   ├── add_noise.py                  Optional noise-injection utility
│   ├── requirements.txt              Segmentation-specific dependencies
│   └── README.md                     Detailed training/inference instructions
├── analysis/
│   ├── evaluate_segmentation.py      RPE outer-border MAE on a held-out set
│   ├── eval_bm_mae_octa500.py        Evaluate segmentation on the OCTA-500 split
│   ├── compute_all_metrics.py        Aggregate detection, agreement, and morphology metrics
│   ├── bland_altman.py               Bland-Altman + proportional-bias analysis
│   └── dsm_clinical_analysis.py      Descriptive and exploratory clinical analyses
├── requirements.txt
├── LICENSE
└── README.md                         (this file)
```

## Installation

```bash
git clone https://github.com/MaybeRichard/Automatic-Dome-shaped-Macula-Detection.git
cd Automatic-Dome-shaped-Macula-Detection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -r segmentation/requirements.txt
```

Tested with Python 3.10–3.13, PyTorch 2.6+, on Ubuntu 22.04 with a single NVIDIA GeForce RTX 4090 GPU.

> **PyTorch compatibility note.** When loading checkpoints saved with PyTorch < 2.6, pass `weights_only=False` to `torch.load`. Recent versions of `inference.py` already handle this.

## Data

### Public data (used for segmentation pre-training)

The segmentation model was pre-trained on the publicly available [OCTA-500 dataset](https://ieee-dataport.org/open-access/octa-500) — specifically the OCTA-3M subset — published by Li et al. (*Med Image Anal* 2024).

Download instructions and pre-processing scripts are in `segmentation/README.md`.

### Private data (not redistributable)

The pediatric high-myopia OCT data analyzed in the manuscript were collected as part of the **Shanghai Child and Adolescent Large-scale Eye Study High Myopia (SCALE-HM)** cohort and are governed by institutional data-sharing agreements that do not allow public redistribution. Researchers interested in collaborating on extensions or external validation are welcome to contact the corresponding author (see manuscript) to discuss data-access procedures.

A trained segmentation checkpoint and the geometric analysis pipeline can still be applied to arbitrary radial OCT data acquired with comparable scan protocols, even without access to our private cohort.

## Quick start

### 1. Extract images and metadata from a Topcon `.fda` file

```bash
python pipeline/extract_essential.py --input 0.fda --output extracted/
# add --extract_strips to also write fundus strips,
# --create_comparisons to write B-scan / strip comparison overlays.
```

### 2. Detect DSM on a single eye

```bash
python pipeline/dsm_detection.py \
    --input  extracted/<patient_eye_date_protocol> \
    --save-vis
```

Outputs:

- `dsm_v5_results.json` — per-scan and eye-level metrics
- A `dsm_analysis/` subfolder containing per-scan visualization PNGs

### 3. Batch detection over a cohort

```bash
python pipeline/dsm_batch_detection.py \
    --input  /path/to/extracted_root \
    --output dsm_results.csv
```

### 4. Train the segmentation model

See `segmentation/README.md` for OCTA-500 download instructions and the full training command. In short:

```bash
cd segmentation
python train.py --config config.py
```

### 5. Reproduce evaluation metrics

```bash
python analysis/evaluate_segmentation.py
python analysis/eval_bm_mae_octa500.py
python analysis/bland_altman.py
python analysis/compute_all_metrics.py
```

## Reproducibility notes

- Segmentation training uses a single 7:1:2 train/validation/test partition with a fixed random seed (`seed=42`). A single train/validation/test partition was used at each stage rather than k-fold cross-validation.
- The OCTA-500 held-out split and the pediatric held-out test subset together serve as out-of-sample performance estimates.
- The geometric pipeline contains no learned parameters and is therefore exactly reproducible from a fixed input scan.

## Citation

If you use this code, please cite:

```bibtex
@article{DSMpipeline2026,
  author  = {[Authors]},
  title   = {Interpretable Automated Measurement of Dome-Shaped Macula in Pediatric High Myopia},
  journal = {Ophthalmology Retina},
  year    = {2026},
  note    = {Manuscript under review.}
}
```

The OCTA-500 pre-training data should be cited as:

> Li M, Huang K, Xu Q, et al. OCTA-500: a retinal dataset for optical coherence tomography angiography study. *Med Image Anal.* 2024;93:103092.

## License

This code is released under the [MIT License](LICENSE). The manuscript's underlying pediatric cohort data are *not* covered by this license and are governed by separate institutional data-sharing agreements as described above.

## Contact

For questions about the code or to discuss collaboration on data access, please open an issue on this repository or contact the corresponding author of the manuscript (see manuscript title page).
