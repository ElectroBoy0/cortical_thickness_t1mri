# Cortical Thickness from T1 MRI: 2D vs 2.5D CNN

This repository implements the complete pipeline and experiments specified in the **Cortical Thickness from T1 MRI Implementation Plan and Blueprint**:
- **Research Question**: Does feeding neighboring slices (2.5D context) beat a single slice (2D) for cortical thickness prediction from T1 MRI?
- **Dataset**: OASIS-1 subjects processed with FreeSurfer (Plan A).
- **Core Models**:
  - Baseline: Training-set mean thickness constant.
  - 2D U-Net ($k=0$, 1 input slice).
  - 2.5D-3 U-Net ($k=1$, 3 input slices).
  - 2.5D-5 U-Net ($k=2$, 5 input slices).
- **Validation**: 3-fold subject-level cross-validation (40 subjects, strictly leak-free).

---

## Directory Structure

```text
thickness-cnn/
├── configs/
│   └── base.yaml              # Hyperparameters (lr, batch size, aug, etc.)
├── src/thickness/
│   ├── targets_freesurfer.py  # Plan A: surface-to-voxel KDTree target mapping
│   ├── build_cache.py         # Cache generation (.npy) and 4-panel QC figures
│   ├── splits.py              # 3-fold subject-level splits generator
│   ├── dataset.py             # SliceDataset with 2.5D edge-clipping & slice rule
│   ├── models.py              # 4-level U-Net with baseline bias init
│   ├── losses.py              # Masked L1 loss on valid cortical ribbon
│   ├── metrics.py             # Per-subject MAE, RMSE, Pearson r, bootstrap CI
│   ├── train.py               # CLI training script (AMP fp16, cosine decay, early stop)
│   ├── evaluate.py            # Held-out evaluation, statistical tests & figures
│   └── utils.py               # Seeding, checkpointing, and GPU logging
├── tests/
│   └── test_pipeline.py       # Full Section 11 testing checklist
├── notebooks/
│   └── run_kaggle.ipynb       # End-to-end self-contained Kaggle notebook
└── requirements.txt
```

---

## Quickstart Commands

### 1. Build Preprocessed Cache & QC (Gate 1)
```bash
# First test on 5 QC subjects:
python -m thickness.build_cache --data_dir "disc1 2" --out_dir data/cache --qc_dir qc --limit 5

# Build full cache for all subjects:
python -m thickness.build_cache --data_dir "disc1 2" --out_dir data/cache --qc_dir qc
```

### 2. Generate 3-Fold Splits
```bash
python -m thickness.splits --cache_dir data/cache --out_file data/splits/folds.json --folds 3 --seed 42
```

### 3. Run Unit Tests
```bash
pytest tests/
```

### 4. Train Models
```bash
# 2D U-Net (k=0) across 3 folds
python -m thickness.train --config configs/base.yaml --k 0 --fold 0 --seed 0
python -m thickness.train --config configs/base.yaml --k 0 --fold 1 --seed 0
python -m thickness.train --config configs/base.yaml --k 0 --fold 2 --seed 0

# 2.5D-5 U-Net (k=2) across 3 folds
python -m thickness.train --config configs/base.yaml --k 2 --fold 0 --seed 0
python -m thickness.train --config configs/base.yaml --k 2 --fold 1 --seed 0
python -m thickness.train --config configs/base.yaml --k 2 --fold 2 --seed 0
```

### 5. Evaluate Held-Out Folds & Generate Report Figures
```bash
python -m thickness.evaluate --runs_dir runs/ --splits_file data/splits/folds.json --cache_dir data/cache --out outputs/evaluation
```

