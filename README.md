# Cortical Thickness Prediction from T1 MRI (2D vs. 2.5D U-Net)

**Course:** Computer Vision (`ECS 320 / DSE 312`)  
**Team Members:** Aniket, Himanshu, Yatin, Shourya

This project formulates cortical thickness estimation from structural T1-weighted MRI as direct voxel-wise continuous regression using a compact 4-level U-Net (~483k–485k parameters), evaluating whether feeding contiguous 2.5D multi-slice context ($k = 2$, 5 axial slices) outperforms a single-slice 2D baseline ($k = 0$) against FreeSurfer surface-to-voxel reference targets (**Plan A**).

---

## Key Results

| Cohort | Dataset | Sample Size | Model | Held-Out MAE (mm) | Held-Out RMSE (mm) |
| :--- | :--- | :---: | :--- | :---: | :---: |
| Internal 3-Fold CV | OASIS-1 Disc 1 | $n = 40$ | Mean Baseline | $0.5821 \pm 0.0302$ | $0.724 \pm 0.036$ |
| Internal 3-Fold CV | OASIS-1 Disc 1 | $n = 40$ | 2D U-Net ($k=0$) | $0.3589 \pm 0.0254$ | $0.462 \pm 0.031$ |
| Internal 3-Fold CV | OASIS-1 Disc 1 | $n = 40$ | **2.5D-5 U-Net ($k=2$)** | **$0.2598 \pm 0.0248$** | **$0.341 \pm 0.029$** |
| External Zero-Shot | OASIS-1 Disc 2 | $n = 36$ | **2.5D-5 U-Net (Fold 0)** | **$0.2531 \pm 0.0161$** | — |

- **$-27.6\%$ relative error reduction** over the 2D U-Net ($-0.0991\text{ mm}$), adding only $576$ input-layer weights.
- **40 / 40 (100%)** held-out internal subjects improved; 95% bootstrap CI $[-0.1015, -0.0968]\text{ mm}$, Wilcoxon $p = 1.819 \times 10^{-12}$.
- **36 / 36 (100%)** external Disc 2 subjects achieved $\text{MAE} < 0.30\text{ mm}$ (range $0.2287\text{--}0.2971\text{ mm}$).

---

## Setup & Usage

See [`thickness-cnn/README.md`](thickness-cnn/README.md) for full CLI commands to build voxel-wise targets, generate leak-free subject splits, run `pytest`, train 2D/2.5D U-Nets, and evaluate held-out folds.
