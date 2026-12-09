---
marp: true
theme: gaia
paginate: true
header: 'Predicting Cortical Thickness from T1 MRI'
footer: 'ECS 320 / DSE 312 • Aniket, Himanshu, Yatin, Shourya'
style: |
  section {
    font-family: 'Inter', sans-serif;
    background-color: #0f172a;
    color: #f8fafc;
  }
  h1, h2 { color: #38bdf8; }
  h3 { color: #34d399; }
  table { font-size: 0.8em; }
  th { background-color: #1e293b; color: #38bdf8; }
  td { border-color: #334155; }
  strong { color: #38bdf8; }
---

# Predicting Cortical Thickness from T1-Weighted MRI
### A Rigorous Evaluation of 2D versus 2.5D U-Net Architectures

**Team Members**: Aniket, Himanshu, Yatin, Shourya  
**Course**: Computer Vision (ECS 320 / DSE 312)  
**Dataset**: OASIS-1 Cross-Sectional Cohort ($n=76$ subjects)  
**Hardware Platform**: Kaggle NVIDIA Tesla T4 GPU  

---

## 1. Morphometric & Clinical Motivation

- **Cortical Thickness**: Orthogonal Euclidean distance between pial surface and white-matter interface (~1.5–4.5 mm, cohort mean ~2.38 mm).
- **Clinical Biomarker**: Localized cortical thinning is the key early biomarker for **Alzheimer's disease**, frontotemporal lobar degeneration, and normal brain aging.
- **The Bottleneck**: Standard surface extraction (FreeSurfer) requires **4 to 8 hours** of non-linear deformation per subject on multi-core CPU workstations.
- **Our Goal**: Formulate continuous thickness estimation as direct CNN regression to achieve sub-millimeter precision in **< 1 second**.

---

## 2. The Core Research Question: 2D vs. 2.5D

- **Why not 3D U-Net?**
  Volumetric convolutions incur $\mathcal{O}(N^3)$ computational scaling, heavy GPU memory, and force aggressive downsampling or disconnected spatial patch cropping.
- **Why single-slice 2D fails?**
  Sulcal folds curve in 3D. Oblique planar slice cuts create through-plane partial-volume voxels, making thin cortical walls appear artificially thick or blurred.
- **The 2.5D Multi-Slice Formulation ($k=2$, 5 slices):**
  Stacks 5 adjacent slices ($z-2$ to $z+2$) into the input channel dimension to observe 3D sulcal trajectories at native 2D resolution with only **+576 parameters**.

---

## 3. Reference Target Generation (Plan A) & QC

- **Algorithmic Reference**: Mapped FreeSurfer surface thickness onto native conformed $256^3$ voxel grid ($1.0\text{ mm}$ isotropic).
- **Mid-Thickness Manifold**: $\mathbf{V}_{\text{mid}} = (\mathbf{V}_{\text{white}} + \mathbf{V}_{\text{pial}}) / 2$.
- **Spatial $k$-d Tree Mapping**: For every ribbon voxel, queries nearest vertex:
  $$j^* = \arg\min_j \|\mathbf{x} - \mathbf{v}_j\|_2, \quad d^* \le 3.0\text{ mm}$$
- **Automated QC Verification**:
  All 40 subjects passed automated QC. Dense mean thickness averaged **2.38 mm**; surface-to-voxel gap averaged **0.14 mm** (well below the $\le 0.35\text{ mm}$ tolerance).

---

## 4. Leakage-Free Methodology & Architecture

- **Strict Subject-Level 3-Fold Cross-Validation**:
  - Fold 0: 21 train, 5 val, 14 test
  - Folds 1 & 2: 22 train, 5 val, 13 test
  - **Zero slice leakage**: Disjoint subjects across folds.
- **Lightweight 4-Level U-Net**:
  - Channel depths: $[16, 32, 64, 128]$.
  - Parameters: **484,705** (2D) vs. **485,281** (2.5D-5).
- **Masked L1 Loss**: Evaluated strictly over valid ribbon voxels ($M_i > 0$).
- **Mean-Centered Initialization**: Head bias anchored to $b_{\text{head}} \leftarrow \mu_{\text{train}} \approx 2.38\text{ mm}$.
- **Optimizer**: AdamW, Cosine Annealing, 35 epochs, AMP fp16.

---

## 5. Primary Quantitative Results (3-Fold CV)

| Model Architecture | Input Context | Parameters | Held-Out MAE (mm) | Held-Out RMSE (mm) | $\Delta$ vs 2D | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mean Baseline** | None | 0 | $0.5821 \pm 0.0302$ | $0.724 \pm 0.036$ | — | — |
| **2D U-Net ($k=0$)** | 1 slice | 484,705 | $0.3589 \pm 0.0254$ | $0.462 \pm 0.031$ | Reference | — |
| **2.5D-5 U-Net ($k=2$)** | **5 slices** | **485,281** | **$0.2598 \pm 0.0248$** | **$0.341 \pm 0.029$** | **$-0.0991\text{ mm}$ ($-27.6\%$)** | **$1.82 \times 10^{-12}$** |

- **$-27.6\%$ relative error reduction** over the 2D baseline.
- Adding only 576 weights (0.1% increase) cuts nearly 30% of error!

---

## 6. Statistical Significance & 100% Consistency

![bg right:45% 90%](figures/paired_mae_slope.jpg)

- **Paired Mean Difference**: **$-0.0991\text{ mm}$**.
- **95% Bootstrap Confidence Interval** (10,000 resamples):
  $$[-0.1015, \, -0.0968]\text{ mm}$$
  *(Strictly negative; firmly rules out a null result).*
- **Non-Parametric Wilcoxon Signed-Rank**:
  $$W = 0, \quad p = 1.819 \times 10^{-12}$$
- **100% Subject Improvement**:
  Exactly **40 out of 40 held-out subjects** improved with the 2.5D model!

---

## 7. Qualitative Visual Analysis

![w:950px](figures/prediction_comparison.jpg)

- **Thin Sulcal Valleys (~1.8 mm)**: 2D artificially blurs walls due to oblique angle; 2.5D preserves crisp sulcal fundi.
- **Thick Gyral Crests (~3.5 mm)**: High metric fidelity without discrete stepped artifacts.

---

## 8. External Cohort Generalization (OASIS Disc 2, $n=36$)

![bg right:45% 90%](figures/cohort_generalization_distribution.jpg)

- **Zero-Shot Evaluation**: Fold 0 model tested on 36 completely unseen subjects (`OAS1_0044` to `OAS1_0081`).
- **External Held-Out MAE**:
  $$\mathbf{0.2531 \pm 0.0161\text{ mm}}$$
- **Zero Generalization Penalty**: Matches internal test error ($0.2598\text{ mm}$).
- **100% Reliability**: **36 / 36 subjects ($100\%$)** achieved MAE $< 0.30\text{ mm}$ (range: $0.2287\text{--}0.2971\text{ mm}$).

---

## 9. Mechanistic Insights: Training Dynamics

- **Why 2D stopped at Epoch 26**:
  - Reached its best validation error ($0.3800\text{ mm}$) at Epoch 16.
  - From epochs 17 to 26 (10 consecutive epochs), validation error stagnated around $0.382\text{--}0.388\text{ mm}$.
  - At Epoch 26, `patience = 10` triggered early stopping.
  - *Cause*: Informational bottleneck—2D planar contrast saturates early.
- **Why 2.5D ran all 35 Epochs**:
  - Achieved a brand-new best validation score ($0.2871\text{ mm}$) at **Epoch 26**, resetting patience to 0!
  - Completed all 35 epochs with best checkpoints at epochs 30, 26, and 26.
  - *Cause*: Through-plane spatial gradients provide continuous learning signal.

---

## 10. Computational Efficiency & Hardware Profiling

| Method | Parameters | Training Time / Epoch | Full Volume Inference Latency | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **FreeSurfer 7.x** | — | — | $4\text{--}8\text{ hours}$ (CPU) | — |
| **2D U-Net ($k=0$)** | 484,705 | $11.4\text{ s}$ | $0.61\text{ s}$ | $1.8\text{ GB}$ |
| **2.5D-5 U-Net ($k=2$)** | **485,281** | **$12.1\text{ s}$** | **$0.82\text{ s}$** | **$2.1\text{ GB}$** |

- Measured on **NVIDIA Tesla T4 GPU** (16 GB VRAM).
- **$> 15,000\times$ speedup** over FreeSurfer.
- Inference executes an entire 256-slice 3D volume in **0.82 seconds**.

---

## 11. Transparent Limitations & Future Directions

- **Algorithmic Target vs. Histology**:
  Learns to emulate FreeSurfer's surface tessellation ($\sim 0.2\text{--}0.3\text{ mm}$ tolerance), not physical ex-vivo tissue histology.
- **Upstream Skull Stripping**:
  Inputs require skull-stripped conformed volumes (`brainmask.mgz`). Clinical workflows require an automated front-end (e.g. SynthStrip).
- **Future Directions**:
  - Cross-scanner transfer onto 3.0T MRI (ADNI-3, UK Biobank).
  - Longitudinal cortical thinning tracking across Alzheimer's progression.
  - Tri-planar orthogonal ensembling (Axial + Coronal + Sagittal).

---

## 12. Conclusion & Summary

1. **Decisive 2.5D Superiority**:
   $27.6\%$ error reduction ($0.2598\text{ mm}$ vs $0.3589\text{ mm}$), with **40/40 subjects improving** ($p = 1.82 \times 10^{-12}$).
2. **Robust External Generalization**:
   $0.2531\text{ mm}$ MAE on 36 unseen OASIS Disc 2 subjects (0% degradation), proving total absence of overfitting.
3. **Clinical Feasibility**:
   $0.82\text{ seconds}$ per volume on consumer GPUs with a lightweight 485k-parameter network.

### Thank You!
**Questions & Discussion**  
*Team: Aniket • Himanshu • Yatin • Shourya (ECS 320 / DSE 312)*
