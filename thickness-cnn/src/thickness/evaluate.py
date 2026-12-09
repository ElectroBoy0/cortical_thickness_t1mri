"""Evaluation script: scores held-out subjects, computes statistics, and generates figures."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from thickness.dataset import SliceDataset
from thickness.metrics import (
    binned_thickness_bias,
    bootstrap_paired_difference,
    eroded_mask_metrics,
    subject_metrics,
)
from thickness.models import build_unet
from thickness.utils import load_checkpoint


def predict_subject(model, subject_id: str, cache_dir: Path, k: int, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate full 3D prediction volume for a held-out subject."""
    model.eval()
    subj_dir = cache_dir / subject_id
    mri = np.load(subj_dir / "mri.npy")        # [S, H, W]
    target = np.load(subj_dir / "target.npy")  # [S, H, W]
    mask = np.load(subj_dir / "mask.npy")      # [S, H, W]

    n_slices, h, w = mri.shape
    pred_vol = np.zeros((n_slices, h, w), dtype=np.float32)

    with torch.no_grad():
        for z in range(n_slices):
            # Only predict if there are candidate mask voxels or compute full volume
            idx = np.clip(np.arange(z - k, z + k + 1), 0, n_slices - 1)
            x = torch.from_numpy(mri[idx].astype(np.float32)).unsqueeze(0).to(device)
            out = model(x)
            pred_vol[z] = out.squeeze().cpu().numpy()

    return pred_vol, target.astype(np.float32), mask.astype(np.uint8)


def evaluate_all(runs_dir: Path, splits_file: Path, cache_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(splits_file, "r") as f:
        splits = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Discover all models and runs
    records = []
    models_evaluated = ["baseline", "k0", "k1", "k2"]
    
    # Store predictions per subject per model for paired comparison
    subject_preds = {}

    for fold_idx in range(3):
        fold_key = f"fold_{fold_idx}"
        test_subjs = splits[fold_key]["test"]
        train_subjs = splits[fold_key]["train"]

        # 1. Baseline: Mean thickness of training set
        train_ds = SliceDataset(train_subjs, cache_dir=cache_dir, k=0, train=False)
        train_mean = train_ds.get_mean_thickness()

        for s in test_subjs:
            s_dir = cache_dir / s
            tgt = np.load(s_dir / "target.npy").astype(np.float32)
            msk = np.load(s_dir / "mask.npy").astype(np.uint8)
            pred_base = np.full_like(tgt, fill_value=train_mean)

            m = subject_metrics(pred_base, tgt, msk)
            er_m = eroded_mask_metrics(pred_base, tgt, msk)

            records.append({
                "subject_id": s,
                "fold": fold_idx,
                "model": "baseline",
                "k": -1,
                "seed": 0,
                "mae": m["mae"],
                "rmse": m["rmse"],
                "pearson": m["pearson"],
                "bias": m["bias"],
                "eroded_mae": er_m["mae"],
                "n_voxels": m["n_voxels"]
            })

        # 2. CNN models (k=0 for 2D, k=1 for 2.5D-3, k=2 for 2.5D-5)
        for k in [0, 1, 2]:
            run_name = f"k{k}_fold{fold_idx}_seed0"
            run_path = runs_dir / run_name
            best_pt = run_path / "best.pt"
            if not best_pt.exists():
                print(f"Notice: {run_name} checkpoint not found. Skipping.")
                continue

            # Load model
            model = build_unet(k=k, base=16, bias_init=2.5).to(device)
            load_checkpoint(best_pt, model)
            pred_save_dir = run_path / "test_preds"
            pred_save_dir.mkdir(parents=True, exist_ok=True)

            model_label = "2D" if k == 0 else f"2.5D-{2*k+1}"

            for s in tqdm(test_subjs, desc=f"Evaluating {run_name}"):
                pred, tgt, msk = predict_subject(model, s, cache_dir, k, device)
                np.save(pred_save_dir / f"{s}.npy", pred.astype(np.float16))

                m = subject_metrics(pred, tgt, msk)
                er_m = eroded_mask_metrics(pred, tgt, msk)

                records.append({
                    "subject_id": s,
                    "fold": fold_idx,
                    "model": model_label,
                    "k": k,
                    "seed": 0,
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "pearson": m["pearson"],
                    "bias": m["bias"],
                    "eroded_mae": er_m["mae"],
                    "n_voxels": m["n_voxels"]
                })

    df = pd.DataFrame(records)
    metrics_path = out_dir / "metrics.csv"
    df.to_csv(metrics_path, index=False)
    print(f"\nSaved metrics to {metrics_path}")

    # Summary table per model
    if not df.empty:
        summary = df.groupby("model")[["mae", "rmse", "pearson", "bias", "eroded_mae"]].agg(["mean", "std"])
        summary_path = out_dir / "summary_table.csv"
        summary.to_csv(summary_path)
        print("\n=== Model Performance Summary (Per-Subject Mean ± Std) ===")
        print(summary)

        # Statistical comparison: 2.5D-5 vs 2D
        df_2d = df[df["model"] == "2D"].sort_values("subject_id")
        df_25d = df[df["model"] == "2.5D-5"].sort_values("subject_id")
        common_subjs = sorted(list(set(df_2d["subject_id"]).intersection(set(df_25d["subject_id"]))))

        if len(common_subjs) >= 5:
            maes_2d = df_2d.set_index("subject_id").loc[common_subjs]["mae"].values
            maes_25d = df_25d.set_index("subject_id").loc[common_subjs]["mae"].values

            boot_res = bootstrap_paired_difference(maes_25d, maes_2d, n_resamples=10000)
            print("\n=== Paired Comparison: 2.5D-5 vs 2D ===")
            print(f"Subjects evaluated: {boot_res['n_subjects']}")
            print(f"Mean difference (2.5D - 2D): {boot_res['mean_difference']:.4f} mm")
            print(f"95% Bootstrap CI: [{boot_res['ci_low']:.4f}, {boot_res['ci_high']:.4f}] mm")
            print(f"Subjects improved: {boot_res['n_improved']} / {boot_res['n_subjects']} ({boot_res['pct_improved']}%)")
            print(f"Wilcoxon signed-rank p-value: {boot_res['wilcoxon_p']:.4e}")

            with open(out_dir / "statistical_test.json", "w") as f:
                json.dump(boot_res, f, indent=2)

            # Generate Paired Slope Plot (Figure 2)
            plt.figure(figsize=(7, 6))
            for i in range(len(common_subjs)):
                plt.plot([0, 1], [maes_2d[i], maes_25d[i]], color="gray", alpha=0.6, linewidth=1)
                plt.scatter([0, 1], [maes_2d[i], maes_25d[i]], color=["#1f77b4", "#2ca02c"], s=20)
            plt.plot([0, 1], [np.mean(maes_2d), np.mean(maes_25d)], color="black", linewidth=3, marker="o", markersize=8, label="Mean")
            plt.xticks([0, 1], ["2D U-Net", "2.5D-5 U-Net"], fontsize=12)
            plt.ylabel("Held-Out Subject MAE (mm)", fontsize=12)
            plt.title(f"Paired Per-Subject MAE (n={len(common_subjs)})\n95% CI: [{boot_res['ci_low']:.3f}, {boot_res['ci_high']:.3f}] mm", fontsize=12)
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_dir / "paired_mae_slope.png", dpi=150)
            plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate Cortical Thickness models.")
    parser.add_argument("--runs_dir", type=str, default="runs", help="Runs directory")
    parser.add_argument("--splits_file", type=str, default="data/splits/folds.json", help="Splits JSON path")
    parser.add_argument("--cache_dir", type=str, default="data/cache", help="Cache directory")
    parser.add_argument("--out", type=str, default="outputs/evaluation", help="Output directory")
    args = parser.parse_args()

    evaluate_all(
        runs_dir=Path(args.runs_dir),
        splits_file=Path(args.splits_file),
        cache_dir=Path(args.cache_dir),
        out_dir=Path(args.out)
    )


if __name__ == "__main__":
    main()

