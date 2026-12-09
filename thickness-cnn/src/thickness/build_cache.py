"""Build per-subject .npy cache and QC overlay figures."""
import argparse
import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

from thickness.targets_freesurfer import build_subject_target_plan_a


def get_axial_axis(ref: nib.spatialimages.SpatialImage) -> int:
    """Find the slice axis corresponding to Superior-Inferior (axial)."""
    axcodes = nib.orientations.aff2axcodes(ref.affine)
    for idx, code in enumerate(axcodes):
        if code in ('S', 'I'):
            return idx
    # Default to last axis if ambiguous
    return 2


def process_subject(sd: Path, out_dir: Path, qc_dir: Path, min_slice_pixels: int = 200):
    """Process a single FreeSurfer subject, save cached .npy arrays and QC figures."""
    sd = Path(sd)
    subj_id = sd.name

    target, mask, ref, stats = build_subject_target_plan_a(sd)

    # FreeSurfer brainmask.mgz as input
    mri = ref.get_fdata().astype(np.float32)

    # Z-score normalize inside brain (mri > 0), set outside to 0
    brain_voxels = mri > 0
    if np.any(brain_voxels):
        mean_val = float(mri[brain_voxels].mean())
        std_val = float(mri[brain_voxels].std())
        mri_norm = np.zeros_like(mri, dtype=np.float32)
        mri_norm[brain_voxels] = (mri[brain_voxels] - mean_val) / max(std_val, 1e-6)
    else:
        mri_norm = mri

    # Move axial axis to front -> [S, H, W]
    ax_idx = get_axial_axis(ref)
    mri_sliced = np.moveaxis(mri_norm, ax_idx, 0)
    target_sliced = np.moveaxis(target, ax_idx, 0)
    mask_sliced = np.moveaxis(mask, ax_idx, 0)

    # Subject output folder
    subj_out = out_dir / subj_id
    subj_out.mkdir(parents=True, exist_ok=True)

    # Save float16 / uint8 npy arrays
    np.save(subj_out / "mri.npy", mri_sliced.astype(np.float16))
    np.save(subj_out / "target.npy", target_sliced.astype(np.float16))
    np.save(subj_out / "mask.npy", mask_sliced.astype(np.uint8))

    # Compute valid slice statistics
    slice_pixel_counts = [int(np.sum(mask_sliced[z] > 0)) for z in range(len(mask_sliced))]
    qualifying_slices = [z for z, count in enumerate(slice_pixel_counts) if count >= min_slice_pixels]

    valid_targets = target_sliced[mask_sliced > 0]
    p5 = float(np.percentile(valid_targets, 5)) if len(valid_targets) > 0 else 0.0
    p95 = float(np.percentile(valid_targets, 95)) if len(valid_targets) > 0 else 0.0

    meta = {
        "subject_id": subj_id,
        "shape": list(mri_sliced.shape),
        "total_slices": len(mri_sliced),
        "qualifying_slices": len(qualifying_slices),
        "valid_voxel_count": stats["valid_voxels"],
        "mean_thickness": stats["dense_mean"],
        "surf_mean_thickness": stats["surf_mean"],
        "gap": stats["gap"],
        "p5_thickness": p5,
        "p95_thickness": p95,
        "axial_axis": ax_idx
    }
    with open(subj_out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # QC Figure (Section 4, Page 9)
    if len(qualifying_slices) >= 3:
        step = len(qualifying_slices) // 4
        chosen_slices = [
            qualifying_slices[step],
            qualifying_slices[2 * step],
            qualifying_slices[3 * step]
        ]
    elif len(qualifying_slices) > 0:
        chosen_slices = qualifying_slices
    else:
        chosen_slices = [len(mri_sliced) // 2]

    fig, axes = plt.subplots(len(chosen_slices), 4, figsize=(16, 4 * len(chosen_slices)))
    if len(chosen_slices) == 1:
        axes = np.expand_dims(axes, 0)

    for r, z in enumerate(chosen_slices):
        img_slice = mri_sliced[z]
        tgt_slice = target_sliced[z]
        msk_slice = mask_sliced[z]

        # Panel 1: MRI
        axes[r, 0].imshow(img_slice, cmap="gray", origin="lower")
        axes[r, 0].set_title(f"Slice {z}: MRI")
        axes[r, 0].axis("off")

        # Panel 2: MRI with mask contour
        axes[r, 1].imshow(img_slice, cmap="gray", origin="lower")
        if np.any(msk_slice > 0):
            axes[r, 1].contour(msk_slice, levels=[0.5], colors="red", linewidths=0.8)
        axes[r, 1].set_title(f"Slice {z}: Mask Contour")
        axes[r, 1].axis("off")

        # Panel 3: Target heat map (0 - 5 mm)
        im = axes[r, 2].imshow(tgt_slice, cmap="turbo", vmin=0, vmax=5, origin="lower")
        axes[r, 2].set_title(f"Slice {z}: Target (0-5 mm)")
        axes[r, 2].axis("off")
        plt.colorbar(im, ax=axes[r, 2], fraction=0.046, pad=0.04)

        # Panel 4: Histogram of valid target values
        slice_vals = tgt_slice[msk_slice > 0]
        if len(slice_vals) > 0:
            axes[r, 3].hist(slice_vals, bins=30, range=(0, 6), color="teal", edgecolor="black")
            axes[r, 3].set_title(f"Slice {z}: Histogram (mean={slice_vals.mean():.2f})")
        else:
            axes[r, 3].text(0.5, 0.5, "No valid voxels", ha="center")
        axes[r, 3].set_xlim(0, 6)

    plt.tight_layout()
    qc_dir.mkdir(parents=True, exist_ok=True)
    qc_fig_path = qc_dir / f"{subj_id}_qc.png"
    plt.savefig(qc_fig_path, dpi=120)
    plt.close()

    # Pass criteria check
    passed_qc = (
        np.isfinite(stats["dense_mean"])
        and (1.5 <= stats["dense_mean"] <= 3.8)
        and stats["valid_voxels"] > 10000
        and stats["gap"] <= 0.35
    )

    summary_entry = {
        "subject_id": subj_id,
        "valid_voxel_count": stats["valid_voxels"],
        "mean_thickness": round(stats["dense_mean"], 3),
        "surf_mean": round(stats["surf_mean"], 3),
        "gap": round(stats["gap"], 3),
        "p5_thickness": round(p5, 3),
        "p95_thickness": round(p95, 3),
        "qualifying_slices": len(qualifying_slices),
        "passed_qc": passed_qc
    }
    return summary_entry


def main():
    parser = argparse.ArgumentParser(description="Build cache and QC for FreeSurfer subjects.")
    parser.add_argument("--data_dir", type=str, default="disc1 2", help="Path to raw OASIS disc1 folder")
    parser.add_argument("--out_dir", type=str, default="data/cache", help="Output cache directory")
    parser.add_argument("--qc_dir", type=str, default="qc", help="Output QC directory")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of subjects (e.g. 5 for Gate 1)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    qc_dir = Path(args.qc_dir)

    subject_dirs = sorted(list(data_dir.glob("OAS1_*_MR1")))
    if args.limit:
        subject_dirs = subject_dirs[:args.limit]

    print(f"Found {len(subject_dirs)} subjects to process in {data_dir}")

    summaries = []
    for sd in tqdm(subject_dirs, desc="Building cache"):
        try:
            entry = process_subject(sd, out_dir, qc_dir)
            summaries.append(entry)
            print(f"[{entry['subject_id']}] valid={entry['valid_voxel_count']} mean={entry['mean_thickness']}mm gap={entry['gap']}mm QC={'PASS' if entry['passed_qc'] else 'FAIL'}")
        except Exception as e:
            print(f"Error processing {sd.name}: {e}")
            summaries.append({
                "subject_id": sd.name,
                "valid_voxel_count": 0,
                "mean_thickness": 0.0,
                "surf_mean": 0.0,
                "gap": 99.0,
                "p5_thickness": 0.0,
                "p95_thickness": 0.0,
                "qualifying_slices": 0,
                "passed_qc": False,
                "error": str(e)
            })

    qc_dir.mkdir(parents=True, exist_ok=True)
    df_summary = pd.DataFrame(summaries)
    df_summary.to_csv(qc_dir / "summary.csv", index=False)
    print(f"\nSaved QC summary to {qc_dir / 'summary.csv'}")
    passed = df_summary["passed_qc"].sum()
    print(f"QC result: {passed} / {len(summaries)} subjects passed QC.")


if __name__ == "__main__":
    main()

