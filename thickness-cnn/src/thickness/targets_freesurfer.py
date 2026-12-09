"""Plan A: FreeSurfer thickness mapped onto conformed MRI grid."""
from pathlib import Path
import nibabel as nib
from nibabel.freesurfer.io import read_geometry, read_morph_data
import numpy as np
from scipy.spatial import cKDTree


def hemi_target(sd: Path, hemi: str, ref: nib.spatialimages.SpatialImage) -> np.ndarray:
    """Build dense cortical thickness map in mm for one hemisphere."""
    sd = Path(sd)
    # ras2vox matrix from conformed volume header
    ras2vox = np.linalg.inv(ref.header.get_vox2ras_tkr())

    # Read white and pial surfaces, and surface thickness measurements
    white, _ = read_geometry(str(sd / "surf" / f"{hemi}.white"))
    pial, _ = read_geometry(str(sd / "surf" / f"{hemi}.pial"))
    thick = read_morph_data(str(sd / "surf" / f"{hemi}.thickness"))

    # Mid-thickness surface (vertex i matches across both files)
    mid = (white + pial) / 2.0
    mid_vox = (ras2vox @ np.c_[mid, np.ones(len(mid))].T).T[:, :3]

    # Cortical ribbon mask
    ribbon_file = sd / "mri" / f"{hemi}.ribbon.mgz"
    if ribbon_file.exists():
        ribbon = nib.load(str(ribbon_file)).get_fdata() > 0
    else:
        # Fallback to combined ribbon (labels 3=lh, 42=rh)
        combined_ribbon = nib.load(str(sd / "mri" / "ribbon.mgz")).get_fdata()
        ribbon = (combined_ribbon == 3) if hemi == "lh" else (combined_ribbon == 42)

    idx = np.argwhere(ribbon)
    if len(idx) == 0:
        return np.zeros(ref.shape, dtype=np.float32)

    # Query nearest mid-thickness vertex with cKDTree
    tree = cKDTree(mid_vox)
    dist, j = tree.query(idx)

    # Valid voxel: within 3 mm of mid-surface and surface thickness > 0 (medial wall is 0)
    ok = (dist <= 3.0) & (thick[j] > 0)
    out = np.zeros(ref.shape, dtype=np.float32)
    out[tuple(idx[ok].T)] = thick[j[ok]]
    return out


def build_subject_target_plan_a(sd: Path):
    """Build full brain target thickness map and mask for Plan A."""
    sd = Path(sd)
    ref_path = sd / "mri" / "brainmask.mgz"
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing brainmask.mgz at {ref_path}")

    ref = nib.load(str(ref_path))

    # Compute left and right hemisphere dense targets
    lh_target = hemi_target(sd, "lh", ref)
    rh_target = hemi_target(sd, "rh", ref)

    # Combine hemispheres (ribbons are disjoint)
    target = np.maximum(lh_target, rh_target)
    mask = (target > 0).astype(np.uint8)

    # FreeSurfer surface mean thickness for sanity check
    lh_surf_thick = read_morph_data(str(sd / "surf" / "lh.thickness"))
    rh_surf_thick = read_morph_data(str(sd / "surf" / "rh.thickness"))
    lh_valid = lh_surf_thick[lh_surf_thick > 0]
    rh_valid = rh_surf_thick[rh_surf_thick > 0]
    surf_mean = float((lh_valid.sum() + rh_valid.sum()) / (len(lh_valid) + len(rh_valid)))
    dense_mean = float(target[mask > 0].mean()) if np.any(mask > 0) else 0.0

    stats = {
        "surf_mean": surf_mean,
        "dense_mean": dense_mean,
        "gap": abs(dense_mean - surf_mean),
        "valid_voxels": int(np.sum(mask > 0))
    }

    return target, mask, ref, stats

