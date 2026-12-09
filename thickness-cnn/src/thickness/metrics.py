"""Evaluation metrics and statistical testing for cortical thickness prediction."""
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wilcoxon


def subject_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    """
    Compute per-subject headline metrics over all valid voxels:
      - mae: Mean Absolute Error in mm
      - rmse: Root Mean Squared Error in mm
      - pearson: Pearson correlation coefficient
      - bias: Mean signed error (pred - target) in mm
    """
    m = mask > 0
    if not np.any(m):
        return {"mae": 0.0, "rmse": 0.0, "pearson": 0.0, "bias": 0.0, "n_voxels": 0}

    p = pred[m].astype(np.float64)
    t = target[m].astype(np.float64)

    diff = p - t
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))

    if np.std(p) > 1e-7 and np.std(t) > 1e-7:
        r = float(np.corrcoef(p, t)[0, 1])
    else:
        r = 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "pearson": r,
        "bias": bias,
        "n_voxels": int(np.sum(m))
    }


def binned_thickness_bias(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, bins=None) -> dict:
    """Compute signed error (pred - target) binned by reference thickness."""
    if bins is None:
        bins = [0.0, 2.0, 3.0, 4.0, 6.0]

    m = mask > 0
    p = pred[m]
    t = target[m]

    result = {}
    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        bin_mask = (t >= low) & (t < high)
        bin_label = f"[{low:.1f}-{high:.1f}mm)"
        if np.any(bin_mask):
            signed_err = float(np.mean(p[bin_mask] - t[bin_mask]))
            mae_bin = float(np.mean(np.abs(p[bin_mask] - t[bin_mask])))
            count = int(np.sum(bin_mask))
        else:
            signed_err, mae_bin, count = 0.0, 0.0, 0
        result[bin_label] = {"signed_error": signed_err, "mae": mae_bin, "count": count}

    return result


def eroded_mask_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    """Recompute metrics on a mask eroded by 1 voxel to test boundary partial-volume effects."""
    # Erode along spatial dimensions for each slice
    eroded = np.zeros_like(mask, dtype=bool)
    for z in range(len(mask)):
        if np.any(mask[z]):
            eroded[z] = ndi.binary_erosion(mask[z] > 0)
    return subject_metrics(pred, target, eroded.astype(np.uint8))


def bootstrap_paired_difference(
    metrics_a: list[float] | np.ndarray,
    metrics_b: list[float] | np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42
) -> dict:
    """
    Bootstrap 95% confidence interval for paired difference (A - B) across held-out subjects.
    For example, (MAE_2.5D - MAE_2D).
    Negative difference means Model A improved over Model B.
    """
    a = np.asarray(metrics_a, dtype=np.float64)
    b = np.asarray(metrics_b, dtype=np.float64)
    assert len(a) == len(b), "Must have paired measurements per subject"
    n = len(a)

    diffs = a - b
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    boot_means = np.zeros(n_resamples)
    for i in range(n_resamples):
        sample_indices = rng.integers(0, n, size=n)
        boot_means[i] = np.mean(diffs[sample_indices])

    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    n_improved = int(np.sum(diffs < 0))  # strictly lower error

    # Wilcoxon signed-rank test
    try:
        w_stat, p_val = wilcoxon(a, b)
        p_val = float(p_val)
    except Exception:
        p_val = 1.0

    includes_zero = (ci_low <= 0.0 <= ci_high)

    return {
        "n_subjects": n,
        "mean_difference": mean_diff,
        "ci_95": (ci_low, ci_high),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_improved": n_improved,
        "pct_improved": round(100.0 * n_improved / n, 1),
        "wilcoxon_p": p_val,
        "statistically_significant": not includes_zero
    }

