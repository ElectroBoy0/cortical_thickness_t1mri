"""Subject-level cross-validation splits generation."""
import argparse
import json
from pathlib import Path
import numpy as np


def make_subject_splits(subject_ids: list[str], n_folds: int = 3, n_val: int = 5, seed: int = 42) -> dict:
    """
    Generate n-fold subject-level cross-validation splits.
    Guarantees:
    1. No subject appears in more than one of train, validation, and test within any fold.
    2. Across all folds, every subject appears in the test set exactly once.
    """
    rng = np.random.default_rng(seed)
    subjects = sorted(list(set(subject_ids)))
    shuffled = rng.permutation(subjects).tolist()

    # Split into n_folds roughly equal test chunks
    test_folds = [list(c) for c in np.array_split(shuffled, n_folds)]

    splits = {}
    for fold_idx in range(n_folds):
        test_subjs = test_folds[fold_idx]
        train_val_pool = [s for s in shuffled if s not in test_subjs]

        # Deterministically select validation subjects from the pool for this fold
        val_rng = np.random.default_rng(seed + fold_idx + 100)
        shuffled_pool = val_rng.permutation(train_val_pool).tolist()
        val_subjs = shuffled_pool[:n_val]
        train_subjs = shuffled_pool[n_val:]

        splits[f"fold_{fold_idx}"] = {
            "train": sorted(train_subjs),
            "val": sorted(val_subjs),
            "test": sorted(test_subjs)
        }

    return splits


def main():
    parser = argparse.ArgumentParser(description="Create subject-level folds.json.")
    parser.add_argument("--cache_dir", type=str, default="data/cache", help="Path to cache directory")
    parser.add_argument("--subjects_file", type=str, default=None, help="Optional text file listing subjects")
    parser.add_argument("--out_file", type=str, default="data/splits/folds.json", help="Output JSON path")
    parser.add_argument("--folds", type=int, default=3, help="Number of folds (default: 3)")
    parser.add_argument("--n_val", type=int, default=5, help="Number of validation subjects per fold (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    if args.subjects_file:
        with open(args.subjects_file, "r") as f:
            subject_ids = [line.strip() for line in f if line.strip()]
    else:
        cache_path = Path(args.cache_dir)
        subject_ids = sorted([d.name for d in cache_path.glob("OAS1_*_MR1") if (d / "mri.npy").exists()])

    if not subject_ids:
        raise ValueError("No subjects found! Run build_cache.py first or specify --subjects_file.")

    print(f"Creating {args.folds}-fold splits for {len(subject_ids)} subjects (seed={args.seed})...")
    splits = make_subject_splits(subject_ids, n_folds=args.folds, n_val=args.n_val, seed=args.seed)

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"Saved splits to {out_path}:")
    for fold_name, split in splits.items():
        print(f"  {fold_name}: {len(split['train'])} train, {len(split['val'])} val, {len(split['test'])} test")


if __name__ == "__main__":
    main()

