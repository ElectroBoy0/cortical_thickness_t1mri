"""Unit tests matching Blueprint Section 11 testing checklist."""
import os
import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch

from thickness.dataset import SliceDataset
from thickness.losses import masked_l1
from thickness.metrics import subject_metrics
from thickness.models import build_unet
from thickness.splits import make_subject_splits
from thickness.utils import load_checkpoint, save_checkpoint


def test_splits_no_overlap_and_full_coverage():
    """Verify split rules: no subject overlap within a fold, every subject in test once across 3 folds."""
    dummy_subjects = [f"OAS1_{i:04d}_MR1" for i in range(1, 41)]  # 40 subjects
    splits = make_subject_splits(dummy_subjects, n_folds=3, n_val=5, seed=42)

    all_test_subjects = []
    for fold_name, split in splits.items():
        tr = set(split["train"])
        va = set(split["val"])
        te = set(split["test"])

        # No subject in more than one split within fold
        assert len(tr.intersection(va)) == 0, f"Train and Val overlap in {fold_name}"
        assert len(tr.intersection(te)) == 0, f"Train and Test overlap in {fold_name}"
        assert len(va.intersection(te)) == 0, f"Val and Test overlap in {fold_name}"

        # Train + Val + Test covers all subjects
        assert (tr | va | te) == set(dummy_subjects)
        all_test_subjects.extend(split["test"])

    # Across 3 folds, every subject tested exactly once
    assert len(all_test_subjects) == len(dummy_subjects)
    assert sorted(all_test_subjects) == sorted(dummy_subjects)


def test_masked_l1_zero_mask_and_correctness():
    """Verify masked L1: zero mask contributes 0 and does not NaN, valid mask computes correct L1."""
    pred = torch.tensor([[[[1.0, 5.0], [3.0, 7.0]]]], dtype=torch.float32)
    target = torch.tensor([[[[2.0, 2.0], [2.0, 2.0]]]], dtype=torch.float32)
    mask = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]], dtype=torch.float32)

    # Valid pixels: index (0,0) diff=|1-2|=1.0; index (1,0) diff=|3-2|=1.0. Mean = (1+1)/2 = 1.0
    loss = masked_l1(pred, target, mask)
    assert abs(loss.item() - 1.0) < 1e-5

    # All-zero mask returns 0, not NaN
    zero_mask = torch.zeros_like(mask)
    zero_loss = masked_l1(pred, target, zero_mask)
    assert zero_loss.item() == 0.0
    assert not torch.isnan(zero_loss)


def test_metrics_hand_computed_toy_example():
    """Verify MAE, RMSE, Pearson r against hand-computed values."""
    pred = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    target = np.array([[[2.0, 2.0], [4.0, 5.0]]])
    mask = np.array([[[1, 1], [1, 1]]], dtype=np.uint8)

    # Diffs: [-1, 0, -1, -1] -> abs: [1, 0, 1, 1] -> MAE = 3/4 = 0.75
    # Squared: [1, 0, 1, 1] -> RMSE = sqrt(3/4) = 0.866025
    # Pearson r: corr([1,2,3,4], [2,2,4,5]) = 0.948683
    # Bias: (-1 + 0 - 1 - 1)/4 = -0.75
    res = subject_metrics(pred, target, mask)
    assert abs(res["mae"] - 0.75) < 1e-4
    assert abs(res["rmse"] - 0.8660) < 1e-3
    assert abs(res["bias"] - (-0.75)) < 1e-4
    assert abs(res["pearson"] - 0.9486) < 1e-3


def test_unet_output_shapes():
    """Verify 2D (k=0) and 2.5D (k=1, k=2) produce [B, 1, H, W] for inputs 176x208 and 256x256."""
    resolutions = [(176, 208), (256, 256)]
    for k in [0, 1, 2]:
        model = build_unet(k=k, base=16, bias_init=2.5)
        in_ch = 2 * k + 1
        for h, w in resolutions:
            x = torch.randn(2, in_ch, h, w)
            out = model(x)
            assert out.shape == (2, 1, h, w), f"Failed for k={k}, shape=({h}, {w})"


def test_dataset_2_5d_indexing_and_edge_clipping():
    """Verify 2.5D indexing, repeating edge slices, and min_pixels filter."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        subj = "OAS1_9999_MR1"
        s_dir = tmp_path / subj
        s_dir.mkdir()

        # Create dummy volume of 10 slices: slices 0 and 9 have 50 pixels; slices 1-8 have 250 pixels
        n_slices, h, w = 10, 64, 64
        mri = np.arange(n_slices * h * w, dtype=np.float16).reshape(n_slices, h, w)
        target = np.ones((n_slices, h, w), dtype=np.float16) * 2.5
        mask = np.zeros((n_slices, h, w), dtype=np.uint8)

        for z in range(1, 9):
            mask[z, :16, :16] = 1  # 256 pixels

        np.save(s_dir / "mri.npy", mri)
        np.save(s_dir / "target.npy", target)
        np.save(s_dir / "mask.npy", mask)

        # Slice rule check: only slices 1 to 8 qualify (8 slices total)
        ds = SliceDataset([subj], cache_dir=tmp_path, k=2, train=False, min_pixels=200)
        assert len(ds) == 8

        # Check edge clipping for z=1 (neighbors: [-1, 0, 1, 2, 3] -> clipped to [0, 0, 1, 2, 3])
        x, y, m = ds[0]  # corresponding to z=1
        assert x.shape == (5, h, w)
        # Channel 0 and Channel 1 should both be slice 0 due to clipping
        assert torch.equal(x[0], x[1])


def test_overfit_single_batch():
    """Verify that model can overfit a single synthetic batch to near-zero loss."""
    model = build_unet(k=0, base=16, bias_init=2.5)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    x = torch.randn(2, 1, 32, 32)
    target = torch.ones(2, 1, 32, 32) * 3.0
    mask = torch.ones(2, 1, 32, 32)

    initial_loss = masked_l1(model(x), target, mask).item()
    for _ in range(30):
        opt.zero_grad()
        loss = masked_l1(model(x), target, mask)
        loss.backward()
        opt.step()

    final_loss = masked_l1(model(x), target, mask).item()
    assert final_loss < 0.1 * initial_loss, f"Failed to overfit batch: init={initial_loss}, final={final_loss}"


def test_checkpoint_save_and_reload():
    """Verify checkpoint save and reload gives identical model predictions."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "test.pt"
        model1 = build_unet(k=0, base=16, bias_init=2.5)
        opt1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
        x = torch.randn(1, 1, 32, 32)

        save_checkpoint(ckpt_path, model1, opt1, None, None, epoch=5, best_val_mae=0.35, config={"test": True})

        model2 = build_unet(k=0, base=16, bias_init=0.0)
        ckpt = load_checkpoint(ckpt_path, model2)

        assert ckpt["epoch"] == 5
        assert ckpt["best_val_mae"] == 0.35
        assert torch.allclose(model1(x), model2(x))

