"""Training script for Cortical Thickness U-Net models."""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import yaml

from thickness.dataset import SliceDataset
from thickness.losses import masked_l1
from thickness.models import build_unet
from thickness.utils import (
    get_hardware_info,
    load_checkpoint,
    print_environment_banner,
    save_checkpoint,
    seed_everything,
)


def evaluate_validation(model, val_dataset, device):
    """Compute per-subject MAE on validation set and average over subjects."""
    model.eval()
    subject_errors = {s: [] for s in val_dataset.subject_ids}

    with torch.no_grad():
        for i in range(len(val_dataset)):
            s, z = val_dataset.index[i]
            x, y, m = val_dataset[i]
            x = x.unsqueeze(0).to(device)  # [1, C, H, W]
            y = y.unsqueeze(0).to(device)
            m = m.unsqueeze(0).to(device)

            pred = model(x)
            mask_bool = m > 0
            if mask_bool.any():
                diff = (pred[mask_bool] - y[mask_bool]).abs()
                mae_slice = diff.mean().item()
                subject_errors[s].append((mae_slice, int(mask_bool.sum().item())))

    # Subject-level mean (weighted by valid pixel count per slice)
    subject_maes = []
    for s, errors in subject_errors.items():
        if errors:
            tot_vox = sum(w for _, w in errors)
            if tot_vox > 0:
                s_mae = sum(val * w for val, w in errors) / tot_vox
                subject_maes.append(s_mae)

    return float(np.mean(subject_maes)) if subject_maes else 999.0


def train(args):
    # Load base config if exists
    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)

    # CLI args override config
    k = args.k if args.k is not None else config.get("k", 0)
    fold = args.fold if args.fold is not None else config.get("fold", 0)
    seed = args.seed if args.seed is not None else config.get("seed", 0)
    batch_size = args.batch_size if args.batch_size is not None else config.get("batch_size", 8)
    lr = args.lr if args.lr is not None else config.get("lr", 1e-3)
    max_epochs = args.epochs if args.epochs is not None else config.get("max_epochs", 40)
    patience = args.patience if args.patience is not None else config.get("patience", 10)
    base_channels = config.get("base_channels", 16)
    grad_clip = config.get("grad_clip", 1.0)
    cache_dir = args.cache_dir if args.cache_dir else config.get("cache_dir", "data/cache")
    splits_file = args.splits_file if args.splits_file else config.get("splits_file", "data/splits/folds.json")
    runs_dir = Path(args.runs_dir if args.runs_dir else config.get("runs_dir", "runs"))

    run_dir = runs_dir / f"k{k}_fold{fold}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / "log.csv"
    best_ckpt = run_dir / "best.pt"
    latest_ckpt = run_dir / "latest.pt"
    config_file = run_dir / "config.json"

    # Fast restart skip: if already finished, skip
    if best_ckpt.exists() and log_file.exists():
        print(f"Run {run_dir.name} already completed! Skipping.")
        return

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load subject splits (rule: never open test subjects during training!)
    with open(splits_file, "r") as f:
        all_splits = json.load(f)
    fold_key = f"fold_{fold}"
    if fold_key not in all_splits:
        raise KeyError(f"{fold_key} not found in {splits_file}")

    train_subjs = all_splits[fold_key]["train"]
    val_subjs = all_splits[fold_key]["val"]

    print(f"Loading datasets for {run_dir.name} ({len(train_subjs)} train, {len(val_subjs)} val)...")
    train_dataset = SliceDataset(train_subjs, cache_dir=cache_dir, k=k, train=True)
    val_dataset = SliceDataset(val_subjs, cache_dir=cache_dir, k=k, train=False)

    train_mean_thickness = train_dataset.get_mean_thickness()
    print(f"Training set mean cortical thickness: {train_mean_thickness:.3f} mm")

    # Model definition
    model = build_unet(k=k, base=base_channels, bias_init=train_mean_thickness).to(device)
    param_count = model.count_parameters()
    print_environment_banner(f"UNet-2.5D (k={k})", param_count)

    # Save full config
    full_config = {
        "k": k,
        "fold": fold,
        "seed": seed,
        "batch_size": batch_size,
        "lr": lr,
        "max_epochs": max_epochs,
        "patience": patience,
        "base_channels": base_channels,
        "train_mean_thickness": train_mean_thickness,
        "param_count": param_count,
        "hardware": get_hardware_info()
    }
    with open(config_file, "w") as f:
        json.dump(full_config, f, indent=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    scaler = GradScaler(enabled=torch.cuda.is_available())

    start_epoch = 0
    best_val_mae = float("inf")
    patience_counter = 0

    # Resume if latest.pt exists
    if latest_ckpt.exists():
        print(f"Resuming from {latest_ckpt}...")
        ckpt = load_checkpoint(latest_ckpt, model, optimizer, scheduler, scaler)
        start_epoch = ckpt["epoch"] + 1
        best_val_mae = ckpt["best_val_mae"]

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available()
    )

    # Prepare log.csv
    if not log_file.exists():
        with open(log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_mae", "epoch_seconds", "peak_vram_mb", "lr"])

    print(f"Starting training for {max_epochs} epochs...")
    for epoch in range(start_epoch, max_epochs):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        for x_b, y_b, m_b in train_loader:
            x_b = x_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)
            m_b = m_b.to(device, non_blocking=True)

            optimizer.zero_grad()
            with autocast(enabled=torch.cuda.is_available()):
                preds = model(x_b)
                # Compute loss in fp32
                loss = masked_l1(preds.float(), y_b.float(), m_b.float())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            n_batches += 1

        scheduler.step()
        epoch_time = time.time() - t0
        train_loss = running_loss / max(n_batches, 1)

        # Validation
        val_mae = evaluate_validation(model, val_dataset, device)
        peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        curr_lr = scheduler.get_last_lr()[0]

        # Log entry
        with open(log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, round(train_loss, 4), round(val_mae, 4), round(epoch_time, 2), round(peak_vram, 1), curr_lr])

        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val MAE: {val_mae:.4f} mm | Time: {epoch_time:.1f}s | VRAM: {peak_vram:.0f}MB")

        # Save latest
        save_checkpoint(latest_ckpt, model, optimizer, scheduler, scaler, epoch, best_val_mae, full_config)

        # Check for best
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            save_checkpoint(best_ckpt, model, optimizer, scheduler, scaler, epoch, best_val_mae, full_config)
            print(f"  --> Saved new best model (Val MAE: {best_val_mae:.4f} mm)")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {patience} epochs without improvement.")
                break

    print(f"Finished training for {run_dir.name}. Best Val MAE: {best_val_mae:.4f} mm")


def main():
    parser = argparse.ArgumentParser(description="Train Cortical Thickness U-Net.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to base config")
    parser.add_argument("--k", type=int, default=0, help="Context size k (0 for 2D, 1 for 2.5D-3, 2 for 2.5D-5)")
    parser.add_argument("--fold", type=int, default=0, help="Fold index (0, 1, 2)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--epochs", type=int, default=40, help="Max epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--runs_dir", type=str, default="runs", help="Directory to save runs")
    parser.add_argument("--cache_dir", type=str, default="data/cache", help="Path to cache")
    parser.add_argument("--splits_file", type=str, default="data/splits/folds.json", help="Path to splits JSON")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

