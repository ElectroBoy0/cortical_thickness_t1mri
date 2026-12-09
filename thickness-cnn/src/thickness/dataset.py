"""PyTorch Dataset for 2D and 2.5D cortical thickness estimation."""
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset


class SliceDataset(Dataset):
    """
    Dataset returning (x, y, m):
      x: [2k+1, H, W] float32 tensor
      y: [1, H, W] float32 target thickness in mm
      m: [1, H, W] float32 binary validity mask
    """
    def __init__(
        self,
        subject_ids: list[str],
        cache_dir: str | Path,
        k: int = 0,
        train: bool = False,
        min_pixels: int = 200,
        flip_prob: float = 0.5,
        intensity_scale: float = 0.10,
        intensity_shift: float = 0.10
    ):
        self.subject_ids = sorted(subject_ids)
        self.cache_dir = Path(cache_dir)
        self.k = k
        self.train = train
        self.min_pixels = min_pixels
        self.flip_prob = flip_prob if train else 0.0
        self.intensity_scale = intensity_scale if train else 0.0
        self.intensity_shift = intensity_shift if train else 0.0

        self.mri = {}
        self.target = {}
        self.mask = {}
        self.n_slices = {}
        self.index = []  # list of (subject_id, z)

        # Preload volumes into RAM (float16 / uint8) for fast access
        for s in self.subject_ids:
            s_dir = self.cache_dir / s
            mri_arr = np.load(s_dir / "mri.npy")      # [S, H, W] float16
            target_arr = np.load(s_dir / "target.npy")  # [S, H, W] float16
            mask_arr = np.load(s_dir / "mask.npy")      # [S, H, W] uint8

            self.mri[s] = mri_arr
            self.target[s] = target_arr
            self.mask[s] = mask_arr
            n_s = len(mri_arr)
            self.n_slices[s] = n_s

            # Slice rule: valid if central slice has >= min_pixels
            for z in range(n_s):
                if int(np.sum(mask_arr[z] > 0)) >= self.min_pixels:
                    self.index.append((s, z))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        s, z = self.index[i]
        # Repeat edge slices at boundaries
        idx = np.clip(np.arange(z - self.k, z + self.k + 1), 0, self.n_slices[s] - 1)

        x = self.mri[s][idx].astype(np.float32)  # [2k+1, H, W]
        y = self.target[s][z].astype(np.float32)  # [H, W]
        m = (self.mask[s][z] > 0).astype(np.float32)  # [H, W]

        # Augmentation during training
        if self.train:
            # Random horizontal flip
            if random.random() < self.flip_prob:
                x = np.flip(x, axis=-1).copy()
                y = np.flip(y, axis=-1).copy()
                m = np.flip(m, axis=-1).copy()

            # Random intensity scaling and shifting on MRI only
            if self.intensity_scale > 0:
                scale = 1.0 + random.uniform(-self.intensity_scale, self.intensity_scale)
                x = x * scale

            if self.intensity_shift > 0:
                shift = random.uniform(-self.intensity_shift, self.intensity_shift)
                # Shift only non-zero voxels to maintain 0 background
                x = np.where(x != 0, x + shift, 0.0)

        # Convert to PyTorch tensors with channel dimensions
        x_tensor = torch.from_numpy(x)                  # [2k+1, H, W]
        y_tensor = torch.from_numpy(y).unsqueeze(0)     # [1, H, W]
        m_tensor = torch.from_numpy(m).unsqueeze(0)     # [1, H, W]

        return x_tensor, y_tensor, m_tensor

    def get_mean_thickness(self) -> float:
        """Compute the average cortical thickness over all valid pixels in dataset."""
        total_sum = 0.0
        total_count = 0
        for s in self.subject_ids:
            tgt = self.target[s]
            msk = self.mask[s] > 0
            valid_vals = tgt[msk]
            total_sum += float(np.sum(valid_vals, dtype=np.float64))
            total_count += int(len(valid_vals))
        return float(total_sum / max(total_count, 1))

