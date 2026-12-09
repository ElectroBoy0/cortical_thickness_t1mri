"""Loss functions for cortical thickness training."""
import torch


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Masked L1 Loss:
      L = sum(M * |pred - target|) / max(sum(M), 1)
    Pixels where mask == 0 contribute zero loss.
    If mask is all zeros, returns 0.0 with no gradient, avoiding NaNs.
    """
    m = mask.float()
    diff = (pred - target).abs()
    masked_diff = m * diff
    denom = m.sum().clamp(min=1.0)
    loss = masked_diff.sum() / denom

    if torch.isnan(loss) or torch.isinf(loss):
        raise ValueError(f"Encountered non-finite loss: {loss.item()}")

    return loss

