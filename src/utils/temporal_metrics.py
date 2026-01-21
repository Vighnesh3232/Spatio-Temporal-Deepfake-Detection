# src/utils/temporal_metrics.py

import torch


def temporal_feature_drift(feat: torch.Tensor):
    """
    Compute temporal feature drift.

    Args:
        feat: Tensor of shape [B, C, T, H, W]

    Returns:
        drift: Tensor of shape [B, T-1]
    """
    assert feat.dim() == 5, "Expected feat shape [B, C, T, H, W]"

    # Difference between consecutive time steps
    diff = feat[:, :, 1:] - feat[:, :, :-1]  # [B, C, T-1, H, W]

    # L2 norm across (C, H, W)
    drift = torch.norm(diff, p=2, dim=(1, 3, 4))  # [B, T-1]

    return drift
