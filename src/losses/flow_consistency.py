import torch
import torch.nn.functional as F


def warp_features(feat, flow):
    """
    feat: [B, C, H, W]
    flow: [B, H, W, 2]  (dx, dy) in pixels
    """
    B, C, H, W = feat.shape

    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=feat.device),
        torch.arange(W, device=feat.device),
        indexing="ij"
    )

    base_grid = torch.stack((grid_x, grid_y), dim=-1).float()
    base_grid = base_grid.unsqueeze(0).repeat(B, 1, 1, 1)

    coords = base_grid + flow

    coords[..., 0] = 2.0 * coords[..., 0] / (W - 1) - 1.0
    coords[..., 1] = 2.0 * coords[..., 1] / (H - 1) - 1.0

    return F.grid_sample(
        feat,
        coords,
        mode="bilinear",
        padding_mode="border",
        align_corners=True
    )


def flow_consistency_loss(feat_t, feat_t1, flow):
    """
    feat_t, feat_t1: [B, C, H, W]
    flow: [B, H, W, 2]
    """
    warped = warp_features(feat_t, flow)
    return F.l1_loss(warped, feat_t1)
