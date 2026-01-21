import cv2
import numpy as np
import torch

from src.utils.flow import compute_flow_farneback


def flow_from_clip_frames(clip_thwc: np.ndarray, feat_h: int, feat_w: int) -> torch.Tensor:
    """
    clip_thwc: [T, H, W, 3] float32 in [0,1] (RGB)
    Returns:
      flow: torch.FloatTensor [1, feat_h, feat_w, 2] (dx,dy) in pixels at feature scale
    Uses frames 0 -> 1 only (minimal). We can extend later.
    """
    T, H, W, _ = clip_thwc.shape
    if T < 2:
        return torch.zeros(1, feat_h, feat_w, 2)

    f1 = (clip_thwc[0] * 255).astype(np.uint8)
    f2 = (clip_thwc[1] * 255).astype(np.uint8)

    flow = compute_flow_farneback(f1, f2)  # [H,W,2] at image scale

    # resize to feature map size
    flow_small = cv2.resize(flow, (feat_w, feat_h), interpolation=cv2.INTER_AREA)

    # scale motion vectors from image scale -> feature scale
    flow_small[..., 0] *= (feat_w / W)
    flow_small[..., 1] *= (feat_h / H)

    return torch.from_numpy(flow_small).unsqueeze(0).float()  # [1,feat_h,feat_w,2]
