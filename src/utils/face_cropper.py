import numpy as np
import cv2
from typing import Optional, Tuple


def _to_square(box, w, h):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1)
    x1 = cx - side / 2.0
    x2 = cx + side / 2.0
    y1 = cy - side / 2.0
    y2 = cy + side / 2.0
    x1 = max(0.0, x1); y1 = max(0.0, y1)
    x2 = min(float(w - 1), x2); y2 = min(float(h - 1), y2)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def smooth_box(prev: Optional[np.ndarray], curr: np.ndarray, alpha: float = 0.8) -> np.ndarray:
    # EMA smoothing: higher alpha = smoother
    if prev is None:
        return curr
    return alpha * prev + (1.0 - alpha) * curr


def crop_face(frame_rgb: np.ndarray, box: np.ndarray, out_size: int = 224, margin: float = 0.2) -> np.ndarray:
    """
    frame_rgb: [H,W,3] uint8
    box: [x1,y1,x2,y2] float
    margin: expands box by % of side length
    returns: [out_size,out_size,3] uint8 RGB
    """
    H, W = frame_rgb.shape[:2]
    box = box.astype(np.float32)

    # square box + margin
    box = _to_square(box, W, H)
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1)
    pad = margin * side

    x1 = int(max(0, x1 - pad))
    y1 = int(max(0, y1 - pad))
    x2 = int(min(W, x2 + pad))
    y2 = int(min(H, y2 + pad))

    crop = frame_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return cv2.resize(frame_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)

    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return crop
