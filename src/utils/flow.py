import cv2
import numpy as np


def compute_flow_farneback(frame_t_rgb: np.ndarray, frame_t1_rgb: np.ndarray) -> np.ndarray:
    """
    Input:
      frame_t_rgb, frame_t1_rgb: uint8 RGB images, shape [H, W, 3]
    Output:
      flow: float32 array, shape [H, W, 2] with (dx, dy) in pixels
    """
    g1 = cv2.cvtColor(frame_t_rgb, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(frame_t1_rgb, cv2.COLOR_RGB2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        g1, g2,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )
    return flow.astype(np.float32)
