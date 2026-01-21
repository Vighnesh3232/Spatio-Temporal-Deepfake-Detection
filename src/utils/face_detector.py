import numpy as np
from src.utils.mtcnn_cache import get_mtcnn


class FaceDetector:
    def __init__(self, device=None):
        # MTCNN is now cached globally (created once)
        self.mtcnn = get_mtcnn(device=device)

    def detect(self, frame_rgb: np.ndarray):
        """
        Input: RGB image [H, W, 3]
        Output: boxes [N,4], probs [N]
        """
        boxes, probs = self.mtcnn.detect(frame_rgb)
        if boxes is None:
            return [], []
        return boxes, probs
