import cv2
import numpy as np
from typing import List, Optional

from src.utils.face_detector import FaceDetector
from src.utils.face_cropper import crop_face, smooth_box


def extract_face_clip(
    video_path: str,
    T: int = 16,
    out_size: int = 224,
    alpha: float = 0.8,
    min_prob: float = 0.90,
) -> np.ndarray:
    """
    Returns face clip as float32 normalized array [T, out_size, out_size, 3] in RGB, range [0,1]
    Tracking strategy:
      - pick highest-prob face each frame
      - smooth box over time with EMA
      - if detection missing, reuse previous box
    """
    detector = FaceDetector()

    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    cap.release()

    if len(frames) == 0:
        return np.zeros((T, out_size, out_size, 3), dtype=np.float32)

    # sample T indices evenly
    idx = np.linspace(0, len(frames) - 1, T).astype(int)

    prev_box: Optional[np.ndarray] = None
    clip = []

    for i in idx:
        fr = frames[i]
        H, W = fr.shape[:2]
        boxes, probs = detector.detect(fr)

        chosen_box = None
        if len(boxes) > 0:
            # pick best prob
            probs = np.array(probs, dtype=np.float32)
            best = int(np.argmax(probs))
            if probs[best] >= min_prob:
                chosen_box = np.array(boxes[best], dtype=np.float32)

        if chosen_box is None:
            # fallback: reuse prev box if exists else center-crop whole frame
            if prev_box is None:
                face = cv2.resize(fr, (out_size, out_size), interpolation=cv2.INTER_AREA)
                clip.append(face)
                continue
            chosen_box = prev_box.copy()

        chosen_box = smooth_box(prev_box, chosen_box, alpha=alpha)
        prev_box = chosen_box

        face = crop_face(fr, chosen_box, out_size=out_size, margin=0.2)
        clip.append(face)

    clip = np.stack(clip, axis=0).astype(np.float32) / 255.0  # [T,H,W,3]
    return clip
