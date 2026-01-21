from src.utils.face_clip_extractor import extract_face_clip
import os
import glob
import random
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _list_mp4(folder: str) -> List[str]:
    return sorted(glob.glob(os.path.join(folder, "*.mp4")))


def _sample_indices(n_frames: int, T: int) -> np.ndarray:
    if n_frames <= 0:
        return np.array([], dtype=int)
    if n_frames >= T:
        return np.linspace(0, n_frames - 1, T).astype(int)
    # repeat some indices if video is shorter than T
    idx = np.linspace(0, n_frames - 1, n_frames).astype(int)
    pad = np.random.choice(idx, size=(T - n_frames), replace=True)
    out = np.concatenate([idx, pad])
    out.sort()
    return out.astype(int)


def _read_all_frames_rgb(video_path: str, size: int = 224) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(frame_rgb)
    cap.release()
    return frames


class FFPPVideoClips(Dataset):
    """
    Minimal FF++ loader (no face crop yet).
    Returns:
      x: torch.FloatTensor [3, T, H, W]
      y: int (0=real, 1=fake)
      meta: dict with video_path, manipulation
    """

    def __init__(
        self,
        ffpp_root: str,
        manipulation="Face2Face",      # str | list[str] | "ALL"
        T: int = 16,
        size: int = 224,
        max_videos_per_class: Optional[int] = 50,
        seed: int = 42,
    ):
        self.ffpp_root = ffpp_root
        self.manipulation = manipulation
        self.T = T
        self.size = size

        random.seed(seed)

        real_dir = os.path.join(ffpp_root, "original")
        if not os.path.isdir(real_dir):
            raise FileNotFoundError(f"Real dir not found: {real_dir}")

        # decide which fake folders to use
        if manipulation == "ALL":
            all_dirs = [d for d in os.listdir(ffpp_root) if os.path.isdir(os.path.join(ffpp_root, d))]
            fake_folders = [d for d in all_dirs if d.lower() not in ["original", "csv"]]
        elif isinstance(manipulation, (list, tuple)):
            fake_folders = list(manipulation)
        else:
            fake_folders = [manipulation]

        # collect real
        real_videos = _list_mp4(real_dir)
        if max_videos_per_class is not None:
            random.shuffle(real_videos)
            real_videos = real_videos[:max_videos_per_class]

        self.items: List[Tuple[str, int, str]] = []
        for vp in real_videos:
            self.items.append((vp, 0, "real"))

        # collect fakes (limit per manipulation to keep balance)
        for fake_name in fake_folders:
            fake_dir = os.path.join(ffpp_root, fake_name)
            if not os.path.isdir(fake_dir):
                print(f"[WARN] Fake folder not found, skipping: {fake_dir}")
                continue

            fake_videos = _list_mp4(fake_dir)
            if max_videos_per_class is not None:
                random.shuffle(fake_videos)
                fake_videos = fake_videos[:max_videos_per_class]

            for vp in fake_videos:
                self.items.append((vp, 1, fake_name))

        random.shuffle(self.items)


    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        video_path, y, manip = self.items[idx]

        clip_thwc = extract_face_clip(
            video_path=video_path,
            T=self.T,
            out_size=self.size
        )  # [T, H, W, 3] float32 in [0,1]

        clip = np.transpose(clip_thwc, (3, 0, 1, 2))  # [3, T, H, W]
        x = torch.from_numpy(clip).float()

        meta = {"video_path": video_path, "manipulation": manip, "clip_thwc": clip_thwc}
        return x, y, meta
