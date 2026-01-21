import os
import torch
from tqdm import tqdm

from src.datasets.ffpp_dataset import FFPPVideoClips


def main():
    ffpp_root = r"D:\ARM Research\FF++_Dataset\FaceForensics++_C23"
    out_root = r"D:\ARM Research\Deepfake\cache_ffpp"
    manipulation = "ALL"

    T = 16
    size = 224
    max_videos_per_class = 5   # start small
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(out_root, exist_ok=True)

    ds = FFPPVideoClips(
        ffpp_root=ffpp_root,
        manipulation=manipulation,
        T=T,
        size=size,
        max_videos_per_class=max_videos_per_class,
        seed=42
    )

    print("Total videos:", len(ds))

    for idx in tqdm(range(len(ds))):
        x, y, meta = ds[idx]

        manip = meta["manipulation"]
        vid_name = os.path.splitext(
            os.path.basename(meta["video_path"])
        )[0]

        out_dir = os.path.join(out_root, manip)
        os.makedirs(out_dir, exist_ok=True)

        out_path = os.path.join(out_dir, f"{vid_name}.pt")

        if os.path.exists(out_path):
            continue

        torch.save(
            {
                "clip": x,               # [3, T, 224, 224]
                "label": y,              # int
                "manipulation": manip
            },
            out_path
        )


if __name__ == "__main__":
    main()
