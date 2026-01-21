from src.datasets.ffpp_dataset import FFPPVideoClips

def main():
    ds = FFPPVideoClips(
    ffpp_root=r"D:\ARM Research\FF++_Dataset\FaceForensics++_C23",
    manipulation="ALL",
    T=16,
    size=224,
    max_videos_per_class=2
)



    print("Dataset size:", len(ds))
    x, y, meta = ds[0]
    print("x shape:", x.shape, "y:", y)
    print("meta:", {k: (v.shape if hasattr(v, "shape") else v) for k, v in meta.items()})


if __name__ == "__main__":
    main()
