import os
import torch
from torch.utils.data import Dataset


class FFPPCachedFaceClips(Dataset):
    def __init__(self, cache_root):
        self.samples = []

        for manip in os.listdir(cache_root):
            manip_dir = os.path.join(cache_root, manip)
            if not os.path.isdir(manip_dir):
                continue

            for fname in os.listdir(manip_dir):
                if fname.endswith(".pt"):
                    self.samples.append(os.path.join(manip_dir, fname))

        if len(self.samples) == 0:
            raise RuntimeError("No cached clips found!")

        print(f"[CachedDataset] Loaded {len(self.samples)} clips")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = torch.load(self.samples[idx], map_location="cpu")

        x = data["clip"]              # [3, T, 224, 224]
        y = torch.tensor(data["label"], dtype=torch.long)

        meta = {
            "manipulation": data["manipulation"],
            "path": self.samples[idx]
        }

        return x, y, meta
