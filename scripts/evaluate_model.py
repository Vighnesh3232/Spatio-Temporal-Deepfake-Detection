import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import numpy as np

from src.models.fgstcn import FGSTCN
from src.datasets.ffpp_cached_dataset import FFPPCachedFaceClips
from train import collate_keep_meta


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # ---- load dataset ----
    ds = FFPPCachedFaceClips(cache_root="cache_ffpp")
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_keep_meta
    )

    # ---- load model ----
    model = FGSTCN().to(device)
    ckpt = "checkpoints/fgstcn_r2plus1d18_cached.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    y_true, y_prob = [], []

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)

        logits, _ = model(x)
        prob = F.softmax(logits, dim=1)[:, 1]

        y_true.append(int(y.item()))
        y_prob.append(float(prob.item()))

    # ---- metrics ----
    auc = roc_auc_score(y_true, y_prob)
    preds = [1 if p > 0.5 else 0 for p in y_prob]
    cm = confusion_matrix(y_true, preds)

    print("AUC:", auc)
    print("Confusion Matrix:\n", cm)

    # ---- save confusion matrix ----
    os.makedirs("outputs", exist_ok=True)
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    # ---- save ROC ----
    plt.plot(sorted(y_prob))
    plt.title(f"ROC-AUC = {auc:.3f}")
    plt.savefig("outputs/roc_curve.png")
    plt.close()

    # ---- save metrics ----
    with open("outputs/metrics.txt", "w") as f:
        f.write(f"AUC: {auc:.4f}\n")
        f.write(str(cm))


if __name__ == "__main__":
    main()
