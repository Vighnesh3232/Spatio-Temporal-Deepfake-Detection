import os
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

from src.utils.temporal_metrics import temporal_feature_drift
from src.models.fgstcn import FGSTCN
from src.datasets.ffpp_cached_dataset import FFPPCachedFaceClips


def collate_keep_meta(batch):
    xs, ys, metas = zip(*batch)
    x = torch.stack(xs, dim=0)
    y = torch.tensor(ys, dtype=torch.long)
    return x, y, list(metas)


def main():
    # ---- config ----
    batch_size = 1
    epochs = 1
    lr = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # ---- dataset ----
    ds = FFPPCachedFaceClips(cache_root="cache_ffpp")

    n_train = int(0.8 * len(ds))
    n_val = len(ds) - n_train
    train_ds, val_ds = random_split(
        ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_keep_meta
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_keep_meta
    )

    # ---- model ----
    model = FGSTCN().to(device)

    ckpt_path = "checkpoints/fgstcn_r2plus1d18_flow.pt"
    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("Loaded checkpoint:", ckpt_path)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()

    # ---- logs ----
    os.makedirs("runs", exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    # =========================
    # TRAINING + VALIDATION
    # =========================
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        t0 = time.time()

        print(f"\nEpoch {epoch}/{epochs} - Training")
        for x, y, _ in tqdm(train_loader, ncols=100):
            x = x.to(device)
            y = y.to(device)

            logits, _ = model(x)
            loss = ce(logits, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        history["train_loss"].append(train_loss)

        # =========================
        # VALIDATION (Phase F)
        # =========================
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        all_preds, all_labels, all_probs = [], [], []
        drift_real, drift_fake = [], []

        with torch.no_grad():
            for x, y, _ in tqdm(val_loader, ncols=100):
                x = x.to(device)
                y = y.to(device)

                logits, feat = model(x)
                loss = ce(logits, y)
                val_loss += loss.item()

                probs = torch.softmax(logits, dim=1)[:, 1]
                preds = logits.argmax(dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

                correct += (preds == y).sum().item()
                total += y.numel()

                drift = temporal_feature_drift(feat).mean().item()
                if y.item() == 0:
                    drift_real.append(drift)
                else:
                    drift_fake.append(drift)

        val_loss /= len(val_loader)
        acc = correct / total

        history["val_loss"].append(val_loss)
        history["val_acc"].append(acc)

        print(
            f"\nEpoch {epoch} | train={train_loss:.4f} | "
            f"val={val_loss:.4f} | acc={acc:.3f} | "
            f"time={time.time()-t0:.1f}s"
        )

        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=["Real", "Fake"]))

        cm = confusion_matrix(all_labels, all_preds)
        auc = roc_auc_score(all_labels, all_probs)

        print("Confusion Matrix:\n", cm)
        print(f"ROC-AUC: {auc:.4f}")

        print(
            f"[Temporal Drift] Real={sum(drift_real)/len(drift_real):.4f} | "
            f"Fake={sum(drift_fake)/len(drift_fake):.4f}"
        )

        # ---- save metrics for plots ----
        torch.save(cm, "runs/confusion_matrix.pt")
        torch.save(
            {"labels": all_labels, "probs": all_probs},
            "runs/roc_data.pt"
        )
        torch.save(
            {"real": drift_real, "fake": drift_fake},
            "runs/temporal_drift.pt"
        )

    # ---- save history ----
    with open("runs/loss_history.json", "w") as f:
        json.dump(history, f)

    # ---- save model ----
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/fgstcn_r2plus1d18_cached.pt")
    print("Model saved.")


if __name__ == "__main__":
    main()
