import json
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
import numpy as np

sns.set(style="whitegrid")

# -------------------------------
# Load saved data
# -------------------------------
with open("runs/loss_history.json", "r") as f:
    history = json.load(f)

roc_data = torch.load("runs/roc_data.pt")
cm = torch.load("runs/confusion_matrix.pt")
drift = torch.load("runs/temporal_drift.pt")

labels = np.array(roc_data["labels"])
probs = np.array(roc_data["probs"])

# -------------------------------
# 1️⃣ Training & Validation Loss
# -------------------------------
plt.figure()
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend()
plt.savefig("runs/loss_curve.png", dpi=300)
plt.close()

# -------------------------------
# 2️⃣ ROC Curve
# -------------------------------
fpr, tpr, _ = roc_curve(labels, probs)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("runs/roc_curve.png", dpi=300)
plt.close()

# -------------------------------
# 3️⃣ Confusion Matrix
# -------------------------------
plt.figure()
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Real", "Fake"],
    yticklabels=["Real", "Fake"]
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.savefig("runs/confusion_matrix.png", dpi=300)
plt.close()

# -------------------------------
# 4️⃣ Temporal Feature Drift
# -------------------------------
plt.figure()
sns.histplot(drift["real"], color="green", label="Real", kde=True, stat="density")
sns.histplot(drift["fake"], color="red", label="Fake", kde=True, stat="density")
plt.xlabel("Temporal Drift Magnitude")
plt.ylabel("Density")
plt.title("Temporal Feature Drift Distribution")
plt.legend()
plt.savefig("runs/temporal_drift.png", dpi=300)
plt.close()

print("✅ All plots saved in /runs folder")
