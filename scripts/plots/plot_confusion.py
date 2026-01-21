import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

data = np.load("runs/roc_data.npz")
labels = data["labels"]
probs = data["probs"]

preds = (probs >= 0.5).astype(int)
cm = confusion_matrix(labels, preds, normalize="true")

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, cmap="Blues", fmt=".2f",
            xticklabels=["Real","Fake"],
            yticklabels=["Real","Fake"])

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Normalized Confusion Matrix")

plt.savefig("runs/confusion_matrix.png", dpi=300)
plt.show()
