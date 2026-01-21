import matplotlib.pyplot as plt
import numpy as np

real = np.load("runs/drift_real.npy")
fake = np.load("runs/drift_fake.npy")

plt.figure(figsize=(6,4))
plt.boxplot([real, fake], labels=["Real", "Fake"])
plt.ylabel("Temporal Feature Drift")
plt.title("Temporal Drift Distribution")

plt.savefig("runs/temporal_drift.png", dpi=300)
plt.show()
