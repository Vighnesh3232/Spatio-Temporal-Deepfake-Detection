import json
import matplotlib.pyplot as plt

with open("runs/loss_history.json", "r") as f:
    data = json.load(f)

epochs = range(1, len(data["train"]) + 1)

plt.figure(figsize=(7,5))
plt.plot(epochs, data["train"], label="Training Loss", marker="o")
plt.plot(epochs, data["val"], label="Validation Loss", marker="o")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("runs/loss_curve.png", dpi=300)
plt.show()
