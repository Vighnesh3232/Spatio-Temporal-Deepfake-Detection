import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

cm = np.array([[cm00, cm01],
               [cm10, cm11]])  # replace with printed values

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Real", "Fake"],
            yticklabels=["Real", "Fake"])

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
