import matplotlib.pyplot as plt

real_drift = [...]   # list you collected
fake_drift = [...]

plt.hist(real_drift, bins=30, alpha=0.6, label="Real")
plt.hist(fake_drift, bins=30, alpha=0.6, label="Fake")

plt.xlabel("Temporal Feature Drift")
plt.ylabel("Frequency")
plt.legend()
plt.title("Temporal Drift Distribution")
plt.show()
