real_probs = probs[labels == 0]
fake_probs = probs[labels == 1]

plt.hist(real_probs, bins=20, alpha=0.7, label="Real")
plt.hist(fake_probs, bins=20, alpha=0.7, label="Fake")

plt.xlabel("Prediction Confidence")
plt.ylabel("Frequency")
plt.title("Prediction Confidence Distribution")
plt.legend()

plt.savefig("runs/confidence_hist.png", dpi=300)
plt.show()
