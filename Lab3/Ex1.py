import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

def anomaly_score(X, W, histograms):
    proj = X @ W.T
    scores = np.zeros(X.shape[0])
    for k, (probs, bin_edges) in enumerate(histograms):
        bin_width = bin_edges[1] - bin_edges[0]
        idx = ((proj[:, k] - bin_edges[0]) / bin_width).astype(int)
        scores += probs[idx]
    return scores / len(histograms)


X, _ = make_blobs(n_samples=500, n_features=2, centers=[[0, 0]], cluster_std=1.0, random_state=42)
rng = np.random.default_rng(42)
W = rng.multivariate_normal(mean=np.zeros(2), cov=np.eye(2), size=5)
W /= np.linalg.norm(W, axis=1, keepdims=True) # to make it unit length
proj = X @ W.T

n_bins = 30
hist_range = (-5, 5)
hists = []

for k in range(W.shape[0]):
    counts, bin_edges = np.histogram(proj[:, k], bins=n_bins, range=hist_range)
    hists.append((counts / counts.sum(), bin_edges))
    

X_test = rng.uniform(-3, 3, size = (500, 2))
test_anomaly_scores = anomaly_score(X_test, W, hists)

plt.scatter(X_test[:, 0], X_test[:, 1], c=test_anomaly_scores, cmap="inferno")
plt.colorbar(label="Anomaly score (Low = Anomalous)")
plt.title(f"LODA {n_bins} bins")
plt.show()