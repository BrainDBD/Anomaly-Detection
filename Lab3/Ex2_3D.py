import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA
import warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")

X, y = make_blobs(n_samples=[500, 500], n_features=3, centers=[[0, 10, 0], [10, 0, 10]], cluster_std=1.0, random_state=42)
np.random.seed(42)
X_test = np.random.uniform(-10, 20, size=(1000, 3))

def plot_scores(models, title):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained", subplot_kw={"projection": "3d"})
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X)
        scores = model.decision_function(X_test)
        sc = ax.scatter(X_test[:, 0], X_test[:, 1], X_test[:, 2], c=scores, cmap="inferno", s=8, alpha=0.6)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_zlabel("x3")
        ax.set_title(name)
        fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    fig.suptitle(title, fontsize=16)
    plt.show()


plot_scores({
    "IForest": IForest(contamination=0.02, random_state=42),
    "DIF": DIF(contamination=0.02, random_state=42),
    "LODA": LODA(contamination=0.02),
}, "Isolation Forest, Deep Isolation Forest, and LODA on 3D Blobs")

plot_scores({
    "IForest": IForest(contamination=0.02, random_state=42),
    "DIF": DIF(contamination=0.02, hidden_neurons=[1000, 200], random_state=42),
    "LODA": LODA(contamination=0.02, n_bins=50),
}, "Different DIF and LODA models")