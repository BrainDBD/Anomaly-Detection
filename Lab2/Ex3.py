from pyod.models.knn import KNN
from pyod.models.lof import LOF
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

def plot_labels(ax, X, labels, title):
    ax.scatter(X[labels == 0][:, 0], X[labels == 0][:, 1], c='blue', label='Nominal')
    ax.scatter(X[labels == 1][:, 0], X[labels == 1][:, 1], marker='x', c='red', label='Outlier')
    ax.set_title(title)
    ax.legend()
    

X, y = make_blobs(n_samples=[200, 100], n_features=2, centers=[[-10,-10], [10, 10]], cluster_std=[2.0, 6.0], random_state=42)

for k in [1, 2, 5]:
    knn = KNN(n_neighbors=k, contamination=0.07)
    lof = LOF(n_neighbors=k, contamination=0.07)
    knn.fit(X)
    lof.fit(X)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    plot_labels(axes[0], X, knn.labels_, f'k-NN (k={k})')
    plot_labels(axes[1], X, lof.labels_, f'LOF (k={k})')
    plt.show()