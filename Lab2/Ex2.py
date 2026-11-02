from pyod.models.knn import KNN
from pyod.utils.data import generate_data_clusters
from sklearn.metrics import balanced_accuracy_score
import matplotlib.pyplot as plt

def plot_labels(ax, X, labels, title):
    ax.scatter(X[labels == 0][:, 0], X[labels == 0][:, 1], c='blue', label='Nominal')
    ax.scatter(X[labels == 1][:, 0], X[labels == 1][:, 1], marker='x', c='red', label='Outlier')
    ax.set_title(title)
    ax.legend()


X_train, X_test, y_train, y_test = generate_data_clusters(n_train=400, n_test=200, n_clusters=2, n_features=2, contamination=0.1, random_state=42)

for k in [1, 2, 5]:
    model = KNN(n_neighbors=k)
    model.fit(X_train)
    y_train_pred = model.labels_
    y_test_pred = model.predict(X_test)
    
    train_ba = balanced_accuracy_score(y_train, y_train_pred)
    test_ba = balanced_accuracy_score(y_test, y_test_pred)
    print(f"k-NN (k={k}): Train Balanced Accuracy = {train_ba:.3f} | Test Balanced Accuracy = {test_ba:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), layout="constrained")
    plot_labels(axes[0, 0], X_train, y_train, f'Ground truth training labels')
    plot_labels(axes[0, 1], X_train, y_train_pred, f'Predicted training labels')
    plot_labels(axes[1, 0], X_test, y_test, f'Ground truth test labels')
    plot_labels(axes[1, 1], X_test, y_test_pred, f'Predicted test labels')
    plt.suptitle(f'k-NN (k={k})', fontsize=16)
    plt.show()