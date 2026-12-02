from pyod.utils.data import generate_data
import matplotlib.pyplot as plt
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

def plot_labels(ax, X, labels, title):
    nominal, outlier = X[labels == 0], X[labels == 1]
    ax.scatter(nominal[:, 0], nominal[:, 1], nominal[:, 2], c='blue', label='Nominal')
    ax.scatter(outlier[:, 0], outlier[:, 1], outlier[:, 2], marker='x', c='red', label='Outlier')
    ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_zlabel('x3')
    ax.set_title(title)
    ax.legend()


contamination_rate = 0.15
X_train, X_test, y_train, y_test = generate_data(n_train=300, n_test=200, n_features=3, contamination=contamination_rate, random_state=42)
for kernel in ['linear', 'rbf']:
    model_ocsvm = OCSVM(kernel=kernel, nu=contamination_rate)
    model_ocsvm.fit(X_train)
    y_test_pred = model_ocsvm.predict(X_test)
    balanced_acc = balanced_accuracy_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, model_ocsvm.decision_function(X_test))
    print(f"OCSVM using {kernel} kernel: Balanced Accuracy = {balanced_acc:.4f} | ROC AUC = {roc_auc:.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), subplot_kw={'projection': '3d'})
    plot_labels(axes[0, 0], X_train, y_train, 'Ground truth training labels')
    plot_labels(axes[0, 1], X_train, model_ocsvm.labels_, 'Predicted training labels')
    plot_labels(axes[1, 0], X_test, y_test, 'Ground truth test labels')
    plot_labels(axes[1, 1], X_test, y_test_pred, 'Predicted test labels')
    plt.suptitle(f'OCSVM ({kernel} kernel)', fontsize=16)
    plt.show()

model_deep_svdd = DeepSVDD(n_features=3, contamination=contamination_rate, random_state=42)
model_deep_svdd.fit(X_train)
Y_test_pred = model_deep_svdd.predict(X_test)
balanced_acc = balanced_accuracy_score(y_test, Y_test_pred)
roc_auc = roc_auc_score(y_test, model_deep_svdd.decision_function(X_test))
print(f"DeepSVDD: Balanced Accuracy = {balanced_acc:.4f} | ROC AUC = {roc_auc:.4f}")

fig, axes = plt.subplots(2, 2, figsize=(12, 10), subplot_kw={'projection': '3d'})
plot_labels(axes[0, 0], X_train, y_train, 'Ground truth training labels')
plot_labels(axes[0, 1], X_train, model_ocsvm.labels_, 'Predicted training labels')
plot_labels(axes[1, 0], X_test, y_test, 'Ground truth test labels')
plot_labels(axes[1, 1], X_test, y_test_pred, 'Predicted test labels')
plt.suptitle(f'OCSVM ({kernel} kernel)', fontsize=16)
plt.show()
