import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from pyod.utils.utility import standardizer
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")

dataset = loadmat("shuttle.mat")
data, labels = dataset["X"], dataset["y"].ravel()
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.4, random_state=42, stratify=labels)
X_train_norm, X_test_norm = standardizer(X_train, X_test)

cont = y_train.mean()
print(f"Shuttle Dataset Contamination: {cont:.4f}")
models = {
    "IForest": IForest(contamination=cont, random_state=42),
    "DIF": DIF(contamination=cont, n_ensemble=10, random_state=42),
    "LODA": LODA(contamination=cont, random_state=42),
}

def evaluate_model(model, X_train, X_test, y_test):
    model.fit(X_train)
    y_scores = model.decision_function(X_test)
    y_pred = (y_scores > model.threshold_).astype(int)
    auc = roc_auc_score(y_test, y_scores)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    return auc, bal_acc

for model_name, model in models.items():
    auc, bal_acc = evaluate_model(model, X_train_norm, X_test_norm, y_test)
    print(f"{model_name} - AUC: {auc:.4f}, Balanced Accuracy: {bal_acc:.4f} (60/40 train/test split)")
    
n_splits = 10
model_names = ["IForest", "DIF", "LODA"]
auc_scores = np.zeros((n_splits, len(model_names)))
bal_acc_scores = np.zeros((n_splits, len(model_names)))

for i in range(n_splits):
    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.4, random_state=i, stratify=labels)
    X_train_norm, X_test_norm = standardizer(X_train, X_test)
    contamination = y_train.mean()

    models = {
        "IForest": IForest(contamination=contamination, random_state=i),
        "DIF": DIF(contamination=contamination, n_ensemble=10, random_state=i),
        "LODA": LODA(contamination=contamination, random_state=i),
    }

    for j, (model_name, model) in enumerate(models.items()):
        auc_scores[i, j], bal_acc_scores[i, j] = evaluate_model(model, X_train_norm, X_test_norm, y_test)
    print(f"Split {i + 1}/{n_splits} done", flush=True)

print(f"\nMean over {n_splits} train/test splits (60/40):")
for j, model_name in enumerate(model_names):
    print(f"{model_name} - Mean AUC: {auc_scores[:, j].mean():.4f}, "f"Mean Balanced Accuracy: {bal_acc_scores[:, j].mean():.4f}")