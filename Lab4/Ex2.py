from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import OneClassSVM
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from scipy.io import loadmat
import numpy as np

mat = loadmat('Lab4/cardio.mat')
data, labels = mat['X'], mat['y'].ravel()
contamination_rate = labels.mean()
X_train, X_test, y_train, y_test = train_test_split(data, labels, train_size=0.4, random_state=42, stratify=labels)

contamination = y_train.mean()
param_grid = {
    "ocsvm__kernel": ["rbf", "poly", "sigmoid", "linear"],
    "ocsvm__gamma": ["scale", 0.001, 0.01, 0.1, 1],
    "ocsvm__nu": [0.01, 0.05, contamination, 0.15, 0.25, 0.5],
}

converted_labels = lambda y: np.where(y == 1, -1, 1)
pipeline = Pipeline([("scaler", StandardScaler()), ("ocsvm", OneClassSVM())])

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="balanced_accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train, converted_labels(y_train))
best_model = grid_search.best_estimator_
y_test_pred = best_model.predict(X_test)
test_balanced_acc = balanced_accuracy_score(converted_labels(y_test), y_test_pred)
print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV balanced accuracy (train): {grid_search.best_score_:.4f}")
print(f"Best model balanced accuracy (test): {test_balanced_acc:.4f}")
