from sklearn.model_selection import train_test_split
from pyod.utils.utility import standardizer
from pyod.models.combination import average, maximization
from pyod.models.knn import KNN
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score
import numpy as np

mat = loadmat('cardio.mat')
data, labels = mat['X'], mat['y'].ravel()
contamination_rate = labels.mean()
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42, stratify=labels)
X_train_norm, X_test_norm = standardizer(X_train, X_test)

train_scores = []
test_scores = []

for k in [30, 40, 50, 60, 70, 80, 90, 100, 110, 120]:
    model = KNN(n_neighbors=k, contamination=contamination_rate)
    model.fit(X_train_norm)
    y_train_pred = model.labels_
    y_test_pred = model.predict(X_test_norm)
    
    train_ba = balanced_accuracy_score(y_train, y_train_pred)
    test_ba = balanced_accuracy_score(y_test, y_test_pred)
    print(f"k-NN (k={k}): Train Balanced Accuracy = {train_ba:.3f} | Test Balanced Accuracy = {test_ba:.3f}")
    train_scores.append(model.decision_scores_)
    test_scores.append(model.decision_function(X_test_norm))

train_score_matrix, test_score_matrix = standardizer(np.array(train_scores).T, np.array(test_scores).T)
average_train_scores, average_test_scores = average(train_score_matrix),  average(test_score_matrix)
maximum_train_scores, maximum_test_scores = maximization(train_score_matrix), maximization(test_score_matrix)

strategies = [
    ("k-NN Average", average_train_scores, average_test_scores),
    ("k-NN Maximization", maximum_train_scores, maximum_test_scores),
]
for strategy_name, train_combined, test_combined in strategies:
    threshold = np.quantile(train_combined, 1 - contamination_rate)
    y_train_pred = (train_combined > threshold).astype(int)
    y_test_pred = (test_combined > threshold).astype(int)
    train_ba = balanced_accuracy_score(y_train, y_train_pred)
    test_ba = balanced_accuracy_score(y_test, y_test_pred)
    print(f"{strategy_name}: Threshold = {threshold:.3f} | Train Balanced Accuracy = {train_ba:.3f} | Test Balanced Accuracy = {test_ba:.3f}")

