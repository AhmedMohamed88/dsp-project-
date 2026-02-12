import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier

import Pre_processing


train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')

x_train = train_df.drop(columns=['State'])
y_train = train_df['State']

x_test = test_df.drop(columns=['State'])
y_test = test_df['State']


x_train_pre = Pre_processing.pre_processing(x_train)
x_test_pre = Pre_processing.pre_processing(x_test)


"""print(x_train.iloc[0, :])
print(x_train_pre.iloc[0, :])"""

"""plt.plot(x_train.iloc[0, :], label='Normal')
plt.plot(x_train_pre.iloc[0, :], label='Preprocessed')
plt.legend()
plt.show()"""


def extract_wavelet_features(signal, wavelet_name="db6", level=2, mode="symmetric"):
    try:
        coefficients = pywt.wavedec(signal, wavelet_name, mode, level)
        return coefficients[0]
    except Exception as e:
        print(f"Error processing signal: {e}")
        return None  # Return None for invalid rows


"""feature = x_train_pre.apply(extract_wavelet_features)
plt.plot(x_train_pre.iloc[0, :], label='Preprocessed')
plt.plot(feature.iloc[0, :], label='FE')
plt.legend()
plt.show()"""


###############
"""
def process_rows(data, labels):
    features = []
    valid_indices = []

    for idx, row in data.iterrows():
        features_row = extract_wavelet_features(row)
        if features_row is not None:  # Check if extraction succeeded
            features.append(features_row)
            valid_indices.append(idx)

    print(valid_indices)
    features_df = pd.DataFrame(features)
    labels_filtered = labels.iloc[valid_indices].reset_index(drop=True)

    return features_df, labels_filtered


features_train, y_train_filtered = process_rows(x_train_pre, y_train)
features_test, y_test_filtered = process_rows(x_test_pre, y_test)

# Ensure alignment
assert features_train.shape[0] == len(y_train_filtered), "Train features and labels are misaligned."
assert features_test.shape[0] == len(y_test_filtered), "Test features and labels are misaligned."


# Proceed with training
svm = SVC()
svm_params = {
    "C": [0.01, 0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1, 1, 10]
}
svm_grid = GridSearchCV(svm, svm_params, cv=5)
svm_grid.fit(features_train, y_train_filtered)
print(f"Best parameters: {svm_grid.best_params_}")
svm_preds = svm_grid.predict(features_test)
svm_accuracy = accuracy_score(y_test_filtered, svm_preds)
print(f"SVM accuracy: {svm_accuracy*100}")

##############
dt_params = {
    "max_depth": [5, 6, 7, 8, 9, 10, 13, 15, 20],
    "criterion": ["gini", "entropy"],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 4, 5, 6]
}
dt = DecisionTreeClassifier()
dt_grid = GridSearchCV(dt, dt_params, cv=5)
dt_grid.fit(features_train, y_train_filtered)
print(f"Best parameters for Decision Tree: {dt_grid.best_params_}")
dt_preds = dt_grid.predict(features_test)
dt_accuracy = accuracy_score(y_test_filtered, dt_preds)
print(f"Decision Tree accuracy: {dt_accuracy * 100}")


knn_params = {
    "n_neighbors": [3, 5, 7, 9, 11],
    "weights": ["uniform", "distance"],
    "algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
    "p": [1, 2]
}
knn = KNeighborsClassifier()
knn_grid = GridSearchCV(knn, knn_params, cv=5)
knn_grid.fit(features_train, y_train_filtered)
print(f"Best parameters for KNN: {knn_grid.best_params_}")
knn_preds = knn_grid.predict(features_test)
knn_accuracy = accuracy_score(y_test_filtered, knn_preds)
print(f"KNN accuracy: {knn_accuracy * 100}")
"""



"""
features_train_list = []
valid_indices = []

for idx, col in enumerate(x_train_pre.columns):
    features = extract_wavelet_features(x_train_pre[col])
    if features is not None:
        features_train_list.append(features)
        valid_indices.append(idx)

# Convert to DataFrame
features_train = pd.DataFrame(features_train_list).T

# Filter y_train to include only valid indices
y_train_filtered = y_train.iloc[valid_indices].reset_index(drop=True)

# Ensure alignment
assert features_train.shape[1] == len(y_train_filtered), "Features and labels are misaligned."

# Repeat the same process for the test set
features_test_list = []
valid_test_indices = []

for idx, col in enumerate(x_test_pre.columns):
    features = extract_wavelet_features(x_test_pre[col])
    if features is not None:  # Check if wavelet extraction succeeded
        features_test_list.append(features)
        valid_test_indices.append(idx)

features_test = pd.DataFrame(features_test_list).T
y_test_filtered = y_test.iloc[valid_test_indices].reset_index(drop=True)

# Ensure alignment
# features_test.shape[1] == len(y_test_filtered), "Test features and labels are misaligned."

svm = SVC()

svm_params = {
    "C": [0.01, 0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1, 1, 10]
}
svm_grid = GridSearchCV(svm, svm_params, cv=5)
svm_grid.fit(features_train.T, y_train_filtered)
print(f"Best parameters: {svm_grid.best_params_}")
svm_preds = svm_grid.predict(features_test.T)
svm_accuracy = accuracy_score(y_test_filtered, svm_preds)
print(f"SVM accuracy_Wavelet: {svm_accuracy}")
"""
