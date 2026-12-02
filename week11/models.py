"""模型配置、正类概率和 KNN 邻居追踪。"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from data import EXAMPLE_ROW


def fit_linear_and_svm(data):
    x_train, y_train = data.x[data.train], data.y[data.train]
    return (
        LogisticRegression(max_iter=1000).fit(x_train, y_train),
        SVC(kernel="linear", C=1.0).fit(x_train, y_train),
        SVC(kernel="rbf", C=1.0, gamma=0.5).fit(x_train, y_train),
    )


def positive_probability(model, features):
    # predict_proba 的列顺序来自 classes_，明确取类别 1 的列。
    column = int(np.flatnonzero(model.classes_ == 1).item())
    return model.predict_proba(features)[:, column]


def fit_knn(data, features, k):
    return KNeighborsClassifier(n_neighbors=k, weights="uniform", metric="euclidean").fit(
        features[data.train], data.y[data.train]
    )


def explain_neighbors(model, data, features):
    query = features[[EXAMPLE_ROW]]
    distances, positions = model.kneighbors(query)
    original_rows = data.train[positions[0]]
    labels = data.y[original_rows]
    votes = np.bincount(labels, minlength=2)
    prediction = int(model.predict(query)[0])
    assert prediction == int(votes.argmax())
    return {
        "prediction": prediction,
        "votes": votes.tolist(),
        "neighbors": [{"rank": rank, "row": int(row), "label": int(label), "distance": float(distance)}
                      for rank, (row, label, distance) in enumerate(zip(original_rows, labels, distances[0]), 1)],
    }
