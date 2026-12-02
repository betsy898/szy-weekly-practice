"""入口一：实践一逻辑回归，实践二线性与 RBF SVM。"""

import numpy as np
import sklearn

from data import EXAMPLE_ROW, describe_data, make_grid, prepare_data
from evaluation import changes_between, validation_metrics
from models import fit_linear_and_svm, positive_probability
from reporting import plot_linear_svm, plot_logistic, plot_rbf_svm, write_report


def main():
    data = prepare_data()
    grid = make_grid(data)
    logistic, linear, rbf = fit_linear_and_svm(data)
    example = data.x[[EXAMPLE_ROW]]
    validation = data.x[data.val]
    row_offset = int(np.flatnonzero(data.val == EXAMPLE_ROW).item())

    # 一次拟合和一次验证概率计算，之后只改变阈值。
    score = float(logistic.decision_function(example)[0])
    sigmoid = float(1 / (1 + np.exp(-score)))
    probability = float(positive_probability(logistic, example)[0])
    np.testing.assert_allclose(sigmoid, probability, rtol=0, atol=1e-12)
    val_probability = positive_probability(logistic, validation)
    thresholds = {}
    for threshold in (0.5, 0.3):
        predicted = (val_probability >= threshold).astype(int)
        thresholds[str(threshold)] = {"example_prediction": int(predicted[row_offset]),
                                      **validation_metrics(data, predicted)}

    linear_pred, rbf_pred = linear.predict(validation), rbf.predict(validation)
    svm = {}
    for name, model, predicted in (("linear", linear, linear_pred), ("rbf", rbf, rbf_pred)):
        svm[name] = {"example_score": float(model.decision_function(example)[0]),
                     "example_prediction": int(predicted[row_offset]),
                     "support_rows": data.train[model.support_].tolist(),
                     **validation_metrics(data, predicted)}
    np.testing.assert_allclose(linear.decision_function(validation),
                               (validation @ linear.coef_.T + linear.intercept_).ravel(),
                               rtol=0, atol=1e-12)

    coordinates = grid[2]
    grid_probability = positive_probability(logistic, coordinates)
    plot_logistic(data, grid, grid_probability)
    plot_linear_svm(data, grid, linear.decision_function(coordinates), linear.support_vectors_, grid_probability)
    plot_rbf_svm(data, grid, rbf.decision_function(coordinates))
    write_report("boundaries.json", {"sklearn_version": sklearn.__version__, "data": describe_data(data),
                 "logistic": {"classes": logistic.classes_.tolist(), "example_score": score,
                              "sigmoid": sigmoid, "predict_proba": probability, "thresholds": thresholds},
                 "svm": svm, "prediction_changes_linear_to_rbf": changes_between(data, linear_pred, rbf_pred)})


if __name__ == "__main__":
    main()
