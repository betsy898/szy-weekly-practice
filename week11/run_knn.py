"""入口二：实践三，比较特征尺度和 k 如何改变邻居及预测。"""

import sklearn

from data import describe_data, make_grid, prepare_data
from evaluation import validation_metrics
from models import explain_neighbors, fit_knn
from reporting import plot_knn, write_report


def main():
    data = prepare_data()
    grid = make_grid(data)
    configurations = (("raw_k7", data.x_raw, 7), ("standardized_k7", data.x, 7), ("standardized_k1", data.x, 1))
    comparison = {}
    for name, features, k in configurations:
        model = fit_knn(data, features, k)
        comparison[name] = {
            "k": k,
            "feature_scale": "raw" if features is data.x_raw else "standardized",
            "example": explain_neighbors(model, data, features),
            "validation": validation_metrics(data, model.predict(features[data.val])),
        }
        if name == "standardized_k7":
            plot_knn(data, grid, model.predict(grid[2]))
    write_report("knn.json", {"sklearn_version": sklearn.__version__, "data": describe_data(data),
                 "configurations": comparison})


if __name__ == "__main__":
    main()
