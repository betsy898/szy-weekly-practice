"""第十二周个人实践：跟踪 Wine 第 107 行在单树和提升树中的预测。"""

from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from week11.data import EXAMPLE_ROW, FEATURES, SEED, prepare_data
from week11.evaluation import validation_metrics
from week12.models import first_boost_update, fit_models, positive_column, trace_tree
from week12.reporting import save_report


def main():
    data = prepare_data()
    # 两种树模型使用相同的原始测量值和第十一周保留的样本行号。
    x_train, y_train = data.x_raw[data.train], data.y[data.train]
    x_val = data.x_raw[data.val]
    sample = data.x_raw[[EXAMPLE_ROW]]
    sample_index = int(np.flatnonzero(data.val == EXAMPLE_ROW).item())
    tree, boost = fit_models(x_train, y_train, SEED)

    def evaluate(name, model, probabilities):
        predictions = model.classes_[probabilities.argmax(axis=1)]
        metrics = validation_metrics(data, predictions)
        return {"name": name, "prediction": int(predictions[sample_index]),
                "probability": float(probabilities[sample_index, positive_column(model)]),
                **metrics}

    rows = [evaluate("单棵决策树（深度 2）", tree, tree.predict_proba(x_val))]
    for stage, probabilities in enumerate(boost.staged_predict_proba(x_val), start=1):
        if stage in (1, 5, 20):
            rows.append(evaluate(f"提升树，第 {stage} 轮", boost, probabilities))

    trace = trace_tree(tree, sample, x_train, y_train, FEATURES)
    update = first_boost_update(boost, sample, x_train, y_train)
    np.testing.assert_allclose(rows[0]["probability"], trace["positive_probability"])
    np.testing.assert_allclose(rows[1]["probability"], update["positive_probability"])
    save_report(EXAMPLE_ROW, int(data.y[EXAMPLE_ROW]), sample[0], trace, update, rows)


if __name__ == "__main__":
    main()
