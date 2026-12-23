"""训练两种树模型，并核对一个验证样本的预测过程。"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier, export_text


def fit_models(x_train, y_train, seed):
    tree = DecisionTreeClassifier(max_depth=2, random_state=seed)
    boost = GradientBoostingClassifier(
        n_estimators=20, max_depth=1, learning_rate=0.1, random_state=seed
    )
    return tree.fit(x_train, y_train), boost.fit(x_train, y_train)


def positive_column(model):
    return int(np.flatnonzero(model.classes_ == 1).item())


def trace_tree(tree, sample, x_train, y_train, feature_names):
    """从根节点逐个比较原始测量值，再用叶子训练样本计数核对概率。"""
    nodes = tree.tree_
    node = 0
    path = []
    while nodes.children_left[node] != nodes.children_right[node]:
        feature = nodes.feature[node]
        threshold = float(nodes.threshold[node])
        value = float(sample[0, feature])
        goes_left = value <= threshold
        child = int(nodes.children_left[node] if goes_left else nodes.children_right[node])
        path.append({"node": node, "feature": feature_names[feature], "value": value,
                     "threshold": threshold, "operator": "<=" if goes_left else ">",
                     "next_node": child})
        node = child

    assert node == tree.apply(sample).item()
    labels = y_train[tree.apply(x_train) == node]
    counts = np.bincount(labels, minlength=2)
    probability = counts[1] / counts.sum()
    np.testing.assert_allclose(probability, tree.predict_proba(sample)[0, positive_column(tree)])
    return {"rules": export_text(tree, feature_names=list(feature_names), decimals=3),
            "path": path, "leaf_id": node, "class_counts": counts.tolist(),
            "positive_probability": float(probability)}


def first_boost_update(boost, sample, x_train, y_train):
    """核对第 1 棵树的分数更新，以及所在叶子用到的训练标签。"""
    p0 = float(y_train.mean())
    init_probability = boost.init_.predict_proba(sample)[0, positive_column(boost.init_)]
    np.testing.assert_allclose(p0, init_probability)
    initial_score = float(np.log(p0 / (1 - p0)))

    stump = boost.estimators_[0, 0]
    leaf_id = stump.apply(sample).item()
    leaf_labels = y_train[stump.apply(x_train) == leaf_id]
    # 第一轮 p 相同，二元对数损失的负梯度为 y-p，二阶导为 p(1-p)。
    correction = float((leaf_labels - p0).sum() / (len(leaf_labels) * p0 * (1 - p0)))
    np.testing.assert_allclose(correction, stump.predict(sample).item(), atol=1e-12, rtol=0)
    updated_score = initial_score + boost.learning_rate * correction
    probability = float(1 / (1 + np.exp(-updated_score)))
    library_probability = next(boost.staged_predict_proba(sample))[0, positive_column(boost)]
    np.testing.assert_allclose(probability, library_probability, atol=1e-12, rtol=0)
    return {"prior": p0, "initial_score": initial_score, "leaf_id": leaf_id,
            "leaf_class_counts": np.bincount(leaf_labels, minlength=2).tolist(),
            "correction": correction, "learning_rate": boost.learning_rate,
            "updated_score": updated_score, "positive_probability": probability}
