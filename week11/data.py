"""准备三项实践共用的 Wine 样本、分层划分和绘图网格。"""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURES = ("alcohol", "proline")
EXAMPLE_ROW = 107
SEED = 42


@dataclass
class WineData:
    x_raw: np.ndarray  # 保留完整行轴，以便用原始行号直接索引。
    x: np.ndarray
    y: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    scaler: StandardScaler


def prepare_data():
    wine = load_wine()
    columns = [wine.feature_names.index(name) for name in FEATURES]
    x_raw = wine.data[:, columns]
    y = (wine.target == 2).astype(int)
    rows = np.flatnonzero(wine.target != 0)
    train, rest = train_test_split(rows, test_size=0.4, random_state=SEED, stratify=y[rows])
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=y[rest])
    scaler = StandardScaler().fit(x_raw[train])
    assert EXAMPLE_ROW in val and y[EXAMPLE_ROW] == 0
    return WineData(x_raw, scaler.transform(x_raw), y, train, val, test, scaler)


def make_grid(data):
    """由训练和验证点确定共同范围，两侧各留 0.3 标准化单位。"""
    shown = data.x[np.r_[data.train, data.val]]
    lo, hi = shown.min(axis=0) - 0.3, shown.max(axis=0) + 0.3
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200))
    return gx, gy, np.column_stack((gx.ravel(), gy.ravel()))


def describe_data(data):
    return {
        "seed": SEED,
        "counts": {name: np.bincount(data.y[rows], minlength=2).tolist()
                   for name, rows in (("train", data.train), ("validation", data.val), ("test", data.test))},
        "scaler_mean": data.scaler.mean_.tolist(),
        "scaler_scale": data.scaler.scale_.tolist(),
        "example_row": EXAMPLE_ROW,
        "example_label": int(data.y[EXAMPLE_ROW]),
    }
