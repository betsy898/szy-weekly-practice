"""保存结果与四张共用标准化坐标的分类图。"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from data import EXAMPLE_ROW


RESULTS = Path(__file__).resolve().parent / "results"
CLASS_COLORS = ("#2363a1", "#b64a17")


def write_report(filename, report):
    RESULTS.mkdir(exist_ok=True)
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (RESULTS / filename).write_text(content + "\n", encoding="utf-8")
    print(content)


def setup_plot(data, grid, title):
    gx, gy, _ = grid
    fig, ax = plt.subplots(figsize=(7.4, 5.2), layout="constrained")
    for label, color in enumerate(CLASS_COLORS):
        mask = data.y[data.val] == label
        ax.scatter(*data.x[data.val[mask]].T, c=color, s=43, edgecolors="white", linewidths=0.65,
                   label=f"Validation class {label}", zorder=4)
    example = data.x[EXAMPLE_ROW]
    ax.scatter(*example, marker="*", s=155, c="#151923", edgecolors="white", linewidths=0.8,
               label=f"Row {EXAMPLE_ROW}", zorder=5)
    ax.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()), title=title,
           xlabel="Alcohol (standardized)", ylabel="Proline (standardized)")
    ax.grid(alpha=0.18)
    return fig, ax


def finish_plot(fig, ax, filename, lines=()):
    handles, labels = ax.get_legend_handles_labels()
    for label, color, style in lines:
        handles.append(Line2D([0], [0], color=color, linestyle=style))
        labels.append(label)
    ax.legend(handles, labels, loc="best", fontsize=8, framealpha=0.95)
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / filename, dpi=160)
    plt.close(fig)


def plot_logistic(data, grid, probabilities):
    gx, gy, _ = grid
    fig, ax = setup_plot(data, grid, "Logistic regression | Probability thresholds")
    colors = ("#8656a6", "#174f5e")
    contour = ax.contour(gx, gy, probabilities.reshape(gx.shape), levels=[0.3, 0.5], colors=colors)
    ax.clabel(contour, fmt="p = %.1f", fontsize=9)
    finish_plot(fig, ax, "logistic_thresholds.png", [("p = 0.3", colors[0], "-"), ("p = 0.5", colors[1], "-")])


def plot_linear_svm(data, grid, scores, support_vectors, logistic_probabilities):
    gx, gy, _ = grid
    fig, ax = setup_plot(data, grid, "Linear SVM | Boundary and margins")
    boundary, reference = "#176c80", "#a98dba"
    ax.contour(gx, gy, logistic_probabilities.reshape(gx.shape), levels=[0.5], colors=[reference], linewidths=2.4)
    contour = ax.contour(gx, gy, scores.reshape(gx.shape), levels=[-1, 0, 1], colors=[boundary],
                         linestyles=["--", "-", "--"], linewidths=1.4)
    ax.clabel(contour, fmt="%g", fontsize=8)
    ax.scatter(*support_vectors.T, s=57, facecolors="none", edgecolors="#596273", linewidths=1,
               label="Training support vectors", zorder=3)
    finish_plot(fig, ax, "svm_linear.png", [("Logistic p = 0.5", reference, "-"),
                ("SVM score 0", boundary, "-"), ("SVM scores -1, +1", boundary, "--")])


def plot_rbf_svm(data, grid, scores):
    gx, gy, _ = grid
    fig, ax = setup_plot(data, grid, "RBF SVM | C = 1.0, gamma = 0.5")
    ax.contour(gx, gy, scores.reshape(gx.shape), levels=[0], colors=["#176c80"], linewidths=1.7)
    finish_plot(fig, ax, "svm_rbf.png", [("SVM score 0", "#176c80", "-")])


def plot_knn(data, grid, predicted):
    gx, gy, _ = grid
    fig, ax = setup_plot(data, grid, "KNN | Standardized features, k = 7")
    ax.contourf(gx, gy, predicted.reshape(gx.shape), levels=[-0.5, 0.5, 1.5],
                colors=["#dceaf7", "#f9e4d8"], alpha=0.94, zorder=0)
    ax.contour(gx, gy, predicted.reshape(gx.shape), levels=[0.5], colors=["#657481"], linewidths=1)
    finish_plot(fig, ax, "knn_standardized_k7.png")
