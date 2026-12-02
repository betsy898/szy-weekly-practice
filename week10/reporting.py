"""保存本周数值记录和双头末行权重对照图。"""

import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "results"


def write_json(filename, data):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / filename).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def plot_head_weights(cases, target_time):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True, sharey=True, layout="constrained")
    hours = range(1, 25)
    weights = [1 / 24]
    for details in cases.values():
        for name in ("A1", "A2"):
            weights.extend(details[name][0, 23].tolist())
    padding = max((max(weights) - min(weights)) * 0.25, 1e-6)
    for ax, (title, details) in zip(axes, cases.items()):
        head1, head2 = details["A1"][0, 23], details["A2"][0, 23]
        difference = (head1 - head2).abs().max().item()
        ax.axhline(1 / 24, ls=":", linewidth=1.2, color="#65717b", label="Uniform (1/24)")
        ax.plot(hours, head1.tolist(), "o-", color="#2066a0", markersize=4, label="Head 1")
        ax.plot(hours, head2.tolist(), "x--", color="#b44c0a", markersize=5, label="Head 2")
        ax.set(title=f"{title}\nMax absolute weight difference: {difference:.3g}",
               xlabel="Hour in input window", xticks=list(hours),
               ylim=(min(weights) - padding, max(weights) + padding))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    axes[0].set_ylabel("Attention weight")
    fig.suptitle(f"Query at hour 24 | ETTh1 target: {target_time}")
    fig.savefig(RESULTS / "head_weight_comparison.png", dpi=160)
    plt.close(fig)
