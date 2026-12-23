"""固定两个卷积核，对照平移与旋转后的响应。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F


def main():
    boards = torch.zeros(3, 1, 12, 12)
    boards[0, 0, 3, 2:5] = 1
    boards[1, 0, 9, 8:11] = 1
    boards[2, 0, 8:11, 9] = 1
    kernels = torch.zeros(2, 1, 3, 3)
    kernels[0, 0, 1, :] = 1
    kernels[1, 0, :, 1] = 1
    maps = F.conv2d(boards, kernels)
    pooled = F.max_pool2d(maps, 2, stride=2)
    peaks = maps.amax(dim=(-2, -1))  # 只消去空间维度，保留横、竖通道
    assert maps.shape == (3, 2, 10, 10) and pooled.shape == (3, 2, 5, 5)
    assert maps[0, 0, 2, 2:4].tolist() == [3, 2]
    assert pooled[0, 0, :2, :2].tolist() == [[0, 0], [2, 3]]
    assert peaks.tolist() == [[3, 1], [3, 1], [1, 3]]

    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for i, row in enumerate(axes):
        direction = ("horizontal", "vertical")[peaks[i].argmax()]
        row[0].imshow(boards[i, 0], cmap="Oranges", interpolation="nearest")
        row[0].set_title(f"{'ABC'[i]}   /   {direction}")
        for j in range(2):
            ax = row[j + 1]
            im = ax.imshow(maps[i, j], vmin=0, vmax=3, cmap="viridis")
            ax.set_title(f"{('Horizontal','Vertical')[j]}   max = {int(peaks[i,j])}")
        for k, ax in enumerate(row):
            n = 12 if k == 0 else 10
            ax.set_xticks(range(n), minor=False)
            ax.set_yticks(range(n))
            ax.tick_params(labelsize=7, length=0)
            for line in range(1, n):
                ax.axhline(line - .5, color="#999999", lw=.35)
                ax.axvline(line - .5, color="#999999", lw=.35)
    fig.subplots_adjust(left=.05, right=.90, hspace=.36, top=.95, bottom=.09)
    fig.colorbar(im, cax=fig.add_axes([.92, .28, .016, .46]), ticks=range(4))
    fig.text(.5, .02, "Per channel: local max keeps 5 x 5 regions  |  global max keeps 1 score, no location", ha="center")
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "led.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

