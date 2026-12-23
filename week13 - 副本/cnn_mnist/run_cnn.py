"""用五轮小型 CNN 训练区分 3、5、8。"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import DIGITS, ROOT, split_train, test_set

OUT = ROOT / "results"
SEED = 42


def build_model():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(8 * 14 * 14, 3),
    )


@torch.no_grad()
def predict(model, dataset):
    model.eval()
    images, labels = dataset.tensors
    predictions = torch.cat([model(batch).argmax(1) for batch in images.split(64)])
    return predictions, int((predictions == labels).sum())


def preview(model, images, labels):
    # 训练前从同一个批次取样，显示真实数字，并逐层检查形状。
    fig, axes = plt.subplots(1, 8, figsize=(10, 1.7))
    for ax, image, label in zip(axes, images, labels):
        ax.imshow(image[0], cmap="gray")
        ax.set_title(str(DIGITS[label]))
        ax.axis("off")
    fig.savefig(OUT / "batch.png", dpi=140)
    plt.close(fig)
    x = images
    print("input", x.shape)
    with torch.no_grad():
        for layer, shape in zip(model, [(8,28,28), (8,28,28), (8,14,14), (1568,), (3,)]):
            x = layer(x)
            print(type(layer).__name__, x.shape)
            assert x.shape[1:] == shape


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train, valid = split_train(SEED)
    assert (len(train), len(valid)) == (3000, 600)
    loader = DataLoader(train, batch_size=64, shuffle=True)
    model = build_model()
    preview(model, *next(iter(loader)))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    history = [(0, "", predict(model, valid)[1] / len(valid))]
    for epoch in range(1, 6):
        model.train()
        total = 0
        for step, (images, labels) in enumerate(loader):
            optimizer.zero_grad()
            loss = criterion(model(images), labels)  # 交叉熵直接接收三个原始分数
            loss.backward()
            kernel = model[0].weight[0, 0].detach()
            if epoch == 1 and step == 0:
                before = kernel.clone()
            optimizer.step()
            if epoch == 1 and step == 0:
                assert not torch.equal(before, kernel)
                print("First kernel before/after:", before, kernel)
            total += loss.item() * len(labels)
        history.append((epoch, total / len(train), predict(model, valid)[1] / len(valid)))
    print(history)
    with (OUT / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_cross_entropy", "validation_accuracy"])
        writer.writerows(history)

    # 五轮结束后才读取和评估官方测试子集。
    test = test_set()
    predictions, correct = predict(model, test)
    summary = f"{correct}/{len(test)} = {correct/len(test):.4%}"
    print(summary)
    (OUT / "test.txt").write_text(summary, encoding="utf-8")
    images, labels = test.tensors
    i = int(torch.where(predictions != labels)[0][0])
    actual, guessed = DIGITS[labels[i]], DIGITS[predictions[i]]
    print(i, actual, guessed)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(images[i, 0], cmap="gray", interpolation="nearest")
    ax.set_title(f"Test #{i}    True: {actual}    Predicted: {guessed}")
    ax.axis("off")
    fig.savefig(OUT / "error.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

