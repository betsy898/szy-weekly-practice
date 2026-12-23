"""从官方 MNIST 按原始数字分层抽样，固定验证集。"""
from pathlib import Path

import torch
from torch.utils.data import TensorDataset
from torchvision.datasets import MNIST

ROOT = Path(__file__).resolve().parent
DIGITS = (3, 5, 8)


def subset(source, indices):
    images = source.data[indices].unsqueeze(1).float() / 255
    raw = source.targets[indices]
    # 输出列 0、1、2 分别对应原始数字 3、5、8。
    labels = torch.searchsorted(torch.tensor(DIGITS), raw)
    assert torch.equal(torch.tensor(DIGITS)[labels], raw)
    return TensorDataset(images, labels)


def split_train(seed):
    source = MNIST(ROOT / "data", train=True, download=True)
    generator = torch.Generator().manual_seed(seed)
    train, valid = [], []
    for digit in DIGITS:
        ids = torch.where(source.targets == digit)[0]
        ids = ids[torch.randperm(len(ids), generator=generator)]
        train.append(ids[:1000])
        valid.append(ids[1000:1200])
    return subset(source, torch.cat(train)), subset(source, torch.cat(valid))


def test_set():
    source = MNIST(ROOT / "data", train=False, download=True)
    ids = torch.where(torch.isin(source.targets, torch.tensor(DIGITS)))[0]
    return subset(source, ids)

