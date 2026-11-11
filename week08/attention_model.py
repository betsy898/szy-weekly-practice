"""单头自注意力：普通前向只返回预测，检查时可同时返回中间张量。"""
import math
import torch
from torch import nn


class SingleHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(1, 16)
        self.query = nn.Linear(16, 16)
        self.key = nn.Linear(16, 16)
        self.value = nn.Linear(16, 16)
        self.readout = nn.Linear(16, 1)

    def forward(self, x, return_details=False, position=None):
        # X、Q、K、V: (批次, 24, 16)，S 和 A: (批次, 24, 24)。
        X = self.embedding(x)
        # 可选位置向量在投影到 Q/K/V 前加入；默认不改变实践一的计算。
        if position is not None:
            if position.shape != X.shape[1:]:
                raise ValueError('位置编码形状须与 (时间步, 特征数) 一致')
            X = X + position
        Q, K, V = self.query(X), self.key(X), self.value(X)
        S = Q @ K.transpose(-2, -1) / math.sqrt(16)
        A = torch.softmax(S, dim=-1)
        Z = A @ V  # (批次, 24, 16)，V 不脱离计算图。
        prediction = self.readout(Z[:, -1, :])
        if return_details:
            return prediction, {"Q": Q, "K": K, "V": V, "S": S, "A": A, "Z": Z}
        return prediction
