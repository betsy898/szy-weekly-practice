"""可选因果遮罩的双头注意力，以及一层油温预测编码器。"""

import math

import torch
from torch import nn

from week08.position_encoding import simple_position_encoding


class AttentionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(16, 8)
        self.key = nn.Linear(16, 8)
        self.value = nn.Linear(16, 8)

    def forward(self, x, use_causal_mask=False):
        # x: (B, T, 16)，每个头都读取完整输入；Q/K/V: (B, T, 8)。
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if use_causal_mask:
            steps = scores.size(-1)
            future = torch.ones(steps, steps, dtype=torch.bool, device=scores.device).triu(1)
            # Softmax 前遮掉对角线上方，未来位置不会进入归一化分母。
            scores = scores.masked_fill(future, float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # (B, T, T)
        return weights, weights @ v  # Z: (B, T, 8)


class TwoHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head1 = AttentionHead()
        self.head2 = AttentionHead()
        self.output_projection = nn.Linear(16, 16)

    def forward(self, x, use_causal_mask=False, return_details=False):
        a1, z1 = self.head1(x, use_causal_mask)
        a2, z2 = self.head2(x, use_causal_mask)
        merged = torch.cat((z1, z2), dim=-1)
        output = self.output_projection(merged)
        if return_details:
            return output, {"A1": a1, "A2": a2, "Z1": z1, "Z2": z2, "concat": merged}
        return output


class OilEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(1, 16)
        self.register_buffer("position", simple_position_encoding())
        self.attention = TwoHeadAttention()
        self.norm1 = nn.LayerNorm(16)
        self.feed_forward = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
        self.norm2 = nn.LayerNorm(16)
        self.readout = nn.Linear(16, 1)

    def forward(self, oil, return_details=False):
        x = self.embedding(oil) + self.position
        # 预测第 25 小时时，窗口里的 24 次观测都已经取得。
        m = self.attention(x, use_causal_mask=False)
        h = self.norm1(x + m)
        f = self.feed_forward(h)
        e = self.norm2(h + f)
        last = e[:, 23, :]  # 整层计算结束后才取末行。
        prediction = self.readout(last)
        if return_details:
            return prediction, {"X": x, "M": m, "H": h, "F": f, "E": e, "last": last}
        return prediction
