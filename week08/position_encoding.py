"""供实验复用的简化位置编码；它不是已训练的位置参数。"""
import torch


def simple_position_encoding(device=None, dtype=torch.float32):
    """24×16：第一个分量为 0, 1/23, ..., 1，其余 15 个分量为零。"""
    position = torch.zeros((24, 16), device=device, dtype=dtype)
    position[:, 0] = torch.arange(24, device=device, dtype=dtype) / 23
    return position
