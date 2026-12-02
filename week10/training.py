"""训练单层编码器，按标准化验证 MSE 恢复最佳轮次。"""

from copy import deepcopy
from math import isfinite

import torch
from torch import nn

from week07.evaluation import full_mse


def train_encoder(model, loader, train_group, validation, epochs=40):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0)
    criterion = nn.MSELoss()
    best_mse, best_epoch, best_state = float("inf"), None, None
    history, gradients = [], {}
    for epoch in range(1, epochs + 1):
        model.train()
        for inputs, targets in loader:
            optimizer.zero_grad()
            prediction = model(inputs)
            if prediction.shape != targets.shape:
                raise ValueError("预测与目标形状必须一致，避免 MSE 发生广播")
            loss = criterion(prediction, targets)
            loss.backward()
            if not gradients:
                for name in ("attention.head1.query.weight", "readout.weight"):
                    parameter = model.get_parameter(name)
                    if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                        raise ValueError(f"缺少有效梯度：{name}")
                    gradients[name] = parameter.grad.norm().item()
            optimizer.step()

        train_mse = full_mse(model, train_group)
        val_mse = full_mse(model, validation)
        if not isfinite(train_mse) or not isfinite(val_mse):
            raise ValueError(f"第 {epoch} 轮出现非有限 MSE")
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})
        if val_mse < best_mse:  # 严格小于，同分保留较早轮次。
            best_mse, best_epoch = val_mse, epoch
            best_state = deepcopy(model.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:02d}/{epochs}: train MSE={train_mse:.6f}, validation MSE={val_mse:.6f}", flush=True)

    model.load_state_dict(best_state)
    return history, best_epoch, best_mse, gradients
