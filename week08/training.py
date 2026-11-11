"""训练单头模型，并保留第一批的梯度与更新观察。"""
import copy
import torch
from torch import nn


def train(model, train_group, val_group, loader, evaluate, epochs=40):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0)
    loss_fn = nn.MSELoss()
    best_loss, best_epoch, best_state = float('inf'), None, None
    history, first_batch = [], None
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            before = model.value.weight.detach().clone() if first_batch is None else None
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if first_batch is None:
                norms = {name: float(getattr(model, name).weight.grad.norm()) for name in ('query', 'key', 'value')}
                assert all(v > 0 for v in norms.values())
                unchanged = torch.equal(before, model.value.weight.detach())
            optimizer.step()
            if first_batch is None:
                first_batch = {'gradient_norms': norms, 'value_unchanged_after_backward': unchanged,
                               'value_changed_after_step': not torch.equal(before, model.value.weight.detach())}
                assert unchanged and first_batch['value_changed_after_step']
        train_mse = evaluate(model, train_group)
        val_mse = evaluate(model, val_group)
        history.append({'epoch': epoch, 'train_mse': train_mse, 'val_mse': val_mse})
        if val_mse < best_loss:
            best_loss, best_epoch = val_mse, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history, best_epoch, best_loss, first_batch
