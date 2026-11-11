"""实践二：固定已训练模型与 V，只替换末位查询的注意力权重。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from attention_model import SingleHeadAttention


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / 'results'
sys.path.insert(0, str(ROOT / 'week07'))
from data import prepare_series  # noqa: E402
from evaluation import regression_metrics  # noqa: E402


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict_three(model, x):
    """同次前向获取 A、V；三个方案只更换末行权重，共享 V 和预测层。"""
    original_prediction, details = model(x, return_details=True)
    original = details['A'][:, -1, :]             # (B, 24)，最后一个查询的权重
    value = details['V']                            # (B, 24, 16)，每个窗口自己的 V
    uniform = torch.full_like(original, 1.0 / original.shape[1])
    last = torch.zeros_like(original)
    last[:, -1] = 1.0
    weights = {'original': original, 'average': uniform, 'last_hour': last}
    summaries = {name: torch.bmm(w.unsqueeze(1), value).squeeze(1)
                 for name, w in weights.items()}
    predictions = {name: model.readout(z) for name, z in summaries.items()}
    assert torch.allclose(predictions['original'], original_prediction, atol=1e-6, rtol=1e-6)
    assert torch.allclose(summaries['average'], value.mean(dim=1), atol=1e-6, rtol=1e-6)
    assert torch.allclose(summaries['last_hour'], value[:, -1, :], atol=1e-6, rtol=1e-6)
    for weight in weights.values():
        assert torch.allclose(weight.sum(dim=1), torch.ones(len(weight)), atol=1e-6)
    return predictions, summaries, weights, original_prediction, value


def main():
    torch.set_num_threads(2)
    checkpoint = RESULTS / 'attention_best.pt'
    original_checks = RESULTS / 'checks.json'
    saved = json.loads(original_checks.read_text(encoding='utf-8'))
    original_hash = sha256(checkpoint)
    original_checks_hash = sha256(original_checks)
    _, groups, mean, std = prepare_series()
    val = groups['validation']
    assert np.isclose(mean, saved['train_mean']) and np.isclose(std, saved['train_std'])
    assert len(val['y']) == 2880
    sample = np.flatnonzero(val['target_index'] == saved['target_index'])
    if len(sample) != 1:
        raise ValueError('无法唯一定位实践一的验证窗口')
    idx = int(sample[0])
    assert str(val['target_time'][idx]) == saved['target_time']

    model = SingleHeadAttention()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}

    # 仅前向；所有样本由同一个模型、同一批验证目标产生预测。
    prediction_parts = {name: [] for name in ('original', 'average', 'last_hour')}
    with torch.no_grad():
        single = predict_three(model, val['x_tensor'][idx:idx + 1])
        predictions, summaries, weights, model_prediction, value = single
        single_row = {'target_index': int(val['target_index'][idx]),
                      'target_time': str(val['target_time'][idx]),
                      'y_true': float(val['y'][idx])}
        for name in prediction_parts:
            single_row[f'{name}_prediction'] = float(predictions[name].item() * std + mean)
        checks = {
            'target_time': single_row['target_time'],
            'original_prediction_difference_scaled': float((predictions['original'] - model_prediction).abs().max()),
            'average_z_difference': float((summaries['average'] - value.mean(dim=1)).abs().max()),
            'last_hour_z_difference': float((summaries['last_hour'] - value[:, -1, :]).abs().max()),
            'weight_sums': {name: float(w.sum()) for name, w in weights.items()},
            'original_last_hour_weight': float(weights['original'][0, -1]),
            'z_difference_from_original_l2': {name: float(torch.linalg.vector_norm(z - summaries['original']))
                                              for name, z in summaries.items()},
            'prediction_difference_from_original_raw': {name: float((predictions[name] - model_prediction).item() * std)
                                                         for name in prediction_parts},
        }
        for xb in val['x_tensor'].split(256):
            batch_predictions, _, _, _, _ = predict_three(model, xb)
            for name, prediction in batch_predictions.items():
                prediction_parts[name].append(prediction.numpy().reshape(-1) * std + mean)

    # 精确比较每个参数与磁盘文件，证明实验没有更新模型或覆盖实践一记录。
    checks['parameters_unchanged'] = all(torch.equal(before[name], tensor)
                                          for name, tensor in model.state_dict().items())
    checks['checkpoint_sha256_unchanged'] = sha256(checkpoint) == original_hash
    checks['practice_one_checks_sha256_unchanged'] = sha256(original_checks) == original_checks_hash
    assert checks['parameters_unchanged'] and checks['checkpoint_sha256_unchanged']
    assert checks['practice_one_checks_sha256_unchanged']

    rows, metrics = [], []
    for name, parts in prediction_parts.items():
        predicted = np.concatenate(parts)
        assert len(predicted) == len(val['target_time']) == len(val['y'])
        stats = regression_metrics(val['y'], predicted)
        metrics.append({'scheme': name, 'n_samples': len(predicted), **stats})
        rows.append(pd.DataFrame({'scheme': name, 'target_index': val['target_index'],
                                  'target_time': val['target_time'], 'y_true': val['y'],
                                  'y_pred': predicted}))
    predictions_frame = pd.concat(rows, ignore_index=True)
    assert not predictions_frame.duplicated(['scheme', 'target_index']).any()
    original_metric = next(row for row in metrics if row['scheme'] == 'original')
    previous = next(row for row in saved['metrics'] if row['model'] == 'single_head_attention')
    assert np.isclose(original_metric['mae'], previous['mae'], atol=1e-5)
    assert np.isclose(original_metric['rmse'], previous['rmse'], atol=1e-5)

    pd.DataFrame([single_row]).to_csv(RESULTS / 'weight_single_window.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(metrics).to_csv(RESULTS / 'weight_validation_metrics.csv', index=False, encoding='utf-8-sig')
    predictions_frame.to_csv(RESULTS / 'weight_validation_predictions.csv', index=False, encoding='utf-8-sig')
    (RESULTS / 'weight_checks.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'single_window': single_row, 'checks': checks, 'metrics': metrics}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
