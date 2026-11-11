"""实践三：同一窗口交换历史油温，检查简化位置编码的作用。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from attention_model import SingleHeadAttention
from position_encoding import simple_position_encoding

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / 'results'
sys.path.insert(0, str(ROOT / 'week07'))
from data import prepare_series  # noqa: E402


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    checkpoint = RESULTS / 'attention_best.pt'
    old_checks = RESULTS / 'checks.json'
    saved = json.loads(old_checks.read_text(encoding='utf-8'))
    original_hash, checks_hash = sha256(checkpoint), sha256(old_checks)
    frame, groups, mean, std = prepare_series()
    validation = groups['validation']
    matches = np.flatnonzero(validation['target_index'] == saved['target_index'])
    if len(matches) != 1 or not np.isclose(mean, saved['train_mean']) or not np.isclose(std, saved['train_std']):
        raise ValueError('实践一的窗口或训练统计量不匹配')
    idx = int(matches[0])
    target_index = int(validation['target_index'][idx])
    assert str(validation['target_time'][idx]) == saved['target_time']
    original = validation['x_tensor'][idx:idx + 1].clone()
    first, second = 2, 17  # 第 3 与第 18 小时；Python 使用零基下标。
    swapped = original.clone()
    swapped[:, first, :], swapped[:, second, :] = original[:, second, :].clone(), original[:, first, :].clone()
    assert not torch.equal(original[:, first, :], original[:, second, :])
    assert torch.equal(original[:, -1, :], swapped[:, -1, :])
    mask = torch.ones(24, dtype=torch.bool); mask[[first, second]] = False
    assert torch.equal(original[:, mask, :], swapped[:, mask, :])

    model = SingleHeadAttention()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    before = {name: param.detach().clone() for name, param in model.state_dict().items()}
    position = simple_position_encoding(device=original.device, dtype=original.dtype)
    position_before = position.clone()
    assert position.shape == (24, 16)
    assert torch.equal(position[:, 0], torch.arange(24, dtype=position.dtype) / 23)
    assert torch.count_nonzero(position[:, 1:]) == 0

    results = {}
    with torch.no_grad():
        for scenario, position_arg in (('no_position', None), ('with_position', position)):
            for order, x in (('original', original), ('swapped', swapped)):
                pred, detail = model(x, return_details=True, position=position_arg)
                results[(scenario, order)] = {'prediction': pred, **detail}

    plain, shuffled = results[('no_position', 'original')], results[('no_position', 'swapped')]
    # 权重跟随内容置换；末位查询不变，聚合向量仅有浮点误差。
    a, b = plain['A'][0, -1], shuffled['A'][0, -1]
    permuted = a.clone(); permuted[first], permuted[second] = a[second].clone(), a[first].clone()
    assert torch.allclose(plain['Q'][:, -1], shuffled['Q'][:, -1], atol=1e-7, rtol=1e-6)
    assert torch.allclose(b, permuted, atol=1e-6, rtol=1e-6)
    assert torch.allclose(plain['Z'][:, -1], shuffled['Z'][:, -1], atol=1e-6, rtol=1e-6)
    parameters_unchanged = all(torch.equal(before[name], param) for name, param in model.state_dict().items())
    position_unchanged = torch.equal(position, position_before)
    checkpoint_unchanged = sha256(checkpoint) == original_hash
    checks_unchanged = sha256(old_checks) == checks_hash
    assert parameters_unchanged and position_unchanged and checkpoint_unchanged and checks_unchanged

    original_values = validation['X'][idx]
    comparison, weights, vectors = [], [], []
    for scenario in ('no_position', 'with_position'):
        a_result = results[(scenario, 'original')]
        b_result = results[(scenario, 'swapped')]
        raw_a = float(a_result['prediction'].item() * std + mean)
        raw_b = float(b_result['prediction'].item() * std + mean)
        z_a, z_b = a_result['Z'][0, -1], b_result['Z'][0, -1]
        comparison.append({'scenario': scenario, 'original_prediction': raw_a, 'swapped_prediction': raw_b,
                           'prediction_difference_swapped_minus_original': raw_b - raw_a,
                           'z_max_absolute_difference': float((z_b - z_a).abs().max()),
                           'z_l2_difference': float(torch.linalg.vector_norm(z_b - z_a))})
        for order, r in (('original', a_result), ('swapped', b_result)):
            for j in range(24):
                weights.append({'scenario': scenario, 'order': order, 'hour': j + 1,
                                'target_time': saved['target_time'],
                                'input_time': str(frame['date'].iloc[target_index - 24 + j]),
                                'last_query_weight': float(r['A'][0, -1, j])})
            for j in range(16):
                vectors.append({'scenario': scenario, 'order': order, 'component': j,
                                'z_last': float(r['Z'][0, -1, j])})

    details = {'target_time': saved['target_time'], 'target_index': target_index,
               'swapped_positions_one_based': [first + 1, second + 1],
               'swapped_times': [str(frame['date'].iloc[target_index - 24 + j]) for j in (first, second)],
               'original_temperatures': [float(original_values[j]) for j in (first, second)],
               'swapped_temperatures': [float(original_values[j]) for j in (second, first)],
               'position_values': [float(position[j, 0]) for j in (first, second)],
               'no_position_last_query_max_difference': float((plain['Q'][:, -1] - shuffled['Q'][:, -1]).abs().max()),
               'no_position_permuted_weights_max_difference': float((b - permuted).abs().max()),
               'position_unchanged_after_swap': position_unchanged, 'parameters_unchanged': parameters_unchanged,
               'checkpoint_sha256_unchanged': checkpoint_unchanged, 'practice_one_checks_sha256_unchanged': checks_unchanged,
               'comparison': comparison}
    pd.DataFrame(comparison).to_csv(RESULTS / 'position_comparison.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(weights).to_csv(RESULTS / 'position_attention_weights.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(vectors).to_csv(RESULTS / 'position_last_vectors.csv', index=False, encoding='utf-8-sig')
    (RESULTS / 'position_checks.json').write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
