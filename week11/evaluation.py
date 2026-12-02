"""验证指标与原始行号对齐的逐条判别记录。"""

from sklearn.metrics import confusion_matrix, f1_score


def validation_metrics(data, predicted):
    true = data.y[data.val]
    tn, fp, fn, tp = confusion_matrix(true, predicted, labels=[0, 1]).ravel()
    return {"n_samples": len(true), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "positive_f1": float(f1_score(true, predicted, pos_label=1, zero_division=0))}


def changes_between(data, before, after):
    return [{"row": int(row), "actual": int(data.y[row]), "before": int(a), "after": int(b)}
            for row, a, b in zip(data.val, before, after) if a != b]
