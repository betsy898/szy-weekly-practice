"""沿用 ETTh1 时间划分，并定位第八周用过的验证窗口。"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from week07.data import prepare_series, train_loader  # noqa: E402


WEEK08_CHECKS = ROOT / "week08" / "results" / "checks.json"


def load_experiment_data():
    frame, groups, mean, std = prepare_series(window_size=24, limit=14_400)
    reference = json.loads(WEEK08_CHECKS.read_text(encoding="utf-8"))
    validation = groups["validation"]
    matches = np.flatnonzero(validation["target_index"] == reference["target_index"])
    if len(matches) != 1:
        raise ValueError("无法唯一定位第八周验证窗口")

    row = int(matches[0])
    target_index = int(validation["target_index"][row])
    window = {
        "row": row,
        "target_index": target_index,
        "window_start": str(frame["date"].iloc[target_index - 24]),
        "window_end": str(frame["date"].iloc[target_index - 1]),
        "target_time": str(validation["target_time"][row]),
        "actual_ot": float(validation["y"][row]),
    }
    for field in ("window_start", "window_end", "target_time"):
        if window[field] != reference[field]:
            raise ValueError(f"第八周窗口不一致：{field}")
    np.testing.assert_allclose(
        [mean, std], [reference["train_mean"], reference["train_std"]], rtol=0, atol=1e-10
    )
    return groups, mean, std, window
