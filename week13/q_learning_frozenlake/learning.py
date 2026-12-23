"""两种环境共用的单步 Q-learning 和日志格式。"""
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
FIELDS = ["episode", "step", "state", "action", "next_state", "reward",
          "terminated", "truncated", "old", "target", "new"]


def update(q, state, action, next_state, reward, terminated):
    old = q[state, action]
    # 超时仍有后续价值。只有真正到达宝箱、冰洞或终点才停止折算。
    target = reward if terminated else reward + 0.9 * q[next_state].max()
    q[state, action] += 0.5 * (target - old)
    return old, target, q[state, action]


def greedy(values, rng):
    # 并列最大时等概率抽取，避免全零时总是向左。
    return int(rng.choice(np.flatnonzero(values == values.max())))


def save_csv(name, columns, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)

