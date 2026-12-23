"""从格 1 连续向右，两局共用同一张 6×2 的表。"""
import numpy as np

from learning import FIELDS, save_csv, update


def move(state, action):
    next_state = state + (-1, 1)[action]
    reward = {0: 2, 5: 8}.get(next_state, 0)
    return next_state, reward, next_state in (0, 5)


def main():
    q = np.zeros((6, 2))
    rows = []
    for episode in (1, 2):
        state = 1
        for step in range(1, 5):
            nxt, reward, done = move(state, 1)
            values = update(q, state, 1, nxt, reward, done)
            rows.append((episode, step, state, 1, nxt, reward, done, False, *values))
            if done:
                break
            state = nxt
    assert len(rows) == 8
    np.testing.assert_allclose([rows[i][-1] for i in (2, 3, 6)], [0, 4, 1.8])
    save_csv("corridor.csv", FIELDS, rows)
    print(q)


if __name__ == "__main__":
    main()

