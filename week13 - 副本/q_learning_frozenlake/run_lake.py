"""无打滑冰湖。分开训练和评估，避免评估消耗训练随机数。"""
import gymnasium as gym
import numpy as np

from learning import FIELDS, greedy, save_csv, update
from reporting import plot_results

TRAIN_SEED, EVAL_SEED = 42, 2026


def lake():
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)


def evaluate(q=None):
    env = lake()
    rng = np.random.default_rng(EVAL_SEED)
    wins, route = 0, []
    for episode in range(100):
        state, _ = env.reset(seed=EVAL_SEED if episode == 0 else None)
        path = [state]
        while True:
            action = int(rng.integers(4)) if q is None else greedy(q[state], rng)
            state, reward, done, timeout, _ = env.step(action)
            path.append(state)
            if done or timeout:
                wins += int(reward)
                break
        if episode == 0:
            route = path
    env.close()
    return wins, route


def main():
    baseline, _ = evaluate()
    records = [(0, "", baseline)]
    env = lake()
    rng = np.random.default_rng(TRAIN_SEED)
    q = np.zeros((16, 4))
    logs, wins = [], []
    for episode in range(1, 1001):
        state, _ = env.reset(seed=TRAIN_SEED if episode == 1 else None)
        step = 0
        while True:
            step += 1
            action = int(rng.integers(4)) if rng.random() < 0.4 else greedy(q[state], rng)
            nxt, reward, done, timeout, _ = env.step(action)
            values = update(q, state, action, nxt, reward, done)
            logs.append((episode, step, state, action, nxt, reward, done, timeout, *values))
            if done or timeout:
                wins.append(int(reward))
                break
            state = nxt
        if episode in (100, 500, 1000):
            # 评估只读取快照，回到训练时继续使用原表。
            count, route = evaluate(q.copy())
            records.append((episode, sum(wins[-100:]), count))
    board = env.unwrapped.desc.astype(str)
    env.close()
    save_csv("lake_steps.csv", FIELDS, logs)
    save_csv("success.csv", ["episodes", "train_wins_last_100", "eval_wins_100"], records)
    save_csv("route.csv", ["step", "state"], enumerate(route))
    save_csv("q_table.csv", ["left", "down", "right", "up"], q)
    example = next(row for row in logs if row[5] == 0 and row[-1] > row[-3])
    print(records, route, example)
    plot_results(records, board, route, example, TRAIN_SEED, EVAL_SEED)


if __name__ == "__main__":
    main()

