"""把成功率、最终评估第一局路径和真实更新记录放在一起。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from learning import OUT


def plot_results(records, board, route, example, train_seed, eval_seed):
    fig, (chart, grid) = plt.subplots(1, 2, figsize=(11, 5.6))
    fig.subplots_adjust(bottom=.26, top=.84, wspace=.22)
    chart.set_title("Success rate (%)   /   100 games per group", pad=14)
    chart.set_axisbelow(True)
    chart.grid(axis="y", alpha=.22)
    for offset, column, color, label in [
        (-.18, 1, "#95bbd6", "Training (last 100)"),
        (.18, 2, "#08786b", "Evaluation"),
    ]:
        ids = [i for i, row in enumerate(records) if row[column] != ""]
        bars = chart.bar([i + offset for i in ids], [records[i][column] for i in ids],
                         width=.34, color=color, label=label)
        chart.bar_label(bars, padding=3)
    chart.set_xticks(range(4), ["Random", "100", "500", "1,000"])
    chart.set_xlabel("Training episodes")
    chart.set_ylim(0, 122)
    chart.legend(loc="upper left", frameon=False)
    chart.spines[["top", "right"]].set_visible(False)

    grid.set_title("Final evaluation   /   first game", pad=14)
    grid.set(xlim=(0, 4), ylim=(4, 0), aspect="equal")
    grid.axis("off")
    colors = dict(S="#b4e3ca", F="#e3f0fa", H="#34445b", G="#fcd485")
    for i, tile in enumerate(board.flat):
        x, y = i % 4, i // 4
        grid.add_patch(Rectangle((x, y), 1, 1, fc=colors[tile], ec="white", lw=2))
        grid.text(x+.1, y+.23, f"{i} {tile}", color="white" if tile == "H" else "#243653")
    for a, b in zip(route, route[1:]):
        grid.annotate("", xy=(b%4+.5, b//4+.55), xytext=(a%4+.5, a//4+.55),
                      arrowprops=dict(arrowstyle="-|>", color="#08786b", lw=2.5))
    grid.text(.5, -.085, "S start   /   F ice   /   H hole   /   G goal",
              transform=grid.transAxes, ha="center")
    ep, step, state, action, nxt, reward, _, _, old, target, new = example
    direction = ("left", "down", "right", "up")[action]
    fig.text(.5, .11, f"Seeds: training {train_seed}, evaluation {eval_seed}    |    Exploration: training 40%, evaluation 0% after training", ha="center")
    fig.text(.5, .05, f"Episode {ep}, step {step}:   {state} --{direction}--> {nxt}    |    reward {reward:g}    |    old Q {old:g}    target {target:g}    new Q {new:g}", ha="center")
    fig.savefig(OUT / "lake.png", dpi=140)
    plt.close(fig)

