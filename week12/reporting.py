"""把程序核对的路径、分数更新和四行对照写成 Markdown。"""

from pathlib import Path


REPORT = Path(__file__).resolve().parent / "results" / "tree_comparison.md"


def save_report(example_row, actual, features, trace, update, rows):
    lines = [
        "# Wine 决策树与梯度提升树对照", "",
        f"验证样本原始行号为 **{example_row}**，实际类别为 **{actual}**。"
        f"酒精含量为 `{features[0]:g}`，脯氨酸含量为 `{features[1]:g}`。", "",
        "## 单棵决策树的判断路径", "",
        "```text", trace["rules"].rstrip(), "```", "",
    ]
    for step in trace["path"]:
        branch = "左支" if step["operator"] == "<=" else "右支"
        lines.append(f"- 节点 {step['node']} 比较 `{step['feature']}`，"
                     f"`{step['value']:g} {step['operator']} {step['threshold']:.3f}`，走{branch}到节点 {step['next_node']}。")

    n0, n1 = trace["class_counts"]
    lines.extend([
        "", f"叶子 {trace['leaf_id']} 有 {n0} 条类别 0 与 {n1} 条类别 1 的训练样本，"
        f"正类概率为 `{n1}/{n0 + n1} = {trace['positive_probability']:.6f}`。", "",
        "## 提升树的第一轮分数更新", "",
        f"初始正类概率为 `{update['prior']:.6f}`，对应初始分数 `{update['initial_score']:.6f}`。"
        f"第 {example_row} 行在第一棵小树到达叶子 {update['leaf_id']}，该叶子的类别 0/1 训练计数为 "
        f"`{update['leaf_class_counts'][0]}/{update['leaf_class_counts'][1]}`。", "",
        f"叶子修正值为 `{update['correction']:+.6f}`。乘学习率 `{update['learning_rate']}` 后加到初始分数，"
        f"得到 `{update['updated_score']:.6f}`，经 sigmoid 得到正类概率 `{update['positive_probability']:.6f}`。", "",
        "## 四行验证对照", "",
        f"| 模型或轮数 | 第 {example_row} 行正类概率 | 第 {example_row} 行预测类别 | 验证集正类 F1 |",
        "|---|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(f"| {row['name']} | {row['probability']:.6f} | {row['prediction']} | {row['positive_f1']:.6f} |")
    lines.extend(["", "以下是各轮在验证集上预测为类别 1 的样本数。", ""])
    for row in rows[1:]:
        lines.append(f"- {row['name']}共 {row['tp'] + row['fp']} 条。")

    content = "\n".join(lines) + "\n"
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(content, encoding="utf-8")
    print(content)
