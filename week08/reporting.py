"""实践一的路径图、热图与训练曲线。"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

RESULTS = Path(__file__).parent / 'results'
plt.rcParams['font.sans-serif'] = ['Noto Sans SC', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def diagram(kind, start, last, target):
    fig, ax = plt.subplots(figsize=(15, 5.8), facecolor='#f7f9fc')
    ax.set(xlim=(0, 15), ylim=(0, 6)); ax.axis('off')
    def box(x, y, text, color='#e9eff7', edge='#607b9e'):
        ax.text(x, y, text, ha='center', va='center', fontsize=11, linespacing=1.5,
                bbox=dict(boxstyle='round,pad=0.6', facecolor=color, edgecolor=edge, linewidth=1.4))
    def arrow(x1, y1, x2, y2, color='#526174', style='->'):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,mutation_scale=15,
                                     color=color, linewidth=1.8))
    if kind == 'lstm':
        box(1.1,1.0,'第 1 小时\n输入 x1'); box(3.4,2.5,'LSTM\n第 1 步')
        box(7.0,2.5,'LSTM\n第 2–23 步'); box(10.7,2.5,'LSTM\n第 24 步')
        box(10.7,0.7,'第 24 小时\n输入 x24'); box(13.5,2.5,'线性预测层\n第 25 小时预测', '#e1f2e8', '#428364')
        arrow(1.7,1.2,2.8,2.0); arrow(10.7,1.2,10.7,1.9); arrow(11.6,2.5,12.4,2.5)
        ax.text(12,2.72,'h24',ha='center',color='#3c78a8',fontsize=10)
        for y, color, label in [(3.15,'#3c78a8','隐藏状态 h'),(3.75,'#b76b3b','细胞状态 c')]:
            arrow(4.1,y,6.2,y,color); arrow(7.8,y,9.9,y,color)
            # 将两条状态轨迹连接到每个 LSTM 节点，表示状态交给下一步。
            ax.plot([3.4,3.4,4.1],[2.85,y,y], color=color, linewidth=1.4)
            ax.plot([6.2,7.0,7.0],[y,y,2.85], color=color, linewidth=1.4)
            ax.plot([7.0,7.0,7.8],[2.85,y,y], color=color, linewidth=1.4)
            ax.plot([9.9,10.7,10.7],[y,y,2.85], color=color, linewidth=1.4)
            ax.text(5.1,y+0.18, f'{label}1 → 2',color=color,ha='center',fontsize=10)
            ax.text(8.85,y+0.18, f'{label}23 → 24',color=color,ha='center',fontsize=10)
        ax.text(7,4.9,'相邻时间步分别传递 h 和 c；预测层读取 h24',ha='center',fontsize=13,color='#314965')
    elif kind == 'attention':
        box(1.2,4.1,'第 1 小时\n输入 x1'); box(1.2,1.5,'第 24 小时\n输入 x24', '#fff1d5', '#d19427')
        box(4.0,4.7,'Key 路径\n生成 k1', '#e9efff', '#526dc4')
        box(4.0,3.2,'Value 路径\n生成 v1', '#e4f5ef', '#399276')
        box(4.0,1.3,'Query 查询\nq24', '#ffdda0', '#c56a08')
        box(7.7,4.5,'q24 与全部 24 个 K 匹配\n缩放分数 S → Softmax → 权重 A', '#e9efff', '#526dc4')
        box(7.7,2.3,'全部 24 个 V\n提供待汇总的内容', '#e4f5ef', '#399276')
        box(11.2,3.4,'Z24 = A[24,:] @ V\n加权汇总', '#f1eafa', '#8861a3')
        box(13.8,3.4,'线性预测层\n第 25 小时预测', '#e1f2e8', '#428364')
        arrow(1.9,4.3,2.9,4.7,'#526dc4'); arrow(1.9,3.9,2.9,3.2,'#399276')
        arrow(2,1.5,3.1,1.3,'#c56a08'); arrow(4.7,1.6,6.5,4.0,'#c56a08')
        arrow(4.9,4.7,6.0,4.5,'#526dc4'); arrow(4.9,3.2,6.4,2.3,'#399276')
        arrow(9.1,4.3,10.2,3.65,'#526dc4'); arrow(9.1,2.4,10.2,3.1,'#399276')
        arrow(12.1,3.4,12.9,3.4,'#526174')
        ax.text(7.7,5.5,'蓝色：Key 决定匹配   ·   绿色：Value 提供内容   ·   橙色：第 24 小时 Query',
                ha='center',fontsize=12,color='#314965')
    else:
        raise ValueError(f'未知路径图类型：{kind}')
    fig.suptitle(f'{kind.upper()}    窗口：{start} 至 {last}    |    预测目标：{target}', fontsize=13, color='#25374d')
    fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig(RESULTS / f'{kind}_path.png', dpi=160, facecolor=fig.get_facecolor()); plt.close(fig)


def heatmaps(scores, weights, target):
    fig, axes = plt.subplots(1,2,figsize=(15,6))
    for ax, matrix, title in zip(axes, (scores, weights), ('S：缩放点积分数','A：Softmax 权重')):
        im=ax.imshow(matrix,aspect='equal',cmap='viridis',origin='upper')
        ax.set_xticks(np.arange(24),np.arange(1,25)); ax.set_yticks(np.arange(24),np.arange(1,25))
        ax.set_xlabel('被查询小时'); ax.set_ylabel('查询小时'); ax.set_title(title)
        ax.add_patch(Rectangle((1.5,22.5),1,1,fill=False,edgecolor='red',linewidth=2))
        fig.colorbar(im,ax=ax)
    fig.suptitle(f'同一次前向：目标 {target}；红框为第24行第3列')
    fig.tight_layout(); fig.savefig(RESULTS/'scores_attention.png',dpi=150); plt.close(fig)


def loss_plot(history, best):
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot([r['epoch'] for r in history],[r['train_mse'] for r in history],label='训练 MSE')
    ax.plot([r['epoch'] for r in history],[r['val_mse'] for r in history],label='验证 MSE')
    ax.axvline(best,ls='--',color='black',label=f'最佳轮次 {best}')
    ax.set(xlabel='Epoch',ylabel='标准化目标 MSE'); ax.legend(); fig.tight_layout()
    fig.savefig(RESULTS/'loss_curves.png',dpi=150); plt.close(fig)
