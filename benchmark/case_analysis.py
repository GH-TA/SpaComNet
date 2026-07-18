"""
case_analysis.py — SpaComNet CASE 分析
=======================================
对单个样本做深入的通讯预测案例分析：
  1. 加载模型预测 + 真实标签
  2. 识别「新发现通讯」— 模型高分但不在训练集中的边
  3. 空间可视化（组织切片 + 通讯箭头/连线）
  4. 配体-受体对匹配（最可能介导通讯的 L-R 对）
  5. 与已知 ground truth 对比验证

用法:
    python benchmark/case_analysis.py                                    # A1 默认
    python benchmark/case_analysis.py --sample A4                        # 指定样本
    python benchmark/case_analysis.py --top_n 20 --top_lr 10             # 显示更多
    python benchmark/case_analysis.py --no_viz                           # 只输出文本
"""
import os
import sys
import io
import json
import argparse
import warnings
warnings.filterwarnings("ignore")

# Windows GBK 编码修复
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
import scipy.sparse as sp
from collections import defaultdict

# 路径设置
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

# ==================== 配置 ====================
SAMPLE_CONFIGS = {
    'A1': {'split': 'benchmark_splits/GSE158704/GSM4797916_A1',
           'result': 'benchmark_results/GSE158704/GSM4797916_A1/spacomnet',
           'dataset': 'GSE158704', 'sample': 'GSM4797916_A1'},
    'A2': {'split': 'benchmark_splits/GSE158704/GSM4797917_A2',
           'result': 'benchmark_results/GSE158704/GSM4797917_A2/spacomnet',
           'dataset': 'GSE158704', 'sample': 'GSM4797917_A2'},
    'A3': {'split': 'benchmark_splits/GSE158704/GSM4797918_A3',
           'result': 'benchmark_results/GSE158704/GSM4797918_A3/spacomnet',
           'dataset': 'GSE158704', 'sample': 'GSM4797918_A3'},
    'A4': {'split': 'benchmark_splits/GSE158704/GSM4797919_A4',
           'result': 'benchmark_results/GSE158704/GSM4797919_A4/spacomnet',
           'dataset': 'GSE158704', 'sample': 'GSM4797919_A4'},
    'Visium': {'split': 'benchmark_splits/GSE299573/GSM9040999_square',
              'result': 'benchmark_results/GSE299573/GSM9040999_square/spacomnet',
              'dataset': 'GSE299573', 'sample': 'GSM9040999_square'},
}

OUTPUT_DIR = os.path.join(ROOT, 'benchmark_reports', 'case_study')


def load_data(cfg):
    """加载一个样本的所有数据"""
    split_dir = os.path.join(ROOT, cfg['split'])
    result_dir = os.path.join(ROOT, cfg['result'])

    print(f"\n{'='*60}")
    print(f"加载样本: {cfg['sample']}")
    print(f"{'='*60}")

    # 1. 模型预测
    pred_path = os.path.join(result_dir, 'predictions.npz')
    preds = np.load(pred_path, allow_pickle=True)
    adj_pred = preds['adj_pred'].astype(np.float64)
    print(f"  预测矩阵: {adj_pred.shape}, 范围 [{adj_pred.min():.4f}, {adj_pred.max():.4f}]")

    # 2. Ground truth 划分
    split = np.load(os.path.join(split_dir, 'split.npz'), allow_pickle=True)
    train_pos = split['train_edges_pos']
    val_pos = split['val_edges_pos']
    test_pos = split['test_edges_pos']
    test_neg = split['test_edges_neg']
    val_neg = split['val_edges_neg']

    # 3. 构建正边集（所有已知通讯）
    all_pos = set()
    for edges in [train_pos, val_pos, test_pos]:
        for i, j in edges:
            all_pos.add((int(i), int(j)))
            all_pos.add((int(j), int(i)))  # 无向
    print(f"  已知通讯: {len(all_pos)//2} 条 (train: {len(train_pos)}, val: {len(val_pos)}, test: {len(test_pos)})")

    # 4. 特征
    feats = np.load(os.path.join(split_dir, 'features.npz'), allow_pickle=True)
    expression = feats['expression']  # [N, G]
    coords = feats['coords']          # [N, 2]
    gene_names = [str(g) for g in feats['gene_names']]
    barcodes = [str(b) for b in feats['cell_barcodes']]
    N = expression.shape[0]
    print(f"  细胞数: {N}, 基因数: {expression.shape[1]}")

    # 5. L-R 对
    lr_path = os.path.join(split_dir, 'lr_pairs.csv')
    lr_pairs = []
    if os.path.exists(lr_path):
        lr_df = pd.read_csv(lr_path)
        lr_pairs = [(str(p).split('_')[0], str(p).split('_')[1]) for p in lr_df['lr_pair']]
        print(f"  L-R 配对: {len(lr_pairs)} 对 (本样本有效)")
    else:
        # 尝试加载全部 human L-R
        lr_full = os.path.join(ROOT, 'Dataset', 'L_R_file', 'human_lr_pair.txt')
        if os.path.exists(lr_full):
            lr_df = pd.read_csv(lr_full, sep='\t')
            gene_set = set(gene_names)
            for _, row in lr_df.iterrows():
                pair = str(row['lr_pair'])
                if '_' in pair:
                    g1, g2 = pair.split('_', 1)
                    if g1 in gene_set and g2 in gene_set:
                        lr_pairs.append((g1, g2))
        print(f"  L-R 配对: {len(lr_pairs)} 对 (从全数据库筛选)")

    # 6. 验证指标
    with open(os.path.join(result_dir, 'metrics.json')) as f:
        metrics = json.load(f)
    print(f"  ROC={metrics['roc_auc']:.4f}, AP={metrics['average_precision']:.4f}, P@10={metrics['precision_at_10']}")

    return {
        'cfg': cfg,
        'adj_pred': adj_pred,
        'train_pos': train_pos, 'val_pos': val_pos, 'test_pos': test_pos,
        'test_neg': test_neg, 'val_neg': val_neg,
        'all_pos': all_pos,
        'expression': expression,
        'coords': coords,
        'gene_names': gene_names,
        'barcodes': barcodes,
        'lr_pairs': lr_pairs,
        'metrics': metrics,
        'N': N,
    }


def find_novel_communications(data, top_n=50):
    """
    找模型「新发现」的通讯：
    - 高分预测但不在任何已知正边中
    - 排除自环
    """
    adj_pred = data['adj_pred']
    all_pos = data['all_pos']
    N = data['N']

    print(f"\n{'─'*50}")
    print(f"🔍 搜索新发现通讯 (top {top_n})...")

    # 取上三角（无向）
    triu_indices = np.triu_indices(N, k=1)
    scores = adj_pred[triu_indices]
    rows = triu_indices[0]
    cols = triu_indices[1]

    # 排序
    sorted_idx = np.argsort(scores)[::-1]

    novel_edges = []
    for idx in sorted_idx:
        i, j = int(rows[idx]), int(cols[idx])
        score = scores[idx]
        if (i, j) not in all_pos and (j, i) not in all_pos:
            novel_edges.append((i, j, float(score)))
        if len(novel_edges) >= top_n:
            break

    # 也看看已知通讯中高分的有多少
    known_scores = []
    known_edges_set = set()
    for i, j in all_pos:
        if i < j:
            known_scores.append(adj_pred[i, j])
            known_edges_set.add((i, j))

    known_scores = sorted(known_scores, reverse=True)

    print(f"  新发现通讯 Top-{top_n} 得分范围: [{novel_edges[-1][2]:.4f}, {novel_edges[0][2]:.4f}]")
    print(f"  已知通讯得分范围: [{min(known_scores):.4f}, {max(known_scores):.4f}]")
    print(f"  已知通讯中位数: {np.median(known_scores):.4f}")

    # 新发现 vs 已知的得分分布对比
    novel_scores_list = [e[2] for e in novel_edges]
    overlap = sum(1 for s in novel_scores_list if s > np.median(known_scores))
    print(f"  新发现中 {overlap}/{top_n} 条得分 > 已知通讯中位数 "
          f"({'✅ 质量高' if overlap > top_n//2 else '⚠️ 质量一般'})")

    return novel_edges, known_scores


def analyze_lr_pairs(data, edges, top_lr=15):
    """
    对于给定边，分析最可能介导通讯的配体-受体对。
    基于: ligand 在源细胞高表达 × receptor 在目标细胞高表达
    """
    expression = data['expression']
    gene_names = data['gene_names']
    lr_pairs = data['lr_pairs']

    print(f"\n{'─'*50}")
    print(f"🧬 配体-受体分析 (top {top_lr} 对)...")

    # 建立基因名到索引的映射
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    # 聚合所有边的 L-R 得分
    lr_scores = defaultdict(float)

    for i, j, pred_score in edges:
        expr_i = expression[i]  # source
        expr_j = expression[j]  # target

        for ligand, receptor in lr_pairs:
            if ligand not in gene_to_idx or receptor not in gene_to_idx:
                continue
            li = gene_to_idx[ligand]
            ri = gene_to_idx[receptor]
            # L-R 通讯强度 ≈ ligand_src × receptor_tgt
            lr_strength = float(expr_i[li] * expr_j[ri])
            if lr_strength > 0:
                lr_scores[(ligand, receptor)] += lr_strength * pred_score

    # 排序
    top = sorted(lr_scores.items(), key=lambda x: x[1], reverse=True)[:top_lr]

    print(f"\n  {'配体':<20} {'受体':<20} {'累计得分':>10}")
    print(f"  {'─'*20} {'─'*20} {'─'*10}")
    for (ligand, receptor), score in top:
        print(f"  {ligand:<20} {receptor:<20} {score:>10.1f}")

    return top


def visualize_case(data, novel_edges, top_lr, output_name='case_a1'):
    """
    生成 CASE 分析图：
    1. 组织上标注新发现通讯 (箭头)
    2. 得分分布对比 (已知 vs 新发现)
    3. Top L-R 对柱状图
    """
    coords = data['coords']
    adj_pred = data['adj_pred']
    all_pos = data['all_pos']
    N = data['N']
    cfg = data['cfg']

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 图 1: 组织切片 + 通讯 ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 1a: 组织散点图 + 新发现通讯
    ax = axes[0]
    # 绘制所有细胞位置
    ax.scatter(coords[:, 0], coords[:, 1], c='lightgray', s=5, alpha=0.6, zorder=1)

    # 绘制新发现通讯箭头 (top 15 用红色粗线, 其余用橙色细线)
    top_show = min(15, len(novel_edges))
    for rank, (i, j, score) in enumerate(novel_edges[:top_show]):
        xi, yi = coords[i]
        xj, yj = coords[j]
        color = plt.cm.Reds(0.4 + 0.6 * (1 - rank / top_show))
        lw = 2.5 * (1 - rank / top_show * 0.6)
        ax.plot([xi, xj], [yi, yj], color=color, linewidth=lw, alpha=0.7, zorder=3)

    # 高亮源和目标细胞
    src_cells = set()
    tgt_cells = set()
    for i, j, _ in novel_edges[:top_show]:
        src_cells.add(i)
        tgt_cells.add(j)
    for cells, color, label in [(src_cells, '#2E86AB', '发送细胞'), (tgt_cells, '#D64933', '接收细胞')]:
        cx = [coords[c][0] for c in cells]
        cy = [coords[c][1] for c in cells]
        ax.scatter(cx, cy, c=color, s=40, edgecolors='white', linewidth=0.5, zorder=2, label=label)

    ax.set_title(f"SpaComNet 新发现通讯 (Top {top_show})  —  {cfg['sample']}", fontsize=13, fontweight='bold')
    ax.set_xlabel('X (空间坐标)')
    ax.set_ylabel('Y (空间坐标)')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_aspect('equal')

    # 1b: 得分分布对比
    ax = axes[1]
    # 采样负边得分
    rng = np.random.RandomState(42)
    triu = np.triu_indices(N, k=1)
    all_triu = set(zip(triu[0], triu[1]))
    neg_candidates = [(i, j) for i, j in all_triu if (i, j) not in all_pos]
    neg_sample = rng.choice(len(neg_candidates), min(5000, len(neg_candidates)), replace=False)
    neg_scores = [adj_pred[neg_candidates[i][0], neg_candidates[i][1]] for i in neg_sample]

    # 已知通讯得分
    pos_scores = []
    for i, j in all_pos:
        if i < j:
            pos_scores.append(adj_pred[i, j])

    novel_scores = [e[2] for e in novel_edges[:50]]

    bins = np.linspace(0.2, 1.0, 40)
    ax.hist(neg_scores, bins=bins, alpha=0.5, label=f'非通讯边 (n={len(neg_scores)})', color='gray')
    ax.hist(pos_scores, bins=bins, alpha=0.6, label=f'已知通讯边 (n={len(pos_scores)})', color='steelblue')
    ax.hist(novel_scores, bins=bins, alpha=0.9, label=f'新发现通讯 (n={len(novel_scores)})', color='#D64933')

    ax.axvline(x=np.median(pos_scores), color='steelblue', linestyle='--', linewidth=1.5, label=f'已知中位数={np.median(pos_scores):.3f}')
    ax.set_xlabel('预测得分')
    ax.set_ylabel('频数')
    ax.set_title('通讯预测得分分布', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8)

    plt.tight_layout()
    path1 = os.path.join(OUTPUT_DIR, f'{output_name}_spatial.png')
    fig.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ 图 1 已保存: {path1}")

    # --- 图 2: Top L-R 对 + 新发现通讯得分排名 ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 2a: L-R 对
    ax = axes[0]
    if top_lr:
        names = [f'{l} → {r}' for (l, r), _ in top_lr[:12]]
        scores = [s for _, s in top_lr[:12]]
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(names)))
        ax.barh(range(len(names)), scores, color=colors, edgecolor='white')
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel('累计通讯强度得分')
        ax.set_title('Top 配体-受体对 (新发现通讯)', fontsize=13, fontweight='bold')
        ax.invert_yaxis()

    # 2b: 新发现通讯得分排名
    ax = axes[1]
    top_30 = novel_edges[:30]
    scores_rank = [e[2] for e in top_30]
    ax.bar(range(len(scores_rank)), scores_rank, color='#D64933', alpha=0.8, edgecolor='white')
    ax.axhline(y=np.median(pos_scores), color='steelblue', linestyle='--',
               linewidth=1.5, label=f'已知通讯中位数={np.median(pos_scores):.3f}')
    ax.set_xlabel('排名')
    ax.set_ylabel('预测得分')
    ax.set_title(f'Top 30 新发现通讯得分  —  {cfg["sample"]}', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)

    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, f'{output_name}_lr_ranking.png')
    fig.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 图 2 已保存: {path2}")


def generate_report(data, novel_edges, top_lr):
    """生成文本报告"""
    cfg = data['cfg']
    metrics = data['metrics']

    report_path = os.path.join(OUTPUT_DIR, f'case_report_{cfg["sample"]}.md')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    lines = []
    lines.append(f"# SpaComNet CASE 分析报告 — {cfg['sample']}")
    lines.append("")
    lines.append(f"## 基本信息")
    lines.append(f"")
    lines.append(f"| 项目 | 值 |")
    lines.append(f"|------|-----|")
    lines.append(f"| 数据集 | {cfg['dataset']} |")
    lines.append(f"| 样本 | {cfg['sample']} |")
    lines.append(f"| 细胞数 | {data['N']} |")
    lines.append(f"| 基因数 | {len(data['gene_names'])} |")
    lines.append(f"| 已知通讯边 | {len(data['all_pos'])//2} |")
    lines.append(f"| ROC AUC | {metrics['roc_auc']:.4f} |")
    lines.append(f"| Average Precision | {metrics['average_precision']:.4f} |")
    lines.append(f"| Precision@10 | {metrics['precision_at_10']} |")
    lines.append(f"")

    lines.append(f"## Top 10 新发现通讯")
    lines.append(f"")
    lines.append(f"| 排名 | 源细胞 | 目标细胞 | 预测得分 |")
    lines.append(f"|:----:|:------:|:--------:|:--------:|")
    for rank, (i, j, score) in enumerate(novel_edges[:10], 1):
        lines.append(f"| {rank} | {i} | {j} | {score:.4f} |")
    lines.append(f"")

    lines.append(f"## Top 配体-受体对")
    lines.append(f"")
    lines.append(f"| 排名 | 配体 | 受体 | 累计得分 |")
    lines.append(f"|:----:|:-----|:-----|:--------:|")
    for rank, ((ligand, receptor), score) in enumerate(top_lr[:15], 1):
        lines.append(f"| {rank} | {ligand} | {receptor} | {score:.1f} |")
    lines.append(f"")

    lines.append(f"## 图表")
    lines.append(f"")
    lines.append(f"![空间可视化](case_{cfg['sample'].lower()}_spatial.png)")
    lines.append(f"![LR分析](case_{cfg['sample'].lower()}_lr_ranking.png)")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"\n  ✅ 报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(description='SpaComNet CASE 分析')
    parser.add_argument('--sample', type=str, default='A1',
                        help='样本名 (A1/A2/A3/A4/Visium)')
    parser.add_argument('--top_n', type=int, default=50,
                        help='新发现通讯数量 (默认 50)')
    parser.add_argument('--top_lr', type=int, default=15,
                        help='Top L-R 对数量 (默认 15)')
    parser.add_argument('--no_viz', action='store_true',
                        help='跳过可视化，只输出文本')
    args = parser.parse_args()

    cfg = SAMPLE_CONFIGS.get(args.sample)
    if cfg is None:
        print(f"❌ 未知样本: {args.sample}，可选: {list(SAMPLE_CONFIGS.keys())}")
        return

    # 1. 加载数据
    data = load_data(cfg)

    # 2. 找新发现通讯
    novel_edges, known_scores = find_novel_communications(data, top_n=args.top_n)

    # 3. L-R 分析
    top_lr = analyze_lr_pairs(data, novel_edges, top_lr=args.top_lr)

    # 4. 可视化
    if not args.no_viz:
        visualize_case(data, novel_edges, top_lr, output_name=f'case_{cfg["sample"].lower()}')

    # 5. 报告
    generate_report(data, novel_edges, top_lr)

    print(f"\n{'='*60}")
    print(f"✅ CASE 分析完成 — {cfg['sample']}")
    print(f"   输出目录: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
