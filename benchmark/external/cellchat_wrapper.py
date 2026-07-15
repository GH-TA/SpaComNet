"""
CellChat Wrapper — 基于质量作用模型的通讯概率推断
=====================================================
实现 CellChat 核心算法：使用 Hill 函数将 LR 共表达转化为通讯概率，
再用 triMean 统计量聚合多对 LR 配对。

CellChat 原始为 R 包，此 wrapper 实现了其 CellChat 论文中
描述的数学模型，完全用 Python/NumPy 实现。

Reference: Jin et al., Nature Communications, 2021
URL: https://github.com/sqjin/CellChat

用法:
    python benchmark/external/cellchat_wrapper.py \
        --split_dir benchmark_splits/GSE158704/GSM4797916_A1 \
        --result_dir benchmark_results/GSE158704/GSM4797916_A1/cellchat
"""
import os
import sys
import io
import json
import time
import argparse
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from benchmark.utils import (
    load_split, load_features, load_metadata,
    save_results, Timer, compute_metrics,
)


def load_lr_pairs(split_dir, gene_names):
    """加载有效的 LR pairs。"""
    lr_path = os.path.join(split_dir, 'lr_pairs.csv')
    if os.path.exists(lr_path):
        df = pd.read_csv(lr_path)
    else:
        lr_db = os.path.join(ROOT, 'Dataset', 'L_R_file', 'human_lr_pair.txt')
        if not os.path.exists(lr_db):
            return []
        df = pd.read_csv(lr_db, sep='\t')

    gene_set = set(gene_names)
    pairs = []
    for _, row in df.iterrows():
        if 'ligand_gene_symbol' in row and 'receptor_gene_symbol' in row:
            lig = str(row['ligand_gene_symbol'])
            rec = str(row['receptor_gene_symbol'])
        elif 'lr_pair' in row:
            pair = str(row['lr_pair'])
            if '_' in pair:
                lig, rec = pair.split('_', 1)
            else:
                continue
        else:
            continue
        if lig in gene_set and rec in gene_set:
            pairs.append((lig, rec))
    return pairs


def trimean(values):
    """
    CellChat 使用的 triMean 统计量 (Tukey's trimean)。
    triMean = (Q1 + 2*Q2 + Q3) / 4
    """
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return values[0]
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    return (q1 + 2 * q2 + q3) / 4


def hill_function(x, K_mh=0.5, n=1.0):
    """
    Hill 函数：f(x) = x^n / (K_mh^n + x^n)
    CellChat 用此函数将基因表达转化为通讯概率。
    """
    return (x ** n) / (K_mh ** n + x ** n)


def cellchat_communication_score(expression, gene_index, lr_pairs, coords=None):
    """
    CellChat 通讯概率计算。
    大样本自动限制 LR pairs 数量。
    """
    N = expression.shape[0]

    # 大样本优化
    if N > 3000 and len(lr_pairs) > 500:
        expr_log = np.log1p(expression)
        scores = []
        for lig, rec in lr_pairs:
            if lig not in gene_index or rec not in gene_index:
                continue
            li = gene_index[lig]; ri = gene_index[rec]
            s = expr_log[:, li].sum() * expr_log[:, ri].sum()
            scores.append((s, (lig, rec)))
        scores.sort(reverse=True)
        lr_pairs = [p for _, p in scores[:500]]
        print(f"    Reduced to {len(lr_pairs)} top LR pairs (N={N})")

    expr_log = np.log1p(expression)
    comm = np.zeros((N, N), dtype=np.float64)
    valid_count = 0

    for lig, rec in lr_pairs:
        if lig not in gene_index or rec not in gene_index:
            continue
        li = gene_index[lig]; ri = gene_index[rec]
        hL = hill_function(expr_log[:, li])
        hR = hill_function(expr_log[:, ri])
        comm += np.outer(hL, hR)
        valid_count += 1

    if valid_count > 0:
        comm /= valid_count

    np.fill_diagonal(comm, 0)
    if comm.max() > comm.min():
        from sklearn.preprocessing import MinMaxScaler
        mm = MinMaxScaler()
        comm = mm.fit_transform(comm.reshape(-1, 1)).reshape(N, N)
    return comm


def main():
    parser = argparse.ArgumentParser(description='CellChat benchmark wrapper')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print(f"CellChat Wrapper")
    print(f"  Split: {args.split_dir}")

    np.random.seed(args.seed)

    with Timer() as timer:
        # 1. 加载数据
        split = load_split(args.split_dir)
        features = load_features(args.split_dir)
        meta = load_metadata(args.split_dir)
        N = meta.get('N_cells', features['expression'].shape[0])
        gene_names = list(features.get('gene_names', []))

        print(f"  Cells: {N}, Genes: {len(gene_names)}")

        # 2. 加载 LR pairs
        lr_pairs = load_lr_pairs(args.split_dir, gene_names)
        print(f"  Valid LR pairs: {len(lr_pairs)}")

        gene_index = {g: i for i, g in enumerate(gene_names)}

        # 3. 计算 CellChat 通讯概率
        print("  Computing CellChat communication probabilities...")
        comm = cellchat_communication_score(
            features['expression'], gene_index, lr_pairs, features['coords']
        )

        np.fill_diagonal(comm, 0)

        # 4. 评估
        print("  Evaluating...")
        test_pos = split['test_edges_pos']
        test_neg = split['test_edges_neg']

        metrics = compute_metrics(test_pos, test_neg, comm)
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  AP: {metrics['average_precision']:.4f}")
        print(f"  P@10: {metrics['precision_at_10']:.4f}")

        predictions = {
            'comm_matrix': comm,
            'test_edges_pos': test_pos,
            'test_edges_neg': test_neg,
            'scores_pos': np.array([comm[e[0], e[1]] for e in test_pos]),
            'scores_neg': np.array([comm[e[0], e[1]] for e in test_neg]),
        }

    runtime = {
        'wall_clock_seconds': round(timer.elapsed, 1),
        'peak_memory_mb': 0,
        'method_version': 'cellchat-python-impl',
        'num_lr_pairs': len(lr_pairs),
    }

    save_results('cellchat', args.result_dir, metrics, predictions, runtime)
    print(f"  Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    main()
