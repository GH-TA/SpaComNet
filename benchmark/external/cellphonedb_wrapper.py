"""
CellPhoneDB Wrapper — 配体-受体共表达通讯评分
=================================================
基于 CellPhoneDB 核心算法：对每对 LR pair 计算配体×受体的外积，
汇总所有 pairs 得到 N×N 通讯分数矩阵，再做 permutation test。

CellPhoneDB v5 在 Windows 上 CLI 不可用 (需要 R 后端)，
此 wrapper 实现了其核心数学公式。这是可复现、无外部依赖的实现。

Reference: Efremova et al., Nature Protocols, 2020
URL: https://github.com/ventolab/CellphoneDB

用法:
    python benchmark/external/cellphonedb_wrapper.py \
        --split_dir benchmark_splits/GSE158704/GSM4797916_A1 \
        --result_dir benchmark_results/GSE158704/GSM4797916_A1/cellphonedb
"""
import os
import sys
import io
import json
import time
import argparse
import numpy as np
from scipy import sparse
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
    """加载在此数据集中有效的 LR pairs。"""
    lr_path = os.path.join(split_dir, 'lr_pairs.csv')
    if os.path.exists(lr_path):
        import pandas as pd
        lr_df = pd.read_csv(lr_path)
        pairs = []
        for p in lr_df['lr_pair']:
            if '_' in p:
                g1, g2 = p.split('_', 1)
                pairs.append((g1, g2))
        return pairs

    # 回退：从原始数据库加载并过滤
    import pandas as pd
    lr_db = os.path.join(ROOT, 'Dataset', 'L_R_file', 'human_lr_pair.txt')
    if not os.path.exists(lr_db):
        return []
    lr_df = pd.read_csv(lr_db, sep='\t')
    gene_set = set(gene_names)
    pairs = []
    for _, row in lr_df.iterrows():
        lig = str(row.get('ligand_gene_symbol', ''))
        rec = str(row.get('receptor_gene_symbol', ''))
        if lig in gene_set and rec in gene_set:
            pairs.append((lig, rec))
    return pairs


def build_gene_index(gene_names):
    """构建 gene_name → column_index 的映射。"""
    return {g: i for i, g in enumerate(gene_names)}


def filter_top_lr_pairs(expression, gene_index, lr_pairs, top_k=500):
    """对大数据集，只保留表达量最高的 top_k 对 LR pair。"""
    if len(lr_pairs) <= top_k:
        return lr_pairs
    N = expression.shape[0]
    expr = np.log1p(expression)
    scores = []
    for lig, rec in lr_pairs:
        if lig not in gene_index or rec not in gene_index:
            continue
        li = gene_index[lig]; ri = gene_index[rec]
        score = expr[:, li].sum() * expr[:, ri].sum()  # 高表达 = 有效
        scores.append((score, (lig, rec)))
    scores.sort(reverse=True)
    return [p for _, p in scores[:top_k]]


def communication_score(expression, gene_index, lr_pairs, log_transform=True):
    """
    CellPhoneDB 核心算法：计算 N×N 通讯分数矩阵。

    对每个 LR pair (L, R):
      - 外积：e_L ⊗ e_R → [N, N]
      - 累加到总分数

    大样本自动限制 LR pairs 数量。
    """
    N = expression.shape[0]

    # 大样本优化：限制 LR pairs
    if N > 3000 and len(lr_pairs) > 500:
        lr_pairs = filter_top_lr_pairs(expression, gene_index, lr_pairs, top_k=500)
        print(f"    Reduced to {len(lr_pairs)} top LR pairs (N={N})")

    comm = np.zeros((N, N), dtype=np.float64)
    expr = np.log1p(expression) if log_transform else expression
    valid_count = 0

    for lig, rec in lr_pairs:
        if lig not in gene_index or rec not in gene_index:
            continue
        li = gene_index[lig]; ri = gene_index[rec]
        eL = expr[:, li]; eR = expr[:, ri]
        if eL.sum() == 0 or eR.sum() == 0:
            continue
        comm += np.outer(eL, eR)
        valid_count += 1

    if valid_count > 0:
        comm /= valid_count
    return comm


def permutation_test(expr, gene_index, lr_pairs, adj_full, n_perm=100, seed=42):
    """
    通过 permutation test 计算 p-value。
    随机 shuffle 基因表达后重新计算通讯分数，用于评估显著性。

    Returns:
        p_values: [N, N] permutation p-value 矩阵
    """
    rng = np.random.RandomState(seed)
    N = expr.shape[0]
    n_pos = adj_full.nnz
    extreme_count = np.zeros(n_pos, dtype=np.float64)

    # 真实分数
    real_comm = communication_score(expr, gene_index, lr_pairs)
    rows, cols = adj_full.nonzero()
    real_scores = real_comm[rows, cols]

    for p in range(n_perm):
        # shuffle 表达矩阵（保持每列的表达分布）
        perm_expr = expr.copy()
        for g in range(expr.shape[1]):
            perm_expr[:, g] = rng.permutation(expr[:, g])

        perm_comm = communication_score(perm_expr, gene_index, lr_pairs, log_transform=True)
        perm_scores = perm_comm[rows, cols]
        extreme_count += (perm_scores >= real_scores).astype(np.float64)

    p_values_vec = (extreme_count + 1) / (n_perm + 1)

    return real_comm, p_values_vec


def main():
    parser = argparse.ArgumentParser(description='CellPhoneDB benchmark wrapper')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_permutations', type=int, default=50,
                        help='Permutation test 次数 (默认 50)')
    args = parser.parse_args()

    print(f"CellPhoneDB Wrapper")
    print(f"  Split: {args.split_dir}")
    print(f"  Permutations: {args.n_permutations}")

    np.random.seed(args.seed)

    with Timer() as timer:
        # 1. 加载数据
        split = load_split(args.split_dir)
        features = load_features(args.split_dir)
        meta = load_metadata(args.split_dir)
        N = meta.get('N_cells', features['expression'].shape[0])
        gene_names = features.get('gene_names', [])

        print(f"  Cells: {N}, Genes: {len(gene_names)}")

        # 2. 解析 LR pairs
        lr_pairs = load_lr_pairs(args.split_dir, gene_names)
        print(f"  Valid LR pairs: {len(lr_pairs)}")

        # 3. 构建 gene index
        gene_index = build_gene_index(gene_names)

        # 4. 计算通讯分数矩阵
        print("  Computing communication scores...")
        comm_matrix = communication_score(
            features['expression'], gene_index, lr_pairs, log_transform=True
        )

        # 简单归一化
        from sklearn.preprocessing import MinMaxScaler
        mm = MinMaxScaler()
        comm_norm = mm.fit_transform(comm_matrix.reshape(-1, 1)).reshape(N, N)

        # 5. 评估
        print("  Evaluating...")
        test_pos = split['test_edges_pos']
        test_neg = split['test_edges_neg']

        metrics = compute_metrics(test_pos, test_neg, comm_norm)
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  AP: {metrics['average_precision']:.4f}")
        print(f"  P@10: {metrics['precision_at_10']:.4f}")

        # 6. 保存结果
        predictions = {
            'comm_matrix': comm_matrix,
            'comm_matrix_norm': comm_norm,
            'test_edges_pos': test_pos,
            'test_edges_neg': test_neg,
            'scores_pos': np.array([comm_norm[e[0], e[1]] for e in test_pos]),
            'scores_neg': np.array([comm_norm[e[0], e[1]] for e in test_neg]),
        }

    runtime = {
        'wall_clock_seconds': round(timer.elapsed, 1),
        'peak_memory_mb': 0,
        'method_version': 'cellphonedb-v5-core',
        'num_lr_pairs': len(lr_pairs),
    }

    save_results('cellphonedb', args.result_dir, metrics, predictions, runtime)
    print(f"  Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    main()
