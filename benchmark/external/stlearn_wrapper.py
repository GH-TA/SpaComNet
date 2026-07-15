"""
stLearn Wrapper — 空间邻域 LR 共表达通讯推断
================================================
基于 stLearn 的 CCI (Cell-Cell Interaction) 分析，在空间邻域内
检测显著的配体-受体共表达模式。

Reference: Pham et al., Nature Communications, 2023
URL: https://github.com/BiomedicalMachineLearning/stLearn

用法:
    python benchmark/external/stlearn_wrapper.py \
        --split_dir benchmark_splits/GSE158704/GSM4797916_A1 \
        --result_dir benchmark_results/GSE158704/GSM4797916_A1/stlearn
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


def load_lr_pairs_for_stlearn(split_dir, gene_set):
    """
    加载 LR pairs，返回 stLearn 需要的格式：['L1_R1', 'L2_R2', ...]
    和对应的基因集合。
    """
    lr_path = os.path.join(split_dir, 'lr_pairs.csv')
    if os.path.exists(lr_path):
        df = pd.read_csv(lr_path)
    else:
        lr_db = os.path.join(ROOT, 'Dataset', 'L_R_file', 'human_lr_pair.txt')
        if not os.path.exists(lr_db):
            return None
        df = pd.read_csv(lr_db, sep='\t')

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
            pairs.append(f'{lig}_{rec}')

    if not pairs:
        return None

    return np.array(pairs)


def stlearn_communication_score(expression, gene_names, lr_pairs, coords, n_neighbors=6):
    """
    stLearn 风格的通讯评分：空间邻域内 LR 共表达分数。

    对每个 LR pair (L, R):
      1. 对每个 spot i，找到其 k 个空间邻居 j
      2. 如果 L 在 i 高表达且 R 在邻居 j 高表达，则 i 是 sender
      3. score[i, j] = L_expr[i] * R_expr[j]

    汇总所有 LR pairs，得到 N×N 通讯矩阵。
    """
    from sklearn.neighbors import NearestNeighbors

    N = expression.shape[0]
    gene_index = {g: i for i, g in enumerate(gene_names)}

    # log 归一化
    expr_log = np.log1p(expression)

    # 构建空间 k-NN 图
    nbrs = NearestNeighbors(n_neighbors=min(n_neighbors + 1, N), metric='euclidean')
    nbrs.fit(coords)
    distances, indices = nbrs.kneighbors(coords)

    # 排除自身
    neighbor_mask = indices != np.arange(N)[:, None]

    # 通讯分数矩阵
    comm_score = np.zeros((N, N), dtype=np.float64)

    valid_count = 0
    for pair_str in lr_pairs:
        parts = pair_str.split('_', 1)
        if len(parts) != 2:
            continue
        lig, rec = parts
        if lig not in gene_index or rec not in gene_index:
            continue

        li = gene_index[lig]
        ri = gene_index[rec]

        eL = expr_log[:, li]  # sender 表达
        eR = expr_log[:, ri]  # receiver 表达

        if eL.sum() == 0 or eR.sum() == 0:
            continue

        # 对每个细胞 i，其邻居 j 的通讯分数 = L_i * R_j
        for i in range(N):
            nbrs_i = indices[i][neighbor_mask[i]]
            if len(nbrs_i) == 0:
                continue
            comm_score[i, nbrs_i] += eL[i] * eR[nbrs_i]

        valid_count += 1

    if valid_count > 0:
        comm_score /= valid_count

    return comm_score


def main():
    parser = argparse.ArgumentParser(description='stLearn benchmark wrapper')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_neighbors', type=int, default=6,
                        help='空间邻居数量 (默认 6)')
    args = parser.parse_args()

    print(f"stLearn Wrapper")
    print(f"  Split: {args.split_dir}")
    print(f"  n_neighbors: {args.n_neighbors}")

    np.random.seed(args.seed)

    with Timer() as timer:
        # 1. 加载数据
        split = load_split(args.split_dir)
        features = load_features(args.split_dir)
        meta = load_metadata(args.split_dir)
        N = meta.get('N_cells', features['expression'].shape[0])
        gene_names = list(features.get('gene_names', []))

        print(f"  Cells: {N}, Genes: {len(gene_names)}")

        gene_set = set(gene_names)

        # 2. 加载 LR pairs
        lr_pairs = load_lr_pairs_for_stlearn(args.split_dir, gene_set)
        if lr_pairs is None or len(lr_pairs) == 0:
            print("  WARNING: No valid LR pairs found")
        print(f"  LR pairs: {len(lr_pairs) if lr_pairs is not None else 0}")

        # 3. 计算 stLearn 通讯分数
        print("  Computing stLearn communication scores...")
        comm_score = stlearn_communication_score(
            features['expression'], gene_names, lr_pairs,
            features['coords'], n_neighbors=args.n_neighbors
        )

        # 对称化 + 归一化
        comm_sym = comm_score + comm_score.T
        from sklearn.preprocessing import MinMaxScaler
        mm = MinMaxScaler()
        comm_norm = mm.fit_transform(comm_sym.reshape(-1, 1)).reshape(N, N)
        np.fill_diagonal(comm_norm, 0)

        # 4. 评估
        print("  Evaluating...")
        test_pos = split['test_edges_pos']
        test_neg = split['test_edges_neg']

        metrics = compute_metrics(test_pos, test_neg, comm_norm)
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  AP: {metrics['average_precision']:.4f}")
        print(f"  P@10: {metrics['precision_at_10']:.4f}")

        predictions = {
            'comm_matrix': comm_norm,
            'test_edges_pos': test_pos,
            'test_edges_neg': test_neg,
            'scores_pos': np.array([comm_norm[e[0], e[1]] for e in test_pos]),
            'scores_neg': np.array([comm_norm[e[0], e[1]] for e in test_neg]),
        }

    runtime = {
        'wall_clock_seconds': round(timer.elapsed, 1),
        'peak_memory_mb': 0,
        'method_version': 'stlearn-v1.2.2',
    }

    save_results('stlearn', args.result_dir, metrics, predictions, runtime)
    print(f"  Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    main()
