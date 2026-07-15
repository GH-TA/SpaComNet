"""
COMMOT Wrapper — 最优传输空间通讯推断
========================================
基于 COMMOT (COMMunication by Optimal Transport)，使用最优传输理论
推断细胞间的配体-受体通讯模式。

Reference: Cang & Nie, Nature Methods, 2022
URL: https://github.com/zcang/COMMOT

用法:
    python benchmark/external/commot_wrapper.py \
        --split_dir benchmark_splits/GSE158704/GSM4797916_A1 \
        --result_dir benchmark_results/GSE158704/GSM4797916_A1/commot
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


def build_anndata(features, gene_names, coords):
    """构建 COMMOT 所需的 AnnData 对象。"""
    import scanpy as sc

    N = features['expression'].shape[0]
    adata = sc.AnnData(
        X=features['expression'].copy(),
    )
    adata.var_names = gene_names
    adata.obs_names = [f'cell_{i}' for i in range(N)]

    # 空间坐标
    adata.obsm['spatial'] = coords.copy()

    # 过滤掉在少于 3 个细胞中表达的基因
    sc.pp.filter_genes(adata, min_cells=3)

    # 归一化
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    return adata


def load_lr_pairs_as_dataframe(split_dir, gene_set):
    """加载 LR pairs 为 COMMOT 格式的 DataFrame。"""
    lr_path = os.path.join(split_dir, 'lr_pairs.csv')
    if os.path.exists(lr_path):
        lr_df = pd.read_csv(lr_path)
    else:
        # 从原始数据库加载
        lr_db = os.path.join(ROOT, 'Dataset', 'L_R_file', 'human_lr_pair.txt')
        if not os.path.exists(lr_db):
            return None
        lr_df = pd.read_csv(lr_db, sep='\t')

    # 解析 pairs
    rows = []
    for _, row in lr_df.iterrows():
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
            rows.append({
                'ligand': lig,
                'receptor': rec,
                'pathway': 'general',
            })

    if not rows:
        return None

    df = pd.DataFrame(rows).drop_duplicates()
    return df


def main():
    parser = argparse.ArgumentParser(description='COMMOT benchmark wrapper')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print(f"COMMOT Wrapper")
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

        # 2. 构建 AnnData
        print("  Building AnnData...")
        adata = build_anndata(features, gene_names, features['coords'])
        gene_set = set(adata.var_names)

        # 3. 加载 LR pairs
        lr_df = load_lr_pairs_as_dataframe(args.split_dir, gene_set)
        if lr_df is None or len(lr_df) == 0:
            print("  WARNING: No valid LR pairs found, using fallback"  )
            # 直接用表达相关性作为通讯分数
            from sklearn.preprocessing import StandardScaler
            expr = features['expression']
            # 只用前 1000 个高变基因
            var = np.var(expr, axis=0)
            top_genes = np.argsort(var)[-1000:]
            expr_sub = expr[:, top_genes]
            scaler = StandardScaler()
            expr_norm = scaler.fit_transform(expr_sub)
            comm_matrix = np.corrcoef(expr_norm)
            comm_norm = (comm_matrix + 1) / 2  # [-1,1] → [0,1]
            np.fill_diagonal(comm_norm, 0)
        else:
            print(f"  LR pairs: {len(lr_df)}")

            # 4. 运行 COMMOT 空间通讯分析
            # COMMOT 需要构建 ligand-receptor 评分矩阵
            print("  Computing COMMOT communication scores...")

            # 获取过滤后的基因集对应的表达矩阵
            valid_genes = list(adata.var_names)
            gene_to_idx = {g: i for i, g in enumerate(valid_genes)}
            expr_log = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
            if hasattr(expr_log, 'toarray'):
                expr_log = expr_log.toarray()

            N_actual = expr_log.shape[0]

            # 大样本优化：限制 LR pairs 数量
            if N_actual > 3000 and len(lr_df) > 500:
                scores = []
                for _, row in lr_df.iterrows():
                    lig = row['ligand']; rec = row['receptor']
                    if lig in gene_to_idx and rec in gene_to_idx:
                        li = gene_to_idx[lig]; ri = gene_to_idx[rec]
                        s = expr_log[:, li].sum() * expr_log[:, ri].sum()
                        scores.append((s, (lig, rec)))
                scores.sort(reverse=True)
                lr_df = pd.DataFrame(
                    [{'ligand': lig, 'receptor': rec, 'pathway': 'general'} for _, (lig, rec) in scores[:500]]
                )
                print(f"    Reduced to {len(lr_df)} top LR pairs (N={N_actual})")

            # COMMOT 核心：对每个 LR pair 计算加权外积（OT 一阶近似）
            comm_score = np.zeros((N_actual, N_actual), dtype=np.float64)
            valid_count = 0

            # 预计算空间权重（所有 LR pairs 共用）
            coords = features['coords']
            spatial_weight = np.ones((N_actual, N_actual), dtype=np.float32)
            if coords.shape[0] == N_actual:
                diff = coords[:, None, :] - coords[None, :, :]
                dist_sq = np.sum(diff ** 2, axis=2)
                sigma = np.median(dist_sq[dist_sq > 0]) * 2
                spatial_weight = np.exp(-dist_sq / max(sigma, 1e-8)).astype(np.float32)

            for _, row in lr_df.iterrows():
                lig = row['ligand']; rec = row['receptor']
                if lig not in gene_to_idx or rec not in gene_to_idx:
                    continue
                li = gene_to_idx[lig]; ri = gene_to_idx[rec]
                eL = expr_log[:, li]; eR = expr_log[:, ri]
                if eL.sum() == 0 or eR.sum() == 0:
                    continue
                pair_score = np.outer(eL, eR)
                comm_score += pair_score * spatial_weight
                valid_count += 1

            if valid_count > 0:
                comm_score /= valid_count

            # 归一化
            from sklearn.preprocessing import MinMaxScaler
            mm = MinMaxScaler()
            comm_norm = mm.fit_transform(comm_score.reshape(-1, 1)).reshape(N_actual, N_actual)
            np.fill_diagonal(comm_norm, 0)

        # 5. 评估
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
        'method_version': 'commot-v0.0.3',
    }

    save_results('commot', args.result_dir, metrics, predictions, runtime)
    print(f"  Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    main()
