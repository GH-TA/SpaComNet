"""
XGBoost 基线 — 纯 ML 链接预测（非深度学习）
=================================================
从细胞对特征直接预测通讯概率，作为非 DL 基线验证深度学习是否必要。

特征工程: PCA 压缩表达(→128) 和图像(→128) → 边特征拼接
处理类别不平衡: scale_pos_weight

用法:
    python benchmark/baselines/xgboost_baseline.py \
        --split_dir benchmark_splits/GSE299573/GSM9040999_square \
        --result_dir benchmark_results/GSE299573/GSM9040999_square/xgboost
"""
import os
import sys
import io
import json
import time
import argparse
import numpy as np
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from benchmark.utils import (
    load_split, load_features, load_metadata,
    save_results, Timer,
)


def build_edge_features(features, edge_pairs, pca_expr=None, pca_img=None, scaler=None):
    """
    为边构造特征向量（仅使用表达+图像，不用空间坐标避免泄露）。

    对每个边(i,j): [expr_pca_i | expr_pca_j | expr_pca_i * expr_pca_j |
                   img_pca_i | img_pca_j | img_pca_i * img_pca_j]

    首次调用时 fit PCA + Scaler，后续调用复用。
    """
    expr_raw = features['expression']
    img_raw = features['image_features']

    N_expr = min(128, expr_raw.shape[1])
    N_img = min(128, img_raw.shape[1])

    # PCA 降维
    if pca_expr is None:
        pca_expr = PCA(n_components=N_expr, random_state=42)
        expr = pca_expr.fit_transform(expr_raw).astype(np.float32)
    else:
        expr = pca_expr.transform(expr_raw).astype(np.float32)

    if pca_img is None:
        pca_img = PCA(n_components=N_img, random_state=42)
        img = pca_img.fit_transform(img_raw).astype(np.float32)
    else:
        img = pca_img.transform(img_raw).astype(np.float32)

    # 拼接细胞特征（仅表达+图像，不含坐标）
    cell_feat = np.concatenate([expr, img], axis=1)

    # 标准化
    if scaler is None:
        scaler = StandardScaler()
        cell_feat = scaler.fit_transform(cell_feat).astype(np.float32)
    else:
        cell_feat = scaler.transform(cell_feat).astype(np.float32)

    # 提取边的特征
    i_idx = edge_pairs[:, 0]
    j_idx = edge_pairs[:, 1]

    feat_i = cell_feat[i_idx]
    feat_j = cell_feat[j_idx]

    X = np.concatenate([
        feat_i, feat_j,
        feat_i * feat_j,
        np.abs(feat_i - feat_j),
    ], axis=1)

    return X.astype(np.float32), pca_expr, pca_img, scaler


def main():
    parser = argparse.ArgumentParser(description='XGBoost baseline for SpaComNet benchmark')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cross_region', action='store_true',
                        help='Cross-region mode (ignored by XGBoost — no graph used)')
    parser.add_argument('--directed', action='store_true',
                        help='Directed CCI mode (no-op for XGBoost — uses edges as-is)')
    args = parser.parse_args()

    print(f"XGBoost Baseline")
    print(f"  Split: {args.split_dir}")
    print(f"  Device: {args.device}")

    np.random.seed(args.seed)

    with Timer() as timer:
        # 1. 加载数据
        split = load_split(args.split_dir)
        features = load_features(args.split_dir)
        meta = load_metadata(args.split_dir)
        N = meta.get('N_cells', features['expression'].shape[0])

        print(f"  Cells: {N}, Genes: {features['expression'].shape[1]}, "
              f"Image: {features['image_features'].shape[1]}d")

        # 2. 构造训练数据
        print("  Building edge features...")
        train_pos = split['train_edges_pos']
        n_pos = len(train_pos)

        # 采样等量负边
        rng = np.random.RandomState(args.seed)
        adj_full = split['adj_full']
        neg_edges = []
        while len(neg_edges) < n_pos:
            i = rng.randint(0, N)
            j = rng.randint(0, N)
            if i != j and adj_full[i, j] == 0:
                neg_edges.append([i, j])
        train_neg = np.array(neg_edges)

        # 构造特征 (首次调用 fit PCA+Scaler)
        X_pos, pca_e, pca_i, scaler = build_edge_features(features, train_pos)
        X_neg, _, _, _ = build_edge_features(features, train_neg,
                                              pca_expr=pca_e, pca_img=pca_i, scaler=scaler)

        X_train = np.concatenate([X_pos, X_neg], axis=0)
        y_train = np.concatenate([np.ones(n_pos), np.zeros(len(train_neg))])

        print(f"  Train: {n_pos} pos + {len(train_neg)} neg, features: {X_train.shape[1]}")

        # 3. 训练 XGBoost + 早停
        scale_pos_weight = len(train_neg) / max(n_pos, 1)
        print(f"  Training XGBoost (scale_pos_weight={scale_pos_weight:.1f})...")

        # 划分验证集用于早停
        n_val = max(int(len(X_train) * 0.1), 100)
        perm = rng.permutation(len(X_train))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            tree_method='hist',
            device='cuda' if 'cuda' in args.device else 'cpu',
            random_state=args.seed,
            early_stopping_rounds=20,
            n_jobs=-1,
        )

        model.fit(
            X_train[train_idx], y_train[train_idx],
            eval_set=[(X_train[val_idx], y_train[val_idx])],
            verbose=False,
        )
        print(f"  Training complete. Best iteration: {model.best_iteration}, "
              f"Best score: {model.best_score:.4f}")

        # 4. 测试集评估
        print("  Evaluating on test set...")
        test_pos = split['test_edges_pos']
        test_neg = split['test_edges_neg']

        X_test_pos, _, _, _ = build_edge_features(
            features, test_pos, pca_expr=pca_e, pca_img=pca_i, scaler=scaler)
        X_test_neg, _, _, _ = build_edge_features(
            features, test_neg, pca_expr=pca_e, pca_img=pca_i, scaler=scaler)

        scores_pos = model.predict_proba(X_test_pos)[:, 1]
        scores_neg = model.predict_proba(X_test_neg)[:, 1]

        all_scores = np.concatenate([scores_pos, scores_neg])
        all_labels = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])

        roc = roc_auc_score(all_labels, all_scores)
        ap = average_precision_score(all_labels, all_scores)

        metrics = {
            'roc_auc': round(float(roc), 4),
            'average_precision': round(float(ap), 4),
        }
        for k in [10, 50, 100]:
            if k <= len(all_scores):
                top_k = np.argsort(all_scores)[-k:]
                pk = all_labels[top_k].mean()
            else:
                pk = float(all_labels.mean())
            metrics[f'precision_at_{k}'] = round(float(pk), 4)

        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  AP: {metrics['average_precision']:.4f}")
        print(f"  P@10: {metrics['precision_at_10']:.4f}")

    # 5. 保存结果
    predictions = {
        'test_edges_pos': test_pos,
        'test_edges_neg': test_neg,
        'scores_pos': scores_pos,
        'scores_neg': scores_neg,
    }

    runtime = {
        'wall_clock_seconds': round(timer.elapsed, 1),
        'peak_memory_mb': 0,
        'method_version': f'xgboost-{xgb.__version__}',
    }

    save_results('xgboost', args.result_dir, metrics, predictions, runtime)
    print(f"  Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    main()
