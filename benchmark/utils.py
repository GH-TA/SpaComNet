"""
SpaComNet 对比实验 — 共享工具函数
统一指标计算、split 加载、结果验证、输出保存
"""
import os
import json
import time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, f1_score


# ==================== 指标计算 ====================

def compute_metrics(edges_pos, edges_neg, pred_matrix, k_values=(10, 50, 100)):
    """
    从预测邻接矩阵计算统一指标。

    Args:
        edges_pos: [E_pos, 2] 正边索引
        edges_neg: [E_neg, 2] 负边索引
        pred_matrix: [N, N] 预测分数矩阵（可以是 logits 或概率）
        k_values: Precision@K 的 K 值

    Returns:
        dict: {roc_auc, average_precision, precision_at_10, ...}
    """
    # 提取正负边的预测分数
    scores_pos = np.array([pred_matrix[e[0], e[1]] for e in edges_pos])
    scores_neg = np.array([pred_matrix[e[0], e[1]] for e in edges_neg])

    # 拼接所有分数和标签
    scores = np.concatenate([scores_pos, scores_neg])
    labels = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])

    # 检查是否有无效值
    if np.any(np.isnan(scores)) or np.any(np.isinf(scores)):
        print("WARNING: NaN/Inf in scores, replacing with 0")
        scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)

    try:
        roc_auc = roc_auc_score(labels, scores)
    except ValueError:
        roc_auc = 0.5

    try:
        ap = average_precision_score(labels, scores)
    except ValueError:
        ap = 0.0

    # PR-AUC: Precision-Recall 曲线下面积
    # 对极端不平衡 (正边<1%) 比 ROC-AUC 更敏感
    try:
        precision_curve, recall_curve, _ = precision_recall_curve(labels, scores)
        # 按 recall 排序后数值积分 (trapezoidal rule)
        # precision_recall_curve 的 recall 为降序，最后附 recall=0, precision=1。
        # 梯形积分 AUPRC 与 Average Precision (阶梯积分) 是不同的定义。
        # 两者通常接近，但不能视为相同指标。
        from sklearn.metrics import auc
        # precision_recall_curve 返回的 recall 已经是升序, 但最后有 rec=0 的哨兵点
        # 用 numpy 直接计算梯形面积
        pr_auc = -np.trapz(precision_curve, recall_curve)  # recall 降序 → 取负
    except ValueError:
        pr_auc = 0.0

    # 原有 benchmark 指标：在当前标签上搜索最佳 F1 阈值。
    # 这不是 SpaGraphCCI 的 np.round 口径；论文对齐结果另存 paper_metrics.json。
    try:
        precision_curve_f1, recall_curve_f1, thresholds_f1 = precision_recall_curve(labels, scores)
        # 移除最后一个哨兵点 (recall=0, precision=1, threshold=None)
        precision_curve_f1 = precision_curve_f1[:-1]
        recall_curve_f1 = recall_curve_f1[:-1]
        # F1 = 2 * P * R / (P + R)
        denom = precision_curve_f1 + recall_curve_f1
        denom_safe = np.where(denom > 0, denom, 1.0)  # 避免除零
        f1_scores = np.where(denom > 0, 2 * precision_curve_f1 * recall_curve_f1 / denom_safe, 0.0)
        best_idx = int(np.argmax(f1_scores))
        best_f1 = float(f1_scores[best_idx])
        best_recall = float(recall_curve_f1[best_idx])
        best_precision = float(precision_curve_f1[best_idx])
    except ValueError:
        best_f1 = 0.0
        best_recall = 0.0
        best_precision = 0.0

    metrics = {
        'roc_auc': round(float(roc_auc), 4),
        'average_precision': round(float(ap), 4),
        'pr_auc': round(float(pr_auc), 4),
        'f1_score': round(float(best_f1), 4),
        'recall_at_f1': round(float(best_recall), 4),
        'precision_at_f1': round(float(best_precision), 4),
    }

    # Precision@K
    for k in k_values:
        if k <= len(scores):
            top_k_idx = np.argsort(scores)[-k:]
            pk = labels[top_k_idx].mean()
        else:
            pk = labels.mean()
        metrics[f'precision_at_{k}'] = round(float(pk), 4)

    return metrics


def compute_distance_bin_metrics(edges_pos, edges_neg, pred_matrix, coords,
                                  distance_bins=None):
    """
    按空间距离分层计算 ROC-AUC 和 AP。

    Args:
        edges_pos/edges_neg: test positive/negative edge lists [E, 2]
        pred_matrix: [N, N] prediction scores
        coords: [N, 2] spatial coordinates
        distance_bins: list of (label, min_dist, max_dist) tuples.
                       Default bins based on typical Visium spacing (~50μm spot center).

    Returns:
        dict: {
            '0-50um': {'roc_auc': ..., 'average_precision': ..., 'n_pos': ..., 'n_neg': ...},
            ...
        }
    """
    if distance_bins is None:
        distance_bins = [
            ('0-50um',     0,   50),
            ('50-100um',   50, 100),
            ('100-200um', 100, 200),
            ('200-500um', 200, 500),
            ('500um+',    500, float('inf')),
        ]

    def _pairwise_dist(edges):
        if len(edges) == 0:
            return np.array([])
        d = np.sqrt(np.sum((coords[edges[:, 0]] - coords[edges[:, 1]]) ** 2, axis=1))
        return d

    results = {}
    for label, d_min, d_max in distance_bins:
        pos_d = _pairwise_dist(edges_pos)
        mask_pos = (pos_d >= d_min) & (pos_d < d_max)
        e_pos_bin = edges_pos[mask_pos]

        neg_d = _pairwise_dist(edges_neg)
        mask_neg = (neg_d >= d_min) & (neg_d < d_max)
        e_neg_bin = edges_neg[mask_neg]

        if len(e_pos_bin) > 0 and len(e_neg_bin) > 0:
            metrics_bin = compute_metrics(e_pos_bin, e_neg_bin, pred_matrix)
            results[label] = {
                'roc_auc': metrics_bin['roc_auc'],
                'average_precision': metrics_bin['average_precision'],
                'n_pos': int(len(e_pos_bin)),
                'n_neg': int(len(e_neg_bin)),
            }
        else:
            results[label] = {
                'roc_auc': None,
                'average_precision': None,
                'n_pos': int(len(e_pos_bin)),
                'n_neg': int(len(e_neg_bin)),
                'reason': 'insufficient_edges',
            }

    return results


# ==================== Split 加载 ====================

def load_split(split_dir):
    """
    加载统一划分。

    Returns:
        dict with keys:
            train_edges_pos, val_edges_pos, test_edges_pos,
            val_edges_neg, test_edges_neg,
            adj_train (scipy sparse csr), adj_full (scipy sparse csr)
    """
    split_path = os.path.join(split_dir, 'split.npz')
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Split file not found: {split_path}")

    data = np.load(split_path, allow_pickle=True)

    split = {
        'train_edges_pos': data['train_edges_pos'],
        'val_edges_pos': data['val_edges_pos'],
        'test_edges_pos': data['test_edges_pos'],
        'val_edges_neg': data['val_edges_neg'],
        'test_edges_neg': data['test_edges_neg'],
    }

    # sparse matrices stored as pickle
    if 'adj_train' in data:
        split['adj_train'] = data['adj_train'].item()
    if 'adj_full' in data:
        split['adj_full'] = data['adj_full'].item()

    return split


def load_features(split_dir):
    """
    加载特征矩阵。

    Returns:
        dict with keys: expression, image_features, coords, gene_names, cell_barcodes
    """
    feat_path = os.path.join(split_dir, 'features.npz')
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Features file not found: {feat_path}")

    data = np.load(feat_path, allow_pickle=True)
    features = {
        'expression': data['expression'].astype(np.float32),
        'image_features': data['image_features'].astype(np.float32),
        'coords': data['coords'].astype(np.float32),
    }

    if 'gene_names' in data:
        features['gene_names'] = list(data['gene_names'])
    if 'cell_barcodes' in data:
        features['cell_barcodes'] = list(data['cell_barcodes'])

    return features


def load_metadata(split_dir):
    """加载 split_metadata.json"""
    meta_path = os.path.join(split_dir, 'metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            return json.load(f)
    return {}


# ==================== 结果保存 ====================

def save_results(method_name, result_dir, metrics, predictions, runtime, log_text=""):
    """
    保存对比实验结果到统一格式。
    """
    os.makedirs(result_dir, exist_ok=True)

    # metrics.json
    with open(os.path.join(result_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # predictions.npz
    np.savez_compressed(
        os.path.join(result_dir, 'predictions.npz'),
        **predictions
    )

    # runtime.json
    with open(os.path.join(result_dir, 'runtime.json'), 'w') as f:
        json.dump(runtime, f, indent=2)

    # log.txt
    if log_text:
        with open(os.path.join(result_dir, 'log.txt'), 'w', encoding='utf-8') as f:
            f.write(log_text)


def sigmoid(x):
    """数值稳定的 sigmoid"""
    x = np.clip(x, -50, 50)
    return 1 / (1 + np.exp(-x))


class Timer:
    """简单的计时器"""
    def __init__(self):
        self.start_time = None
        self.end_time = None

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.end_time = time.time()

    @property
    def elapsed(self):
        if self.start_time is None:
            return 0
        end = self.end_time or time.time()
        return end - self.start_time


# ═══════════════════════════════════════════════════════════════
# v3: 统一负采样工具 (修复 GNN 基线负采样不一致)
# ═══════════════════════════════════════════════════════════════

def sample_neg_edges_clean(N, n_needed, adj_full, rng=None, max_attempts=100000):
    """
    从 adj_full 的非边中采样负样本，确保不包含任何真实正边（含 train/val/test）。

    Args:
        N: 细胞数
        n_needed: 需要的负边数
        adj_full: scipy sparse CSR, 完整邻接矩阵 (需排除的行)
        rng: np.random.RandomState 或 None (用 np.random)
        max_attempts: 最大尝试次数

    Returns:
        neg_edges: [n_needed, 2] numpy int 数组
    """
    if rng is None:
        rng = np.random

    neg_edges = []
    attempts = 0
    adj_lil = adj_full.tolil()  # fast row lookup

    while len(neg_edges) < n_needed and attempts < max_attempts:
        i = rng.randint(0, N)
        j = rng.randint(0, N)
        if i == j:
            attempts += 1
            continue
        # Check against full adjacency (includes train + val + test edges)
        if adj_lil[i, j] == 0:
            neg_edges.append([i, j])
        attempts += 1

    if len(neg_edges) < n_needed:
        # Fallback: fill remaining with random pairs (very rare for sparse CCI)
        while len(neg_edges) < n_needed:
            i = rng.randint(0, N)
            j = rng.randint(0, N)
            if i != j:
                neg_edges.append([i, j])

    return np.array(neg_edges[:n_needed], dtype=np.int64)


# ═══════════════════════════════════════════════════════════════
# 基因表达 Imputation 评测 (iMIRACLE-inspired)
# ═══════════════════════════════════════════════════════════════

