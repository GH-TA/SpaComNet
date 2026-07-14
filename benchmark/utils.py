"""
SpaComNet 对比实验 — 共享工具函数
统一指标计算、split 加载、结果验证、输出保存
"""
import os
import json
import time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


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

    metrics = {
        'roc_auc': round(float(roc_auc), 4),
        'average_precision': round(float(ap), 4),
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


def compute_precision_at_k(pred_matrix, true_edges, k):
    """计算 Precision@K: 预测分数最高的 K 个边中有多少是真的"""
    # 取上三角（排除对角）
    n = pred_matrix.shape[0]
    triu_indices = np.triu_indices(n, k=1)
    triu_scores = pred_matrix[triu_indices]

    top_k_idx = np.argsort(triu_scores)[-k:]
    top_k_edges = set()
    for idx in top_k_idx:
        i, j = triu_indices[0][idx], triu_indices[1][idx]
        top_k_edges.add((i, j))
        top_k_edges.add((j, i))  # 对称

    true_set = set()
    for e in true_edges:
        true_set.add((int(e[0]), int(e[1])))
        true_set.add((int(e[1]), int(e[0])))

    if len(top_k_edges) == 0:
        return 0.0
    return len(top_k_edges & true_set) / len(top_k_edges)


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


def validate_output(result_dir):
    """验证一个方法的输出是否完整"""
    required = ['metrics.json', 'predictions.npz', 'runtime.json']
    missing = [f for f in required if not os.path.exists(os.path.join(result_dir, f))]
    if missing:
        return False, f"Missing files: {missing}"

    with open(os.path.join(result_dir, 'metrics.json'), 'r') as f:
        metrics = json.load(f)

    for m in ['roc_auc', 'average_precision']:
        if m not in metrics:
            return False, f"Missing metric: {m}"

    return True, "OK"


# ==================== 工具函数 ====================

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
