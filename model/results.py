"""Evaluate held-out links and write the training outputs."""

import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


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
        # 用 numpy 直接计算梯形面积
        pr_auc = -np.trapz(precision_curve, recall_curve)  # recall 降序 → 取负
    except ValueError:
        pr_auc = 0.0

    # F1 at the best threshold on the supplied scored edges.
    try:
        precision_curve_f1, recall_curve_f1, _ = precision_recall_curve(labels, scores)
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


def save_results(result_dir, metrics, predictions, runtime):
    """Save the metrics, prediction arrays, and runtime in the run directory."""
    os.makedirs(result_dir, exist_ok=True)
    with open(os.path.join(result_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    np.savez_compressed(os.path.join(result_dir, "predictions.npz"), **predictions)
    with open(os.path.join(result_dir, "runtime.json"), "w", encoding="utf-8") as handle:
        json.dump(runtime, handle, indent=2)
