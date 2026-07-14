"""
GCNG 基线 — 纯 GCN 链接预测（无多模态融合）
================================================
等价于 SpaComNet 去掉门控融合、GRN、注意力、hard negative mining 等所有高级组件，
仅保留基本的 GCN encoder + inner product decoder。

关键: 消息传递图用表达相似性 k-NN 图（非空间邻接），避免空间泄露。

用法:
    python benchmark/baselines/gcng_baseline.py \
        --split_dir benchmark_splits/GSE299573/GSM9040999_square \
        --result_dir benchmark_results/GSE299573/GSM9040999_square/gcng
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

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score

from benchmark.utils import (
    load_split, load_features, load_metadata,
    save_results, Timer, sigmoid,
)


# ==================== 简单 GCN 层 ====================

class SimpleGCNLayer(nn.Module):
    """单层 GCN: H' = ReLU(A_norm @ H @ W + b)"""
    def __init__(self, in_dim, out_dim, activation=True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_dim, out_dim))
        self.bias = nn.Parameter(torch.FloatTensor(out_dim))
        self.activation = activation
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj_norm):
        # x: [N, in_dim], adj_norm: [N, N] normalized sparse
        support = torch.mm(x, self.weight) + self.bias
        if adj_norm.is_sparse:
            out = torch.sparse.mm(adj_norm, support)
        else:
            out = torch.mm(adj_norm, support)
        if self.activation:
            out = F.relu(out)
        return out


class GCNGLinkPredictor(nn.Module):
    """
    简单 GCN 链接预测器。

    架构: Input → GCN(→hidden) → GCN(→latent) → InnerProduct → sigmoid
    无门控、无 GRN 编码器、无注意力融合。
    """
    def __init__(self, input_dim, hidden_dim=512, latent_dim=256, dropout=0.3):
        super().__init__()
        self.gcn1 = SimpleGCNLayer(input_dim, hidden_dim, activation=True)
        self.gcn2 = SimpleGCNLayer(hidden_dim, latent_dim, activation=False)
        self.dropout = nn.Dropout(dropout)
        self.bn = nn.BatchNorm1d(hidden_dim)

    def forward(self, x, adj_norm):
        h = self.gcn1(x, adj_norm)
        h = self.bn(h)
        h = self.dropout(h)
        z = self.gcn2(h, adj_norm)
        z = F.normalize(z, p=2, dim=1)
        # Inner product decoder
        rec_adj = torch.mm(z, z.t())
        return rec_adj, z


def normalize_adj(adj_csr):
    """对称归一化邻接矩阵: D^{-1/2} A D^{-1/2}"""
    adj = adj_csr + adj_csr.T  # 对称化
    adj = adj + adj.T
    rowsum = np.array(adj.sum(1)).flatten()
    d_inv_sqrt = np.power(rowsum, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj_norm = adj.dot(d_mat_inv_sqrt).T.dot(d_mat_inv_sqrt)
    return adj_norm


def build_expr_knn_graph(expression, k=10, symmetric=True):
    """
    从表达矩阵构建 k-NN 图用于 GCN 消息传递（替代空间邻接以避免泄露）。

    Args:
        expression: [N, G] 表达矩阵
        k: 每个节点的近邻数
        symmetric: 是否对称化（A = A + A^T）

    Returns:
        scipy sparse CSR 邻接矩阵
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    # 标准化 + PCA 降维到合理维度
    expr_scaled = StandardScaler().fit_transform(expression)
    if expr_scaled.shape[1] > 256:
        from sklearn.decomposition import PCA
        expr_scaled = PCA(n_components=256, random_state=42).fit_transform(expr_scaled)

    # k-NN
    nn = NearestNeighbors(n_neighbors=k + 1, metric='cosine', n_jobs=-1)
    nn.fit(expr_scaled)
    distances, indices = nn.kneighbors(expr_scaled)

    N = expression.shape[0]
    rows = []
    cols = []
    data = []

    for i in range(N):
        for j_idx in range(1, k + 1):  # 跳过自身 (index 0)
            j = indices[i, j_idx]
            weight = 1.0 - distances[i, j_idx] / 2.0  # cosine距离 → 相似度 [0,1]
            rows.append(i)
            cols.append(j)
            data.append(max(weight, 0.0))

    adj_knn = sp.csr_matrix((data, (rows, cols)), shape=(N, N))

    if symmetric:
        adj_knn = adj_knn + adj_knn.T
        adj_knn.data = np.ones_like(adj_knn.data)  # 二值化
        adj_knn.eliminate_zeros()

    # 确保连通性: 每个节点至少有一条边
    degrees = np.array(adj_knn.sum(axis=1)).flatten()
    isolated = np.where(degrees == 0)[0]
    if len(isolated) > 0:
        print(f"  Warning: {len(isolated)} isolated nodes, adding self-loops")
        adj_knn = adj_knn + sp.eye(N, format='csr')

    return adj_knn


def to_sparse_tensor(mat, device):
    """scipy sparse → torch sparse COO"""
    mat = mat.tocoo()
    indices = torch.LongTensor(np.vstack((mat.row, mat.col)))
    values = torch.FloatTensor(mat.data)
    return torch.sparse_coo_tensor(indices, values, mat.shape).to(device)


# ==================== 评估 ====================

def evaluate(model, features_t, adj_norm_t, split, device):
    """在 val/test 集上评估 ROC-AUC 和 AP"""
    model.eval()
    with torch.no_grad():
        rec_adj, _ = model(features_t, adj_norm_t)
        rec_prob = torch.sigmoid(rec_adj).cpu().numpy()

    def get_scores(edges_pos, edges_neg):
        preds_pos = np.array([rec_prob[e[0], e[1]] for e in edges_pos])
        preds_neg = np.array([rec_prob[e[0], e[1]] for e in edges_neg])
        scores = np.concatenate([preds_pos, preds_neg])
        labels = np.concatenate([np.ones(len(preds_pos)), np.zeros(len(preds_neg))])
        try:
            roc = roc_auc_score(labels, scores)
            ap = average_precision_score(labels, scores)
        except ValueError:
            roc, ap = 0.5, 0.0
        return roc, ap, scores, labels, preds_pos, preds_neg

    return get_scores


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='GCNG baseline for SpaComNet benchmark')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=300)
    args = parser.parse_args()

    print(f"GCNG Baseline")
    print(f"  Split: {args.split_dir}")
    print(f"  Device: {args.device}")

    # 固定随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"  Using: {device}")

    with Timer() as timer:
        # 1. 加载数据
        split = load_split(args.split_dir)
        features = load_features(args.split_dir)
        meta = load_metadata(args.split_dir)
        N = meta.get('N_cells', features['expression'].shape[0])

        print(f"  Cells: {N}")

        # 2. 构造输入特征: [expression_pca | image_pca]（不含坐标，避免空间泄露）
        expr = features['expression']
        img_raw = features['image_features']

        # PCA 降维两个模态到相同数量级
        from sklearn.preprocessing import StandardScaler
        expr_pca_dim = min(256, expr.shape[1])
        img_pca_dim = min(256, img_raw.shape[1])

        expr_scaled = StandardScaler().fit_transform(expr)
        expr_reduced = PCA(n_components=expr_pca_dim, random_state=args.seed).fit_transform(expr_scaled).astype(np.float32)
        print(f"  Expression PCA: {expr.shape[1]} → {expr_pca_dim}")

        img_scaled = StandardScaler().fit_transform(img_raw)
        img_reduced = PCA(n_components=img_pca_dim, random_state=args.seed).fit_transform(img_scaled).astype(np.float32)
        print(f"  Image PCA: {img_raw.shape[1]} → {img_pca_dim}")

        # 拼接
        cell_features = np.concatenate([expr_reduced, img_reduced], axis=1).astype(np.float32)
        input_dim = cell_features.shape[1]
        print(f"  Input features: {input_dim}d (expr_pca={expr_pca_dim} + img_pca={img_pca_dim})")

        # 3. 构建表达 k-NN 图用于消息传递（替代空间邻接）
        print(f"  Building expression k-NN graph (k={10})...")
        expr_knn_graph = build_expr_knn_graph(expr, k=10)
        adj_msg = normalize_adj(expr_knn_graph)
        print(f"  Expression k-NN graph: {expr_knn_graph.nnz} edges "
              f"(avg degree: {expr_knn_graph.nnz / N:.1f})")

        # 4. 准备张量
        features_t = torch.tensor(cell_features).to(device)
        adj_norm_t = to_sparse_tensor(adj_msg, device)

        # 原始空间邻接用于监督标签（不参与消息传递）
        import scipy.sparse as sp
        adj_train = split['adj_train']

        # 正样本权重
        num_pos = adj_train.sum()
        num_neg = N * N - num_pos - N
        pos_weight = torch.tensor([num_neg / max(num_pos, 1)]).to(device)
        print(f"  Pos/Neg ratio: 1:{num_neg/max(num_pos,1):.0f}, pos_weight={pos_weight.item():.1f}")

        # 5. 构建模型（加强正则化）
        model = GCNGLinkPredictor(
            input_dim=input_dim,
            hidden_dim=min(512, input_dim),
            latent_dim=min(256, input_dim // 2),
            dropout=0.5,
        ).to(device)
        print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=15)

        # 5. 训练
        best_val_roc = 0.0
        best_state = None
        patience = 0
        max_patience = 40

        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad()

            rec_adj, _ = model(features_t, adj_norm_t)

            # BCE loss on train edges
            adj_train_t = to_sparse_tensor(adj_train, device)
            adj_train_dense = adj_train_t.to_dense()

            loss = F.binary_cross_entropy_with_logits(
                rec_adj.view(-1),
                adj_train_dense.view(-1),
                pos_weight=pos_weight,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            # 验证
            if epoch % 10 == 0 or epoch == args.epochs - 1:
                val_fn = evaluate(model, features_t, adj_norm_t, split, device)
                val_roc, val_ap, _, _, _, _ = val_fn(
                    split['val_edges_pos'], split['val_edges_neg']
                )
                scheduler.step(val_roc)

                if val_roc > best_val_roc:
                    best_val_roc = val_roc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience = 0
                else:
                    patience += 1

                if epoch % 50 == 0:
                    print(f"  Epoch {epoch:3d} | Loss: {loss.item():.4f} | Val ROC: {val_roc:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

                if patience >= max_patience:
                    print(f"  Early stop at epoch {epoch}")
                    break

        # 6. 加载最佳模型，测试
        model.load_state_dict(best_state)
        test_fn = evaluate(model, features_t, adj_norm_t, split, device)
        test_roc, test_ap, all_scores, all_labels, scores_pos, scores_neg = test_fn(
            split['test_edges_pos'], split['test_edges_neg']
        )

        metrics = {
            'roc_auc': round(float(test_roc), 4),
            'average_precision': round(float(test_ap), 4),
        }
        for k in [10, 50, 100]:
            if k <= len(all_scores):
                top_k = np.argsort(all_scores)[-k:]
                pk = all_labels[top_k].mean()
            else:
                pk = float(all_labels.mean())
            metrics[f'precision_at_{k}'] = round(float(pk), 4)

        print(f"\n  Final Results:")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  AP: {metrics['average_precision']:.4f}")

    # 7. 保存
    predictions = {
        'test_edges_pos': split['test_edges_pos'],
        'test_edges_neg': split['test_edges_neg'],
        'scores_pos': scores_pos,
        'scores_neg': scores_neg,
    }

    runtime = {
        'wall_clock_seconds': round(timer.elapsed, 1),
        'peak_memory_mb': 0,
        'method_version': 'GCNG-baseline-v1',
    }

    save_results('gcng', args.result_dir, metrics, predictions, runtime)
    print(f"  ✅ Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    import scipy.sparse as sp
    main()
