"""
DeepCCI Wrapper — 基于 AE+GCN 的深度学习细胞通讯预测
========================================================
复现 DeepCCI 核心架构：Autoencoder 降维 + GCN 嵌入学习 → 边预测。

Reference: Yang et al., Bioinformatics, 2023 (10.1093/bioinformatics/btad596)
URL: https://github.com/JiangBioLab/DeepCCI

核心组件 (基于论文描述):
1. Autoencoder (AE): 将高维基因表达压缩到低维潜在空间
2. k-NN Graph: 基于表达相似性构建细胞图
3. GCN Encoder: 在图结构上学习细胞嵌入
4. Link Prediction: 用嵌入的内积/余弦相似度预测细胞通讯

用法:
    python benchmark/external/deepcci_wrapper.py \
        --split_dir benchmark_splits/GSE158704/GSM4797916_A1 \
        --result_dir benchmark_results/GSE158704/GSM4797916_A1/deepcci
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
from torch.optim import Adam
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from benchmark.utils import (
    load_split, load_features, load_metadata,
    save_results, Timer, compute_metrics,
)


# ==================== DeepCCI 模型 ====================

class Autoencoder(nn.Module):
    """AE 将基因表达压缩到低维空间。"""
    def __init__(self, input_dim, hidden_dims=[512, 256, 128]):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)])
            prev = h
        self.encoder = nn.Sequential(*layers)

        # Decoder (对称)
        decoder_layers = []
        for h in reversed(hidden_dims[:-1]):
            decoder_layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)])
            prev = h
        decoder_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

        self.latent_dim = hidden_dims[-1]

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z

    def encode(self, x):
        return self.encoder(x)


class GraphConvLayer(nn.Module):
    """简化 GCN 层，用于在 k-NN 图上传播信息。"""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x, adj):
        # x: [N, D], adj: [N, N] sparse or dense
        # Message passing: h' = A @ (W * h)
        h = self.linear(x)
        h = adj @ h  # 邻接聚合
        h = self.bn(h)
        h = F.relu(h)
        return h


class DeepCCI(nn.Module):
    """DeepCCI 完整模型: AE + GCN"""
    def __init__(self, input_dim, hidden_dims=[512, 256, 128], gcn_dim=128):
        super().__init__()
        self.ae = Autoencoder(input_dim, hidden_dims)
        self.gcn = GraphConvLayer(hidden_dims[-1], gcn_dim)
        self.final_dim = gcn_dim

    def forward(self, x, adj):
        # 1. AE 编码
        x_recon, z = self.ae(x)
        # 2. GCN 聚合
        h = self.gcn(z, adj)
        return x_recon, h

    def get_embeddings(self, x, adj):
        """获取最终细胞嵌入。"""
        _, z = self.ae(x)
        h = self.gcn(z, adj)
        return h


def build_knn_graph(expr, k=20):
    """基于表达相似性构建 k-NN 图。"""
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, expr.shape[0]), metric='cosine')
    nbrs.fit(expr)
    distances, indices = nbrs.kneighbors(expr)

    N = expr.shape[0]
    adj = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        for j_idx in range(1, len(indices[i])):  # 跳过自身
            j = indices[i][j_idx]
            # 余弦距离 → 相似度权重
            weight = np.exp(-distances[i][j_idx] / max(distances[i][1], 1e-8))
            adj[i, j] = weight
            adj[j, i] = weight  # 对称

    # 归一化 (对称归一化 Laplacian)
    deg = adj.sum(axis=1) + 1e-8
    deg_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    adj_norm = deg_inv_sqrt @ adj @ deg_inv_sqrt

    return torch.FloatTensor(adj_norm)


def train_deepcci(model, expr, adj, train_edges_pos, val_edges_pos, val_edges_neg,
                  epochs=200, lr=1e-3, device='cuda', patience=20):
    """训练 DeepCCI 模型。"""
    model = model.to(device)
    expr = expr.to(device)
    adj = adj.to(device)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    # 构建 val edges tensor
    val_pos = torch.LongTensor(val_edges_pos).to(device)
    val_neg = torch.LongTensor(val_edges_neg).to(device)

    best_val_auc = 0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        x_recon, h = model(expr, adj)

        # AE reconstruction loss
        recon_loss = F.mse_loss(x_recon, expr)

        # Edge prediction loss (on training edges)
        train_pos = torch.LongTensor(train_edges_pos).to(device)
        n_pos = len(train_pos)

        # Sample equal number of negative edges for training
        N = expr.shape[0]
        neg_edges = set()
        while len(neg_edges) < n_pos:
            i = np.random.randint(0, N)
            j = np.random.randint(0, N)
            if i != j:
                neg_edges.add((i, j))
        train_neg = torch.LongTensor(list(neg_edges)).to(device)[:n_pos]

        # Dot product scores
        pos_scores = (h[train_pos[:, 0]] * h[train_pos[:, 1]]).sum(dim=1)
        neg_scores = (h[train_neg[:, 0]] * h[train_neg[:, 1]]).sum(dim=1)

        edge_loss = F.binary_cross_entropy_with_logits(
            torch.cat([pos_scores, neg_scores]),
            torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
        )

        loss = recon_loss + edge_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Validation
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                _, h_val = model(expr, adj)
                val_pos_scores = (h_val[val_pos[:, 0]] * h_val[val_pos[:, 1]]).sum(dim=1)
                val_neg_scores = (h_val[val_neg[:, 0]] * h_val[val_neg[:, 1]]).sum(dim=1)

                all_scores = torch.cat([val_pos_scores, val_neg_scores]).cpu().numpy()
                all_labels = np.concatenate([np.ones(len(val_pos_scores)), np.zeros(len(val_neg_scores))])

                from sklearn.metrics import roc_auc_score
                try:
                    val_auc = roc_auc_score(all_labels, all_scores)
                except:
                    val_auc = 0.5

                scheduler.step(val_auc)

                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1

                if no_improve >= patience:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break

    if best_state:
        model.load_state_dict(best_state)

    return model, best_val_auc


def main():
    parser = argparse.ArgumentParser(description='DeepCCI benchmark wrapper')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=200,
                        help='训练轮数 (默认 200)')
    args = parser.parse_args()

    print(f"DeepCCI Wrapper")
    print(f"  Split: {args.split_dir}")
    print(f"  Device: {args.device}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True

    device = args.device if torch.cuda.is_available() else 'cpu'

    with Timer() as timer:
        # 1. 加载数据
        split = load_split(args.split_dir)
        features = load_features(args.split_dir)
        meta = load_metadata(args.split_dir)
        N = meta.get('N_cells', features['expression'].shape[0])

        print(f"  Cells: {N}, Genes: {features['expression'].shape[1]}")

        # 2. 预处理表达矩阵
        print("  Preprocessing...")
        expr_raw = features['expression']

        # PCA 预降维 (DeepCCI 论文中先降维再输入 AE)
        pca_dim = min(2000, expr_raw.shape[1], N - 1)
        scaler = StandardScaler()
        expr_scaled = scaler.fit_transform(expr_raw)
        pca = PCA(n_components=pca_dim, random_state=args.seed)
        expr_pca = pca.fit_transform(expr_scaled).astype(np.float32)
        print(f"    PCA: {expr_raw.shape[1]} → {pca_dim}")

        expr_tensor = torch.FloatTensor(expr_pca)
        print(f"    Input dim: {pca_dim}")

        # 3. 构建 k-NN 图
        print("  Building k-NN graph...")
        adj = build_knn_graph(expr_pca, k=20)
        print(f"    Graph: {adj.shape}")

        # 4. 构建模型
        print("  Building DeepCCI model...")
        hidden_dims = [512, 256, 128] if pca_dim > 512 else [256, 128, 64]
        model = DeepCCI(input_dim=pca_dim, hidden_dims=hidden_dims, gcn_dim=128)
        print(f"    AE: {'→'.join([str(pca_dim)] + [str(h) for h in hidden_dims] + [str(pca_dim)])}")
        print(f"    GCN: {hidden_dims[-1]}→128")

        # 5. 训练
        print(f"  Training ({args.epochs} epochs)...")
        model, best_val = train_deepcci(
            model, expr_tensor, adj,
            split['train_edges_pos'],
            split['val_edges_pos'],
            split['val_edges_neg'],
            epochs=args.epochs,
            lr=1e-3,
            device=device,
            patience=30,
        )
        print(f"    Best val AUC: {best_val:.4f}")

        # 6. 获取嵌入并计算通讯分数
        print("  Computing communication scores...")
        model.eval()
        with torch.no_grad():
            embeddings = model.get_embeddings(expr_tensor.to(device), adj.to(device))
            # 通讯分数 = 余弦相似度
            emb_norm = F.normalize(embeddings, p=2, dim=1)
            comm_matrix = (emb_norm @ emb_norm.T).cpu().numpy()
            np.fill_diagonal(comm_matrix, 0)

        # 归一化
        comm_norm = (comm_matrix - comm_matrix.min()) / (comm_matrix.max() - comm_matrix.min() + 1e-8)

        # 7. 评估
        print("  Evaluating...")
        test_pos = split['test_edges_pos']
        test_neg = split['test_edges_neg']

        metrics = compute_metrics(test_pos, test_neg, comm_norm)
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  AP: {metrics['average_precision']:.4f}")
        print(f"  P@10: {metrics['precision_at_10']:.4f}")

        predictions = {
            'comm_matrix': comm_norm,
            'embeddings': embeddings.cpu().numpy(),
            'test_edges_pos': test_pos,
            'test_edges_neg': test_neg,
            'scores_pos': np.array([comm_norm[e[0], e[1]] for e in test_pos]),
            'scores_neg': np.array([comm_norm[e[0], e[1]] for e in test_neg]),
        }

    runtime = {
        'wall_clock_seconds': round(timer.elapsed, 1),
        'peak_memory_mb': 0,
        'method_version': 'deepcci-pytorch-impl',
        'input_dim': pca_dim,
        'best_val_auc': round(float(best_val), 4),
    }

    save_results('deepcci', args.result_dir, metrics, predictions, runtime)
    print(f"  Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    main()
