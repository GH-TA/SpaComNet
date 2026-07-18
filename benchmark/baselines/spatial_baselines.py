"""
Spatial Graph Neural Network Baselines — 强多模态对比方法
===========================================================
三个使用空间图 + 图像特征 + 表达特征的多模态 GNN 方法。

1. SpatialGCN: GCN on spatial graph with image+expression features
2. ImageGCN:  GCN on spatial graph with image-only features
3. SpatialGAT: GAT on spatial graph with image+expression features (inspired by SpaGraphCCI)

与之前的表达-only 方法不同，这三个都使用空间邻近图（与 GT 一致但经过预处理
的 GPU 图），因此预期性能远高于纯 LR 方法，与 SpaComNet 形成公平对比。
"""
import os, sys, io, json, time, argparse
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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from benchmark.utils import (
    load_split, load_features, load_metadata,
    save_results, Timer, compute_metrics,
)


# ==================== 图构建 ====================

def build_graph_from_adj_train(adj_train, add_self_loops=True, directed=False):
    """
    用训练邻接矩阵构建 GNN 消息传递图（标准 transductive link prediction）。
    测试边被 mask 掉，不会泄露。

    有向模式: 消息传递用对称化图 (adj_train + adj_train.T)，让每个细胞
              能看到双向邻居信息，同时训练标签保持不对称。
    """
    adj = adj_train.toarray() if hasattr(adj_train, 'toarray') else adj_train
    adj = adj.astype(np.float32)

    if directed:
        # 有向模式：对称化消息传递图（双向邻居信息），标签保持不对称
        adj = adj + adj.T
        adj = (adj > 0).astype(np.float32)  # 二值化

    if add_self_loops:
        adj = adj + np.eye(adj.shape[0], dtype=np.float32)

    # Symmetric normalized Laplacian
    deg = adj.sum(axis=1) + 1e-8
    deg_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    adj_norm = deg_inv_sqrt @ adj @ deg_inv_sqrt
    return torch.FloatTensor(adj_norm)


def preprocess_features(features, use_image=True, use_expr=True, pca_dim=256):
    """预处理特征：PCA降维 + 标准化 + 拼接。"""
    feats = []

    if use_image:
        img_raw = features['image_features']
        img_dim = min(pca_dim, img_raw.shape[1], img_raw.shape[0] - 1)
        if img_raw.shape[1] > img_dim:
            img = PCA(n_components=img_dim, random_state=42).fit_transform(
                StandardScaler().fit_transform(img_raw)
            ).astype(np.float32)
        else:
            img = StandardScaler().fit_transform(img_raw).astype(np.float32)
        feats.append(img)

    if use_expr:
        expr_raw = features['expression']
        expr_dim = min(pca_dim, expr_raw.shape[1], expr_raw.shape[0] - 1)
        if expr_raw.shape[1] > expr_dim:
            expr = PCA(n_components=expr_dim, random_state=42).fit_transform(
                StandardScaler().fit_transform(expr_raw)
            ).astype(np.float32)
        else:
            expr = StandardScaler().fit_transform(expr_raw).astype(np.float32)
        feats.append(expr)

    return np.concatenate(feats, axis=1).astype(np.float32) if len(feats) > 1 else feats[0]


# ==================== GNN 模型 ====================

class GCN(nn.Module):
    """2层 GCN + 边预测解码器。支持有向/无向模式。"""
    def __init__(self, in_dim, hidden=256, out_dim=128, dropout=0.3, directed=False):
        super().__init__()
        self.conv1 = nn.Linear(in_dim, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Linear(hidden, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.directed = directed

        if directed:
            # send/recv 双投影 + bilinear W (与 SpaComNet 一致)
            self.send_proj = nn.Sequential(
                nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim),
            )
            self.recv_proj = nn.Sequential(
                nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim),
            )
            self.bilinear_W = nn.Parameter(
                torch.eye(out_dim) + torch.randn(out_dim, out_dim) * 0.01)
            self.log_temperature = nn.Parameter(torch.tensor(np.log(0.1)))
            for module in [self.send_proj, self.recv_proj]:
                for p in module.parameters():
                    if p.dim() >= 2:
                        nn.init.xavier_uniform_(p)

    def forward(self, x, adj):
        x = self.dropout(F.relu(self.bn1(adj @ self.conv1(x))))
        x = self.bn2(adj @ self.conv2(x))
        return x

    def get_edge_scores(self, emb, edge_indices=None):
        """计算边分数。有向模式用 send/recv，无向模式用点积。"""
        if self.directed:
            Z_send = F.normalize(self.send_proj(emb), p=2, dim=1)
            Z_recv = F.normalize(self.recv_proj(emb), p=2, dim=1)
            temperature = torch.exp(self.log_temperature).clamp(min=0.01, max=1.0)
            Z_send_w = torch.matmul(Z_send, self.bilinear_W)
            if edge_indices is not None:
                return (Z_send_w[edge_indices[:, 0]] * Z_recv[edge_indices[:, 1]]).sum(dim=1) / temperature
            else:
                return (Z_send_w @ Z_recv.T) / temperature
        else:
            if edge_indices is not None:
                return (emb[edge_indices[:, 0]] * emb[edge_indices[:, 1]]).sum(dim=1)
            else:
                emb_norm = F.normalize(emb, p=2, dim=1)
                return emb_norm @ emb_norm.T


class CustomGATLayer(nn.Module):
    """Single-head GAT layer (adapted from SpaGraphCCI). Works with dense adj."""
    def __init__(self, in_dim, out_dim, dropout=0.3, alpha=0.2):
        super().__init__()
        self.w = nn.Parameter(torch.empty(in_dim, out_dim))
        self.a = nn.Parameter(torch.empty(2 * out_dim, 1))
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = dropout
        nn.init.xavier_uniform_(self.w, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)

    def forward(self, h, adj):
        Wh = torch.mm(h, self.w)                     # [N, out]
        Wh1 = torch.matmul(Wh, self.a[:Wh.shape[1], :])   # [N, 1]
        Wh2 = torch.matmul(Wh, self.a[Wh.shape[1]:, :])   # [N, 1]
        e = self.leakyrelu(Wh1 + Wh2.T)              # [N, N]
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        return F.elu(torch.mm(attention, Wh))


class MultiHeadGAT(nn.Module):
    """Multi-head GAT with dense adjacency (inspired by SpaGraphCCI)."""
    def __init__(self, in_dim, hidden=64, out_dim=128, nheads=4, dropout=0.3):
        super().__init__()
        self.attentions = nn.ModuleList([
            CustomGATLayer(in_dim, hidden, dropout) for _ in range(nheads)
        ])
        self.out_att = CustomGATLayer(hidden * nheads, out_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        x = self.dropout(x)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
        x = self.dropout(x)
        x = self.out_att(x, adj)
        return x


# ==================== 训练 ====================

def train_gnn(model, x, graph, train_pos, val_pos, val_neg,
              epochs=300, lr=1e-3, device='cuda', patience=30):
    """Train GNN for link prediction. Supports directed mode via model.get_edge_scores()."""
    model = model.to(device)
    x = x.to(device)
    graph = graph.to(device)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    val_pos_t = torch.LongTensor(val_pos).to(device)
    val_neg_t = torch.LongTensor(val_neg).to(device)
    train_pos_t = torch.LongTensor(train_pos).to(device)

    best_auc, best_state, no_improve = 0, None, 0
    N = x.shape[0]
    directed = getattr(model, 'directed', False)

    for epoch in range(epochs):
        model.train()
        emb = model(x, graph)

        # Positive edges (使用有向/无向解码器)
        pos_scores = model.get_edge_scores(emb, train_pos_t)

        # Negative sampling
        n_pos = len(train_pos_t)
        neg_set = set()
        while len(neg_set) < n_pos:
            i, j = np.random.randint(0, N, 2)
            if i != j:
                neg_set.add((i, j))
        neg_idx = torch.LongTensor(list(neg_set)[:n_pos]).to(device)
        neg_scores = model.get_edge_scores(emb, neg_idx)

        loss = F.binary_cross_entropy_with_logits(
            torch.cat([pos_scores, neg_scores]),
            torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Validation
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                emb_v = model(x, graph)
                vp = model.get_edge_scores(emb_v, val_pos_t)
                vn = model.get_edge_scores(emb_v, val_neg_t)
                all_s = torch.cat([vp, vn]).cpu().numpy()
                all_l = np.concatenate([np.ones(len(vp)), np.zeros(len(vn))])
                from sklearn.metrics import roc_auc_score
                try:
                    val_auc = roc_auc_score(all_l, all_s)
                except:
                    val_auc = 0.5

                scheduler.step(-val_auc)
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                if no_improve >= patience:
                    print(f"    Early stop at epoch {epoch+1}")
                    break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_auc


# ==================== 主入口 ====================

METHOD_MAP = {
    'spatial_gcn': {'use_image': True, 'use_expr': True, 'model': 'gcn'},
    'image_gcn':   {'use_image': True, 'use_expr': False, 'model': 'gcn'},
    'spatial_gat': {'use_image': True, 'use_expr': True, 'model': 'gat'},
}


def main():
    parser = argparse.ArgumentParser(description='Spatial GNN baselines')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--method', type=str, default='spatial_gcn',
                        choices=['spatial_gcn', 'image_gcn', 'spatial_gat'])
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--k_neighbors', type=int, default=15,
                        help='Spatial k-NN graph degree')
    parser.add_argument('--cross_region', action='store_true',
                        help='Use spatial k-NN graph for message passing (cross-region task)')
    parser.add_argument('--directed', action='store_true',
                        help='Directed CCI mode: asymmetric decoder (send/recv) for L-R edges')
    args = parser.parse_args()

    cfg = METHOD_MAP[args.method]
    method_name = args.method

    print(f"{method_name.upper()} Baseline")
    print(f"  Split: {args.split_dir}")
    print(f"  Use image: {cfg['use_image']}, Use expr: {cfg['use_expr']}, Model: {cfg['model']}")
    if args.directed:
        print(f"  Mode: directed (send/recv decoder)")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = args.device if torch.cuda.is_available() else 'cpu'

    with Timer() as timer:
        # 1. 加载数据
        split = load_split(args.split_dir)
        features = load_features(args.split_dir)
        meta = load_metadata(args.split_dir)
        N = meta.get('N_cells', features['expression'].shape[0])

        print(f"  Cells: {N}")
        print(f"  Image dim: {features['image_features'].shape[1]}, "
              f"Expr dim: {features['expression'].shape[1]}")

        # 2. 构建消息传递图
        if args.cross_region:
            # 跨区域模式：使用空间 k-NN 图（无 CCI 边泄露）
            split_npz = np.load(os.path.join(args.split_dir, 'split.npz'), allow_pickle=True)
            if 'spatial_graph' in split_npz:
                spatial_adj = split_npz['spatial_graph'].item()
                adj = torch.FloatTensor(spatial_adj.toarray())
                print(f"  Using spatial k-NN graph for message passing")
            else:
                raise ValueError("--cross_region set but no spatial_graph in split.npz")
        else:
            print("  Building message-passing graph from adj_train...")
            adj = build_graph_from_adj_train(split['adj_train'], directed=args.directed)
            if args.directed:
                print("    (symmetric message passing for directed mode)")
        # Check leakage (skip for cross-region: spatial graph is independent of CCI edges)
        if not args.cross_region:
            test_pos = split['test_edges_pos']
            test_in_graph = 0
            adj_dense = adj.numpy()
            for e in test_pos:
                if adj_dense[e[0], e[1]] > 0:
                    test_in_graph += 1
            print(f"    Graph: {adj.shape}, test edges in graph: {test_in_graph}/{len(test_pos)} "
                  f"({test_in_graph/max(len(test_pos),1):.1%})")
        else:
            print(f"    Graph: {adj.shape}, spatial k-NN (no CCI leakage)")

        # 3. 预处理特征
        print("  Preprocessing features...")
        x = preprocess_features(features,
                                use_image=cfg['use_image'],
                                use_expr=cfg['use_expr'])
        x_t = torch.FloatTensor(x)
        print(f"    Feature dim: {x_t.shape[1]}")

        # 4. 构建模型
        in_dim = x_t.shape[1]
        if cfg['model'] == 'gcn':
            model = GCN(in_dim=in_dim, hidden=256, out_dim=128, directed=args.directed)
        else:
            model = MultiHeadGAT(in_dim=in_dim, hidden=64, out_dim=128, nheads=4)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"    Model: {cfg['model'].upper()}, directed={args.directed}, params: {n_params:,}")

        # 5. 训练
        print(f"  Training ({args.epochs} epochs)...")
        model, best_val = train_gnn(
            model, x_t, adj,
            split['train_edges_pos'],
            split['val_edges_pos'],
            split['val_edges_neg'],
            epochs=args.epochs, device=device, patience=30,
        )
        print(f"    Best val AUC: {best_val:.4f}")

        # 6. 评估
        print("  Evaluating...")
        model.eval()
        with torch.no_grad():
            emb = model(x_t.to(device), adj.to(device))
            # 使用统一的 get_edge_scores（处理有向/无向）
            comm = model.get_edge_scores(emb).cpu().numpy()
            np.fill_diagonal(comm, 0)
        comm_norm = (comm - comm.min()) / (comm.max() - comm.min() + 1e-8)

        test_pos = split['test_edges_pos']
        test_neg = split['test_edges_neg']
        metrics = compute_metrics(test_pos, test_neg, comm_norm)

        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  AP: {metrics['average_precision']:.4f}")
        print(f"  P@10: {metrics['precision_at_10']:.4f}")

        predictions = {
            'comm_matrix': comm_norm,
            'embeddings': emb.cpu().numpy(),
            'test_edges_pos': test_pos,
            'test_edges_neg': test_neg,
            'scores_pos': np.array([comm_norm[e[0], e[1]] for e in test_pos]),
            'scores_neg': np.array([comm_norm[e[0], e[1]] for e in test_neg]),
        }

    runtime = {
        'wall_clock_seconds': round(timer.elapsed, 1),
        'peak_memory_mb': 0,
        'method_version': f'{method_name}-v1',
        'best_val_auc': round(float(best_val), 4),
        'feature_dim': in_dim,
        'n_params': n_params,
    }

    save_results(method_name, args.result_dir, metrics, predictions, runtime)
    print(f"  Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    main()
