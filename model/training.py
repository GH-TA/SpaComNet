"""
训练工具函数: 损失函数、困难样本挖掘、空间损失、评估指标、KNN 图构建
从 train_v4.py 提取整理。
"""
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F


# ==================== 损失函数 ====================

def focal_loss_bce(inputs, targets, pos_weight=None, gamma=2., alpha=0.25):
    """Focal BCE: 降低易分类样本的权重，聚焦困难样本"""
    bce = F.binary_cross_entropy_with_logits(inputs, targets, pos_weight=pos_weight, reduction='none')
    probs = torch.sigmoid(inputs)
    p_t = probs * targets + (1 - probs) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * (1. - p_t) ** gamma * bce
    return loss.mean()


def edge_level_bce_loss(rec_adj, train_edges_tensor, N, num_neg_per_pos=2,
                         pos_weight=None, gamma=0.0, device='cuda', temperature=0.2,
                         edge_keys=None):
    """
    边级别 BCE + 负采样 — 少样本场景专用。
    避免极端稀疏下全矩阵 BCE 的「全预测零」崩溃。

    Args:
        rec_adj: [N, N] 重建邻接矩阵 (logits)
        train_edges_tensor: [E, 2] 训练边索引
        N: 节点数
        num_neg_per_pos: 每条正边采样多少条负边
        temperature: 温度缩放 (<1 放大 logits)
        edge_keys: 可选 torch.LongTensor, 编码 min(i,j)*N+max(i,j) 的真边 key；
                   提供时负采样会排除这些真边 (含 train/val/test, 对齐 sample_neg_edges_clean)
    """
    pos_i = train_edges_tensor[:, 0]
    pos_j = train_edges_tensor[:, 1]
    pos_scores = rec_adj[pos_i, pos_j] / temperature
    num_pos = len(pos_i)

    num_neg = num_pos * num_neg_per_pos
    neg_i = torch.randint(0, N, (num_neg * 5,), device=device)
    neg_j = torch.randint(0, N, (num_neg * 5,), device=device)
    mask = neg_i != neg_j
    neg_i, neg_j = neg_i[mask], neg_j[mask]
    if edge_keys is not None:
        # 排除真实 5-NN 边 (含 train/val/test), 负边零污染 (对齐 DeepLinc sample_neg_edges_clean)
        mn = torch.minimum(neg_i, neg_j)
        mx = torch.maximum(neg_i, neg_j)
        key = mn * N + mx
        is_edge = torch.isin(key, edge_keys)
        neg_i, neg_j = neg_i[~is_edge], neg_j[~is_edge]
    neg_i, neg_j = neg_i[:num_neg], neg_j[:num_neg]
    neg_scores = rec_adj[neg_i, neg_j] / temperature

    all_scores = torch.cat([pos_scores, neg_scores])
    all_labels = torch.cat([
        torch.ones(num_pos, device=device),
        torch.zeros(len(neg_scores), device=device)
    ])

    if gamma > 0:
        return focal_loss_bce(all_scores, all_labels, pos_weight=pos_weight, gamma=gamma)
    return F.binary_cross_entropy_with_logits(all_scores, all_labels, pos_weight=pos_weight)


# ==================== 空间图构建 ====================

def build_spatial_knn_graph(coords, k=10):
    """
    从空间坐标构建 k-NN 对称图 (Gaussian 核加权 + 对称归一化 + 自环)。
    参考: DeepLinc (2022), TENET (2024)

    Args:
        coords: [N, 2] numpy array
        k: 邻居数
    Returns:
        scipy.sparse.csr_matrix
    """
    from sklearn.neighbors import NearestNeighbors

    N = coords.shape[0]
    nn = NearestNeighbors(n_neighbors=min(k + 1, N), metric='euclidean')
    nn.fit(coords)
    distances, indices = nn.kneighbors(coords)

    rows, cols, data = [], [], []
    for i in range(N):
        for j_idx in range(1, len(indices[i])):
            j = indices[i][j_idx]
            w = np.exp(-distances[i][j_idx] ** 2 / (2 * np.median(distances[:, 1:]) ** 2))
            rows.extend([i, j])
            cols.extend([j, i])
            data.extend([w, w])

    adj = sp.csr_matrix((data, (rows, cols)), shape=(N, N))
    adj.setdiag(0)
    adj.eliminate_zeros()

    deg = np.array(adj.sum(axis=1)).flatten() + 1e-8
    deg_inv_sqrt = sp.diags(1.0 / np.sqrt(deg))
    adj_norm = deg_inv_sqrt @ adj @ deg_inv_sqrt
    adj_norm = adj_norm + sp.eye(N, dtype=np.float32)
    return adj_norm.tocsr().astype(np.float32)


def hard_negative_mining(Z, adj_label_dense, num_neg, device):
    """选择嵌入最相似的 non-edge 对作为困难负样本"""
    with torch.no_grad():
        Z_norm = F.normalize(Z, p=2, dim=1)
        sim = torch.matmul(Z_norm, Z_norm.t())
        mask = (adj_label_dense == 0) & (~torch.eye(Z.size(0), dtype=torch.bool, device=device))
        sim = sim.masked_fill(~mask, -1e9)
        flat_sim = sim.view(-1)
        _, top_indices = torch.topk(flat_sim, min(num_neg, mask.sum().item()))
        row = top_indices // Z.size(0)
        col = top_indices % Z.size(0)
        return torch.stack([row, col], dim=1)


# ==================== 空间约束损失 ====================

def spatial_loss(Z, coords, threshold=100, num_neg_samples=None):
    """空间对比损失: 近细胞相似、远细胞不相似"""
    N = Z.size(0)
    device = Z.device
    if num_neg_samples is None:
        num_neg_samples = min(N * 5, 80000)

    with torch.no_grad():
        dist = torch.cdist(coords.cpu(), coords.cpu())
        neighbor_mask = (dist < threshold)
        neighbor_indices = torch.nonzero(neighbor_mask, as_tuple=False)
        neighbor_indices = neighbor_indices[neighbor_indices[:, 0] < neighbor_indices[:, 1]]
        n_neighbors = neighbor_indices.size(0)
        if n_neighbors == 0:
            return torch.tensor(0.0, device=device)

        non_neighbor_mask = ~neighbor_mask
        non_neighbor_indices = torch.nonzero(non_neighbor_mask, as_tuple=False)
        non_neighbor_indices = non_neighbor_indices[non_neighbor_indices[:, 0] < non_neighbor_indices[:, 1]]
        if len(non_neighbor_indices) > num_neg_samples:
            perm = torch.randperm(len(non_neighbor_indices), device='cpu')[:num_neg_samples]
            non_neighbor_indices = non_neighbor_indices[perm]
        neighbor_indices = neighbor_indices.to(device)
        non_neighbor_indices = non_neighbor_indices.to(device)

    z_i_pos, z_j_pos = Z[neighbor_indices[:, 0]], Z[neighbor_indices[:, 1]]
    loss_pos = F.binary_cross_entropy_with_logits(
        torch.sum(z_i_pos * z_j_pos, dim=1),
        torch.ones(n_neighbors, device=device), reduction='mean')

    if len(non_neighbor_indices) > 0:
        z_i_neg, z_j_neg = Z[non_neighbor_indices[:, 0]], Z[non_neighbor_indices[:, 1]]
        loss_neg = F.binary_cross_entropy_with_logits(
            torch.sum(z_i_neg * z_j_neg, dim=1),
            torch.zeros(len(non_neighbor_indices), device=device), reduction='mean')
    else:
        loss_neg = torch.tensor(0.0, device=device)

    return loss_pos + loss_neg


# ==================== 评估指标 ====================

def get_acc(adj_rec, adj_label, mask=None):
    """二值准确率 (排除对角线)"""
    if mask is None:
        N = adj_rec.size(0)
        mask = ~torch.eye(N, dtype=torch.bool, device=adj_rec.device)
    return ((adj_rec[mask] > 0.5).float() == adj_label[mask]).float().mean()


def get_scores(edges_pos, edges_neg, adj_rec, adj_orig):
    """计算 ROC-AUC 和 Average Precision"""
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    preds = []
    for e in edges_pos:
        preds.append(sigmoid(adj_rec[e[0], e[1]]))
    for e in edges_neg:
        preds.append(sigmoid(adj_rec[e[0], e[1]]))
    labels = np.hstack([np.ones(len(edges_pos)), np.zeros(len(edges_neg))])
    preds = np.array(preds)
    from sklearn.metrics import roc_auc_score, average_precision_score
    return roc_auc_score(labels, preds), average_precision_score(labels, preds)


# ==================== 训练调度 ====================

def get_gate_temp(epoch, anneal_mode='3stage'):
    """门控温度退火调度"""
    if anneal_mode == 'no_anneal':
        return 1.0
    elif anneal_mode == '2stage':
        return min(1.0, max(0.2, 5.0 - epoch * 0.02))
    else:  # 3stage
        if epoch < 30:
            return max(0.5, 3.0 - epoch * 0.1)
        elif epoch < 100:
            return max(0.3, 1.0 - epoch * 0.01)
        else:
            return max(0.2, 0.5 - epoch * 0.005)


def get_capacity_config(N, hidden, latent, dropout, capacity_mode='auto'):
    """大数据集容量缩减"""
    if capacity_mode == 'no_reduce':
        return hidden, latent, dropout
    elif capacity_mode == 'reduce_hidden_only':
        return (hidden // 2 if N > 4000 else hidden), latent, dropout
    elif capacity_mode == 'reduce_full':
        if N > 4000:
            return hidden // 2, latent // 2, min(dropout + 0.1, 0.7)
        return hidden, latent, dropout
    elif capacity_mode == 'reduce_over':
        return hidden // 4, latent // 2, min(dropout + 0.2, 0.8)
    else:  # auto
        if N > 6000:
            return hidden // 2, latent // 2, min(dropout + 0.1, 0.7)
        elif N > 1500:
            return hidden, latent, dropout
        else:
            return min(hidden, 1024), min(latent, 512), dropout


def mask_test_edges(adj):
    """Train/Val/Test 边划分 (10% test, 5% val)"""
    np.random.seed(42 + adj.shape[0])
    adj = adj - sp.dia_matrix((adj.diagonal()[np.newaxis, :], [0]), shape=adj.shape)
    adj.eliminate_zeros()
    adj_triu = sp.triu(adj)
    edges = np.column_stack((adj_triu.row, adj_triu.col))
    num_test = int(np.floor(edges.shape[0] * 0.1))
    num_val = int(np.floor(edges.shape[0] * 0.05))
    np.random.shuffle(edges)
    val_edges = edges[:num_val]
    test_edges = edges[num_val:(num_val + num_test)]
    train_edges = edges[(num_val + num_test):]
    adj_train = sp.csr_matrix(
        (np.ones(train_edges.shape[0]), (train_edges[:, 0], train_edges[:, 1])), shape=adj.shape)
    adj_train = adj_train + adj_train.T

    def get_neg_edges(adj_shape, num, existing_adj):
        neg_edges = []
        while len(neg_edges) < num:
            i = np.random.randint(0, adj_shape[0])
            j = np.random.randint(0, adj_shape[0])
            if i != j and existing_adj[i, j] == 0:
                neg_edges.append([i, j])
        return np.array(neg_edges)

    val_edges_false = get_neg_edges(adj.shape, len(val_edges), adj)
    test_edges_false = get_neg_edges(adj.shape, len(test_edges), adj)
    return adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false


# ==================== 对比学习损失 ====================

def contrastive_loss(Z, train_edges_tensor, N, num_neg=5000, temperature=0.2, device='cuda'):
    """
    InfoNCE 风格对比损失 — 增强嵌入排序能力。

    正样本: 已知 CCI 边的细胞对 → 拉近嵌入
    负样本: 随机采样的非边对 → 推远嵌入

    Args:
        Z: [N, D] 归一化后的细胞嵌入
        train_edges_tensor: [E, 2] 训练边索引
        N: 细胞数
        num_neg: 负样本数（大图自动限制）
        temperature: 对比温度 (越小排序越锐利, default 0.2)
    """
    import math
    Z_norm = F.normalize(Z, p=2, dim=1)
    pos_i, pos_j = train_edges_tensor[:, 0], train_edges_tensor[:, 1]
    pos_scores = (Z_norm[pos_i] * Z_norm[pos_j]).sum(dim=1) / temperature  # [E]

    # 随机负采样
    actual_neg = min(num_neg, N * 10)
    neg_i = torch.randint(0, N, (actual_neg * 3,), device=device)
    neg_j = torch.randint(0, N, (actual_neg * 3,), device=device)
    mask = neg_i != neg_j
    neg_i, neg_j = neg_i[mask][:actual_neg], neg_j[mask][:actual_neg]
    neg_scores = (Z_norm[neg_i] * Z_norm[neg_j]).sum(dim=1) / temperature

    pos_loss = -pos_scores.mean()
    neg_loss = torch.logsumexp(neg_scores, dim=0) - math.log(len(neg_scores))

    return pos_loss + neg_loss


# ==================== 图扩散: 扩展 GCN 感受野 ====================

