"""
DeepLinc Wrapper — VGAE + 对抗正则化空间细胞通讯预测
========================================================
基于 DeepLinc 的核心架构复现：Variational Graph Autoencoder (VGAE)
+ Adversarial Regularization，用于从空间转录组数据中从头重建
细胞通讯网络。

Reference: Li & Yang, Genome Biology, 2022 (10.1186/s13059-022-02692-0)
URL: https://github.com/xryanglab/DeepLinc

核心组件 (基于论文描述):
1. VGAE Encoder: 2层 GCN → μ, logσ → Reparameterization → Z
2. Inner Product Decoder: A' = σ(Z·Z^T)（无参解码器）
3. Adversarial Regularization: MLP 判别器区分 Z ~ N(0,I) (real) vs Z from encoder (fake)
4. Loss: BCE(A, A') + β·KL(N(μ,σ)||N(0,I)) + γ·Adversarial

关键适配:
- 消息传递图使用 adj_train（标准 transductive link prediction，避免泄露）
- 节点特征使用 PCA 压缩的表达矩阵
- 与 benchmark 管线兼容的 CLI 接口

用法:
    python benchmark/external/deeplinc_wrapper.py \
        --split_dir benchmark_splits/GSE158704/GSM4797916_A1 \
        --result_dir benchmark_results/GSE158704/GSM4797916_A1/deeplinc \
        --device cuda:0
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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from benchmark.utils import (
    load_split, load_features, load_metadata,
    save_results, Timer, compute_metrics,
)


# ==================== GCN 层 (复用自 train_v4.py) ====================

class GraphConvSparse(nn.Module):
    """带残差连接的 GCN 层，支持稀疏邻接矩阵。"""
    def __init__(self, input_dim, output_dim, activation=F.relu):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        self.activation = activation
        self.layer_norm = nn.LayerNorm(output_dim)
        self.residual_proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, inputs, adj):
        residual = self.residual_proj(inputs)
        x = torch.matmul(inputs, self.weight) + self.bias
        if adj.is_sparse:
            x = torch.sparse.mm(adj, x)
        else:
            x = torch.matmul(adj, x)
        x = self.layer_norm(x + residual)
        if self.activation:
            x = self.activation(x)
        return x


# ==================== VGAE Encoder ====================

class VGAEEncoder(nn.Module):
    """2层 GCN 编码器 → μ, logσ（DeepLinc 的 VGAE 编码器部分）。

    Layer 1 (共享): GraphConvSparse(in_dim → hidden_dim) + ReLU
    Layer 2_μ:      GraphConvSparse(hidden_dim → latent_dim, activation=None)
    Layer 2_logσ:   GraphConvSparse(hidden_dim → latent_dim, activation=None)
    """
    def __init__(self, input_dim, hidden_dim=256, latent_dim=128, dropout=0.3):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.base_gcn = GraphConvSparse(input_dim, hidden_dim, activation=F.relu)
        self.gcn_mean = GraphConvSparse(hidden_dim, latent_dim, activation=None)
        self.gcn_logvar = GraphConvSparse(hidden_dim, latent_dim, activation=None)

    def forward(self, x, adj):
        """
        Returns:
            mu:     [N, latent_dim] 均值
            logvar: [N, latent_dim] 对数方差
        """
        h = self.dropout(x)
        h = self.base_gcn(h, adj)
        h = self.dropout(h)
        mu = self.gcn_mean(h, adj)
        logvar = self.gcn_logvar(h, adj)
        # 数值稳定性：clamp
        mu = torch.clamp(mu, min=-10, max=10)
        logvar = torch.clamp(logvar, min=-10, max=10)
        return mu, logvar


def reparameterize(mu, logvar):
    """重参数化技巧: Z = μ + σ·ε, ε ~ N(0, I)"""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


# ==================== Discriminator ====================

class Discriminator(nn.Module):
    """对抗正则化的判别器：区分 Z ~ N(0,I) (real) vs Z from encoder (fake)。

    3层 MLP: latent_dim → 64 → 32 → 1 (sigmoid)
    """
    def __init__(self, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, z):
        """z: [N, latent_dim] → logits: [N, 1]"""
        return self.net(z)


# ==================== 图构建 ====================

def build_graph_from_adj_train(adj_train):
    """
    用训练邻接矩阵构建 GNN 消息传递图（标准 transductive link prediction）。
    测试边被 mask 掉，不会泄露。

    Returns:
        torch.sparse.FloatTensor: 对称归一化 Laplacian (sparse COO)
    """
    from scipy.sparse import diags
    adj = adj_train.toarray() if hasattr(adj_train, 'toarray') else adj_train
    adj = adj.astype(np.float32)

    # 加自环
    adj = adj + np.eye(adj.shape[0], dtype=np.float32)

    # 对称归一化 Laplacian: D^{-1/2} A D^{-1/2}
    deg = adj.sum(axis=1) + 1e-8
    deg_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    adj_norm = deg_inv_sqrt @ adj @ deg_inv_sqrt

    # 转为稀疏 COO tensor
    adj_coo = adj_norm
    indices = np.nonzero(adj_coo)
    values = adj_coo[indices]
    indices_t = torch.LongTensor(np.vstack(indices))
    values_t = torch.FloatTensor(values)
    shape = torch.Size(adj_coo.shape)

    return torch.sparse_coo_tensor(indices_t, values_t, shape)


def preprocess_expression(expr_raw, pca_dim=None, seed=42):
    """PCA 降维 + 标准化表达矩阵。

    Returns:
        torch.FloatTensor [N, pca_dim]
    """
    N = expr_raw.shape[0]
    if pca_dim is None:
        pca_dim = min(256, expr_raw.shape[1], N - 1)

    scaler = StandardScaler()
    expr_scaled = scaler.fit_transform(expr_raw)

    if expr_raw.shape[1] > pca_dim:
        pca = PCA(n_components=pca_dim, random_state=seed)
        expr_pca = pca.fit_transform(expr_scaled).astype(np.float32)
    else:
        expr_pca = expr_scaled.astype(np.float32)

    return torch.FloatTensor(expr_pca)


# ==================== 负采样 ====================

def sample_neg_edges(N, n_pos, exclude_set):
    """随机采样等量负边（排除训练正边 + 自环）。"""
    neg_edges = []
    attempts = 0
    while len(neg_edges) < n_pos and attempts < n_pos * 100:
        i = np.random.randint(0, N)
        j = np.random.randint(0, N)
        if i != j and (i, j) not in exclude_set:
            neg_edges.append((i, j))
            exclude_set.add((i, j))
        attempts += 1

    if len(neg_edges) < n_pos:
        print(f"    Warning: only sampled {len(neg_edges)}/{n_pos} neg edges")
        while len(neg_edges) < n_pos:
            i = np.random.randint(0, N)
            j = np.random.randint(0, N)
            if i != j:
                neg_edges.append((i, j))

    return torch.LongTensor(neg_edges[:n_pos])


# ==================== 训练 ====================

def train_deeplinc(x, adj_norm, train_pos, val_pos, val_neg,
                   epochs=300, lr=1e-3, device='cuda', patience=30,
                   seed=42):
    """
    DeepLinc 训练循环：VGAE + 对抗正则化。

    Args:
        x:            [N, D] 节点特征 (PCA 表达)
        adj_norm:     [N, N] 归一化邻接矩阵 (sparse COO)
        train_pos:    [E, 2] 训练正边
        val_pos:      [V, 2] 验证正边
        val_neg:      [V, 2] 验证负边
        epochs:       训练轮数
        lr:           学习率
        device:       设备
        patience:     早停耐心值
        seed:         随机种子

    Returns:
        model: 训练好的 VGAEEncoder
        best_val_auc: 最佳验证 AUC
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    N, D = x.shape
    latent_dim = 128

    # 模型
    encoder = VGAEEncoder(input_dim=D, hidden_dim=256, latent_dim=latent_dim, dropout=0.3).to(device)
    discriminator = Discriminator(latent_dim=latent_dim).to(device)

    # 优化器
    opt_enc = Adam(encoder.parameters(), lr=lr, weight_decay=1e-5)
    opt_disc = Adam(discriminator.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_enc, patience=10, factor=0.5)

    # 移至设备
    x = x.to(device)
    adj_norm = adj_norm.to(device)
    train_pos_t = torch.LongTensor(train_pos).to(device)
    val_pos_t = torch.LongTensor(val_pos).to(device)
    val_neg_t = torch.LongTensor(val_neg).to(device)

    # 构建排除集（训练正边 + 反向边 + 自环）
    exclude_set = set()
    for e in train_pos:
        i, j = int(e[0]), int(e[1])
        exclude_set.add((i, j))
        exclude_set.add((j, i))

    # 归一化因子：由于我们已用平衡的正负边训练，pos_weight 设为 1
    # 原始 DeepLinc 在全邻接矩阵上训练（极度不平衡），但我们用边采样训练（已平衡）
    pos_weight = 1.0

    # 超参数
    k_disc_steps = 1
    gamma_adv = 0.1
    beta_end = 0.001

    best_val_auc = 0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        # ---- Beta warmup: KL 权重逐步增加（防止 posterior collapse） ----
        beta = beta_end * min(1.0, epoch / 50.0)

        # ---- Step 1: 训练判别器 ----
        encoder.eval()
        discriminator.train()

        with torch.no_grad():
            mu, logvar = encoder(x, adj_norm)
            z_fake = reparameterize(mu, logvar)

        for _ in range(k_disc_steps):
            z_real = torch.randn_like(z_fake)

            real_logits = discriminator(z_real)
            fake_logits = discriminator(z_fake.detach())

            # Label smoothing: real=0.9, fake=0.1
            loss_real = F.binary_cross_entropy_with_logits(
                real_logits, torch.ones_like(real_logits) * 0.9)
            loss_fake = F.binary_cross_entropy_with_logits(
                fake_logits, torch.zeros_like(fake_logits) + 0.1)
            loss_disc = 0.5 * (loss_real + loss_fake)

            opt_disc.zero_grad()
            loss_disc.backward()
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
            opt_disc.step()

        # ---- Step 2: 训练 VGAE (生成器) ----
        encoder.train()
        discriminator.eval()

        mu, logvar = encoder(x, adj_norm)
        z = reparameterize(mu, logvar)

        # 重建损失（边级别的 BCE）
        n_train_pos = len(train_pos_t)
        neg_idx = sample_neg_edges(N, n_train_pos, exclude_set).to(device)

        all_edges = torch.cat([train_pos_t, neg_idx], dim=0)
        all_labels = torch.cat([
            torch.ones(n_train_pos),
            torch.zeros(n_train_pos)
        ]).to(device)

        edge_scores = (z[all_edges[:, 0]] * z[all_edges[:, 1]]).sum(dim=1)
        loss_recon = F.binary_cross_entropy_with_logits(edge_scores, all_labels)

        # KL 散度
        loss_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # 对抗损失：生成器试图骗过判别器
        fake_logits = discriminator(z)
        loss_adv = F.binary_cross_entropy_with_logits(
            fake_logits, torch.ones_like(fake_logits))

        loss_total = loss_recon + beta * loss_kl + gamma_adv * loss_adv

        opt_enc.zero_grad()
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt_enc.step()

        # ---- 验证 ----
        if (epoch + 1) % 10 == 0:
            encoder.eval()
            with torch.no_grad():
                mu_v, logvar_v = encoder(x, adj_norm)
                z_v = reparameterize(mu_v, logvar_v)

                vp = (z_v[val_pos_t[:, 0]] * z_v[val_pos_t[:, 1]]).sum(dim=1)
                vn = (z_v[val_neg_t[:, 0]] * z_v[val_neg_t[:, 1]]).sum(dim=1)

                all_s = torch.cat([vp, vn]).cpu().numpy()
                all_l = np.concatenate([np.ones(len(vp)), np.zeros(len(vn))])

                from sklearn.metrics import roc_auc_score
                try:
                    val_auc = roc_auc_score(all_l, all_s)
                except ValueError:
                    val_auc = 0.5

                scheduler.step(-val_auc)

                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_state = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1

                if no_improve >= patience:
                    print(f"    Early stop at epoch {epoch+1}, best val AUC: {best_val_auc:.4f}")
                    break

                # 打印训练状态
                if (epoch + 1) % 50 == 0:
                    print(f"    Epoch {epoch+1:4d} | recon={loss_recon.item():.4f} "
                          f"kl={loss_kl.item():.4f} adv={loss_adv.item():.4f} "
                          f"disc={loss_disc.item():.4f} | val_auc={val_auc:.4f}")

    if best_state:
        encoder.load_state_dict(best_state)
    return encoder, best_val_auc


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description='DeepLinc benchmark wrapper')
    parser.add_argument('--split_dir', type=str, required=True)
    parser.add_argument('--result_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=300,
                        help='训练轮数 (默认 300)')
    parser.add_argument('--pca_dim', type=int, default=256,
                        help='PCA 降维维度 (默认 256)')
    args = parser.parse_args()

    print(f"DeepLinc Wrapper (VGAE + Adversarial Regularization)")
    print(f"  Reference: Li & Yang, Genome Biology, 2022")
    print(f"  Split: {args.split_dir}")
    print(f"  Device: {args.device}, Epochs: {args.epochs}")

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

        # 2. 构建消息传递图（只用训练边，避免泄露）
        print("  Building message-passing graph from adj_train...")
        adj_norm = build_graph_from_adj_train(split['adj_train'])

        # 泄露检查
        test_pos = split['test_edges_pos']
        adj_dense = adj_norm.to_dense().numpy()
        test_in_graph = sum(1 for e in test_pos if adj_dense[e[0], e[1]] > 1e-8)
        print(f"    Graph: {adj_norm.shape}, test edges in graph: "
              f"{test_in_graph}/{len(test_pos)} ({test_in_graph/max(len(test_pos),1):.1%})")

        # 3. 预处理表达特征
        print("  Preprocessing expression features...")
        x = preprocess_expression(features['expression'],
                                  pca_dim=args.pca_dim,
                                  seed=args.seed)
        print(f"    Feature dim: {x.shape[1]}")

        # 4. 训练
        print(f"  Training VGAE + Adversarial ({args.epochs} epochs)...")
        encoder, best_val = train_deeplinc(
            x, adj_norm,
            split['train_edges_pos'],
            split['val_edges_pos'],
            split['val_edges_neg'],
            epochs=args.epochs,
            lr=1e-3,
            device=device,
            patience=30,
            seed=args.seed,
        )
        print(f"    Best val AUC: {best_val:.4f}")

        # 5. 获取最终嵌入 → 通讯分数矩阵
        print("  Computing communication scores...")
        encoder.eval()
        with torch.no_grad():
            mu, logvar = encoder(x.to(device), adj_norm.to(device))
            z_final = reparameterize(mu, logvar)
            emb_norm = F.normalize(z_final, p=2, dim=1)
            comm_matrix = (emb_norm @ emb_norm.T).cpu().numpy()
            np.fill_diagonal(comm_matrix, 0)

        # 归一化到 [0, 1]
        comm_norm = (comm_matrix - comm_matrix.min()) / (comm_matrix.max() - comm_matrix.min() + 1e-8)

        # 6. 评估
        print("  Evaluating...")
        test_neg = split['test_edges_neg']
        metrics = compute_metrics(test_pos, test_neg, comm_norm)

        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  AP: {metrics['average_precision']:.4f}")
        print(f"  P@10: {metrics['precision_at_10']:.4f}")
        print(f"  P@50: {metrics['precision_at_50']:.4f}")

        predictions = {
            'comm_matrix': comm_norm,
            'embeddings': z_final.cpu().numpy(),
            'test_edges_pos': test_pos,
            'test_edges_neg': test_neg,
            'scores_pos': np.array([comm_norm[e[0], e[1]] for e in test_pos]),
            'scores_neg': np.array([comm_norm[e[0], e[1]] for e in test_neg]),
        }

    n_params = sum(p.numel() for p in encoder.parameters())
    runtime = {
        'wall_clock_seconds': round(timer.elapsed, 1),
        'peak_memory_mb': 0,
        'method_version': 'deeplinc-pytorch-v1',
        'input_dim': x.shape[1],
        'latent_dim': 128,
        'n_params': n_params,
        'best_val_auc': round(float(best_val), 4),
    }

    save_results('deeplinc', args.result_dir, metrics, predictions, runtime)
    print(f"  Done in {timer.elapsed:.1f}s")


if __name__ == '__main__':
    main()
