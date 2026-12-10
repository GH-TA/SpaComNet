"""
基础神经网络层: GCN, GAT, VGAE, Linear Encoder, AttentionFusion
从 train_v4.py 提取整理，供 SpaComNet 及 baseline 使用。
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class GraphConvSparse(nn.Module):
    """稀疏图卷积层 (带残差 + LayerNorm + 可选 PairNorm)

    PairNorm ref: Zhao & Akoglu, "PairNorm: Tackling Oversmoothing in GNNs", ICLR 2020.
    均匀网格上 GCN 边权同质导致所有节点嵌入塌缩到同一点 —
    PairNorm 对每层输出做跨节点中心化+重缩放，强制保持嵌入多样性。
    """
    def __init__(self, input_dim, output_dim, activation=F.relu, use_pairnorm=False,
                 pairnorm_center=True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        self.activation = activation
        self.layer_norm = nn.LayerNorm(output_dim)
        self.residual_proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.use_pairnorm = use_pairnorm
        self.pairnorm_center = pairnorm_center
        if use_pairnorm:
            self.pairnorm_scale = nn.Parameter(torch.ones(1))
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
        if self.use_pairnorm:
            # PairNorm: 抗过平滑 (Zhao & Akoglu, ICLR 2020)
            #   scale 部分: 除 TPSD (sqrt(avg pairwise squared distance)) 防止成对距离塌缩
            #   center 部分: 减均值 → zero-mean
            #
            # ★ 2026-08-13 根因手术: center (减均值) 是多余的，且会破坏 edge-decoder 的幅度输入
            #   抗塌缩真正靠的是 scale (1/TPSD)，不是 center。
            #   减均值 → 嵌入变 zero-mean → GatedAdditive/EdgeMLP decoder 的 emb_net 退化
            #   去中心化 (pairnorm_center=False) 保留均值/幅度，只做尺度缩放 (NodeNorm 风格)
            mean_x = x.mean(dim=0, keepdim=True)
            # TPSD 始终相对均值计算 (这是"尺度"的定义，无论是否中心化)
            rms = torch.sqrt(torch.mean((x - mean_x) ** 2, dim=0, keepdim=True) + 1e-8)
            if self.pairnorm_center:
                # 原版 PairNorm-SI: 减均值 + 缩放
                x = self.pairnorm_scale * (x - mean_x) / rms
            else:
                # 去中心化 (PairNorm-SCS scale-only / NodeNorm): 只缩放，保留均值
                x = self.pairnorm_scale * x / rms
        if self.activation:
            x = self.activation(x)
        return x


class GraphAttentionSparse(nn.Module):
    """稀疏图注意力层 (多头)"""
    def __init__(self, input_dim, output_dim, dropout=0.2, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.output_dim = output_dim
        self.dim_per_head = output_dim // num_heads
        self.W = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.att_src = nn.Parameter(torch.FloatTensor(num_heads, self.dim_per_head))
        self.att_dst = nn.Parameter(torch.FloatTensor(num_heads, self.dim_per_head))
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, X, adj):
        N = X.size(0)
        h = torch.matmul(X, self.W)
        h = self.dropout(h)
        h = h.view(N, self.num_heads, self.dim_per_head)
        attn_src = torch.einsum('nhd,hd->nh', h, self.att_src)
        attn_dst = torch.einsum('nhd,hd->nh', h, self.att_dst)
        attn = attn_src.unsqueeze(2) + attn_dst.transpose(0, 1).unsqueeze(0)
        attn = self.leaky_relu(attn)
        if adj.is_sparse:
            adj_dense = adj.to_dense().unsqueeze(1)
        else:
            adj_dense = adj.unsqueeze(1)
        mask = (adj_dense == 0).expand(-1, self.num_heads, -1)
        attn = attn.masked_fill(mask, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = torch.nan_to_num(attn, 0.0)
        out = torch.einsum('nhm,mhd->nhd', attn, h)
        return out.view(N, self.output_dim)


class VGAE(nn.Module):
    """变分图自编码器 (支持 GCN 或 GAT 编码器, 可选 PairNorm, 层数可调)"""
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, use_gat=False, num_heads=4, dropout=0.2,
                 use_pairnorm=False, pairnorm_center=True, gcn_layers=2, noise_scale=0.1):
        super().__init__()
        self.use_gat = use_gat
        self.hidden2_dim = hidden2_dim
        self.gcn_layers = gcn_layers
        self.noise_scale = noise_scale
        if use_gat:
            self.base_gcn = GraphAttentionSparse(input_dim, hidden1_dim, dropout=dropout, num_heads=num_heads)
            self.gcn_mean = GraphAttentionSparse(hidden1_dim, hidden2_dim, dropout=dropout, num_heads=num_heads)
            self.gcn_logstddev = GraphAttentionSparse(hidden1_dim, hidden2_dim, dropout=dropout, num_heads=num_heads)
        elif gcn_layers == 1:
            # 单层 GCN: 跳过 base_gcn, 直接从 input 到 mean/std (1 次聚合)
            self.base_gcn = nn.Identity()
            self.gcn_mean = GraphConvSparse(input_dim, hidden2_dim, activation=None,
                                            use_pairnorm=use_pairnorm, pairnorm_center=pairnorm_center)
            self.gcn_logstddev = GraphConvSparse(input_dim, hidden2_dim, activation=None,
                                                 use_pairnorm=use_pairnorm, pairnorm_center=pairnorm_center)
        else:
            self.base_gcn = GraphConvSparse(input_dim, hidden1_dim, use_pairnorm=use_pairnorm, pairnorm_center=pairnorm_center)
            self.gcn_mean = GraphConvSparse(hidden1_dim, hidden2_dim, activation=None, use_pairnorm=use_pairnorm, pairnorm_center=pairnorm_center)
            self.gcn_logstddev = GraphConvSparse(hidden1_dim, hidden2_dim, activation=None, use_pairnorm=use_pairnorm, pairnorm_center=pairnorm_center)

    def encoder(self, X, adj):
        if isinstance(self.base_gcn, nn.Identity):
            hidden = X  # 单层: 直接用输入
        else:
            hidden = self.base_gcn(X, adj)
        self.mean = self.gcn_mean(hidden, adj)
        self.logstd = self.gcn_logstddev(hidden, adj)
        self.mean = torch.clamp(self.mean, min=-10, max=10)
        self.logstd = torch.clamp(self.logstd, min=-10, max=10)
        noise = torch.randn_like(self.mean) * self.noise_scale
        sampled_z = self.mean + torch.exp(self.logstd) * noise
        return F.normalize(sampled_z, p=2, dim=1)  # L2 normalize for cosine similarity

    def forward(self, X, adj):
        Z = self.encoder(X, adj)
        A_pred = torch.matmul(Z, Z.t())
        return A_pred, self.mean, self.logstd


class Linear_Encoder(nn.Module):
    """线性编码器 — 默认 3层+BN; v0=True 为最初模型 2层无BN; v0_bn=True 为 2层+BN"""
    def __init__(self, input_size, hidden_size, latent_size, dropout=0.3, v0=False, v0_bn=False):
        super().__init__()
        if v0 or v0_bn:
            # ★ 2 层结构 (最初模型, models.py); v0_bn 在 ReLU 前加 BatchNorm
            self.linear1 = nn.Linear(input_size, hidden_size)
            self.linear2 = nn.Linear(hidden_size, latent_size)
            self.bn = nn.BatchNorm1d(hidden_size) if v0_bn else None
            self.dropout = nn.Dropout(0.2)
            self.net = None
        else:
            self.net = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.BatchNorm1d(hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, latent_size)
            )
            self.linear1 = self.linear2 = None

    def forward(self, x):
        if self.net is None:
            x = self.linear1(x)
            if self.bn is not None:
                x = self.bn(x)
            x = F.relu(x)
            x = self.dropout(x)
            x = self.linear2(x)
            return x
        return self.net(x)


class AttentionFusion(nn.Module):
    """注意力融合: 细胞特征 attend 到基因嵌入"""
    def __init__(self, cell_dim, gene_num, dropout=0.2):
        super().__init__()
        self.attn_proj = nn.Linear(cell_dim, gene_num)
        self.dropout = nn.Dropout(dropout)

    def forward(self, cell_feat, gene_embed):
        N = cell_feat.size(0)
        alpha = self.attn_proj(self.dropout(cell_feat))
        alpha = F.softmax(alpha / (gene_embed.size(1) ** 0.5), dim=1)
        self.alpha_out = alpha  # ★ hook: spot→gene 注意力权重 [N,gene_num] (只存不改计算)
        out = torch.matmul(alpha, gene_embed)
        global_gene = torch.mean(gene_embed, dim=0, keepdim=True).expand(N, -1)
        return torch.clamp(out + 0.1 * global_gene, min=-10, max=10)

