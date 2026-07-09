# ==========================================
# SpaComNet 训练脚本 (完整版)
# 特性: 多路径批量处理 | 停滞检测软重置 | 熵正则 | 小样本降容 | 时间记录 | 日志保存
# ==========================================
import os
import sys
import time
import json
import math
import pandas as pd
import torch.nn.functional as F
from torch import nn
import torch
import torch.optim as optim
from scipy.sparse import csr_matrix
import scipy.sparse as sp
import numpy as np
import warnings
import glob
import random

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
warnings.filterwarnings("ignore")
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

# ==================== 路径配置 ====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) != 'SpaComNet1' else SCRIPT_DIR

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from model import args as args_config
    USING_EXTERNAL_ARGS = True
    print(f"✅ 已加载 model/args.py 配置")
    print(f"   项目根目录: {ROOT}")
    print(f"   配置数据根目录: {args_config.data_root}")
except ImportError as e:
    USING_EXTERNAL_ARGS = False
    print(f"⚠️ 无法导入 model.args: {e}")
    class DummyArgs:
        data_root = "Dataset/GSE175540"
        learning_rate = 0.0001
        num_epoch = 200
        hidden_size = 512
        latent_size = 256
        dropout = 0.3
        use_gat = False
        fusion_mode = 'gated'
        expr_prior = 0.65
        focal_warmup_epochs = 20
    args_config = DummyArgs()

# ==================== 超参数读取 ====================
HIDDEN_SIZE = getattr(args_config, 'hidden_size', 1024)
LATENT_SIZE = getattr(args_config, 'latent_size', 512)
DROPOUT = getattr(args_config, 'dropout', 0.3)
USE_GAT = getattr(args_config, 'use_gat', False)
NUM_EPOCH = getattr(args_config, 'num_epoch', 400)
LEARNING_RATE = getattr(args_config, 'learning_rate', 0.0001)
FUSION_MODE = getattr(args_config, 'fusion_mode', 'gated')
EXPR_PRIOR = getattr(args_config, 'expr_prior', 0.65)
FOCAL_WARMUP = getattr(args_config, 'focal_warmup_epochs', 20)

# ==================== 模型定义 ====================
class GraphConvSparse(nn.Module):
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

class GraphAttentionSparse(nn.Module):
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
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, use_gat=False, num_heads=4, dropout=0.2):
        super().__init__()
        self.use_gat = use_gat
        self.hidden2_dim = hidden2_dim
        if use_gat:
            self.base_gcn = GraphAttentionSparse(input_dim, hidden1_dim, dropout=dropout, num_heads=num_heads)
            self.gcn_mean = GraphAttentionSparse(hidden1_dim, hidden2_dim, dropout=dropout, num_heads=num_heads)
            self.gcn_logstddev = GraphAttentionSparse(hidden1_dim, hidden2_dim, dropout=dropout, num_heads=num_heads)
        else:
            self.base_gcn = GraphConvSparse(input_dim, hidden1_dim)
            self.gcn_mean = GraphConvSparse(hidden1_dim, hidden2_dim, activation=None)
            self.gcn_logstddev = GraphConvSparse(hidden1_dim, hidden2_dim, activation=None)

    def encoder(self, X, adj):
        hidden = self.base_gcn(X, adj)
        self.mean = self.gcn_mean(hidden, adj)
        self.logstd = self.gcn_logstddev(hidden, adj)
        self.mean = torch.clamp(self.mean, min=-10, max=10)
        self.logstd = torch.clamp(self.logstd, min=-10, max=10)
        noise = torch.randn_like(self.mean) * 0.1
        sampled_z = self.mean + torch.exp(self.logstd) * noise
        return F.normalize(sampled_z, p=2, dim=1)

    def forward(self, X, adj):
        Z = self.encoder(X, adj)
        A_pred = torch.matmul(Z, Z.t())
        return A_pred, self.mean, self.logstd

class Linear_Encoder(nn.Module):
    def __init__(self, input_size, hidden_size, latent_size, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, latent_size)
        )
    def forward(self, x):
        return self.net(x)

class AttentionFusion(nn.Module):
    def __init__(self, cell_dim, gene_num, dropout=0.2):
        super().__init__()
        self.attn_proj = nn.Linear(cell_dim, gene_num)
        self.dropout = nn.Dropout(dropout)
    def forward(self, cell_feat, gene_embed):
        N = cell_feat.size(0)
        alpha = self.attn_proj(self.dropout(cell_feat))
        alpha = F.softmax(alpha / np.sqrt(gene_embed.size(1)), dim=1)
        out = torch.matmul(alpha, gene_embed)
        global_gene = torch.mean(gene_embed, dim=0, keepdim=True).expand(N, -1)
        return torch.clamp(out + 0.1 * global_gene, min=-10, max=10)

# ==================== 融合模块 ====================
class GatedFusion(nn.Module):
    """Sigmoid软边界门控，支持先验初始化与动态重置"""
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3, expr_prior=0.65):
        super().__init__()
        self.expr_prior = expr_prior
        self.gate = nn.Sequential(
            nn.Linear(expr_dim + image_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )
        # 根据 expr_prior 初始化 bias
        raw_expr = max(0.01, min(0.99, (expr_prior - 0.1) / 0.8))
        raw_img  = max(0.01, min(0.99, (1 - expr_prior - 0.1) / 0.8))
        bias_expr = math.log(raw_expr / (1 - raw_expr))
        bias_img  = math.log(raw_img  / (1 - raw_img))
        self.gate[-1].bias.data = torch.tensor([bias_expr, bias_img])

        self.expr_proj  = nn.Linear(expr_dim, output_dim) if expr_dim != output_dim else nn.Identity()
        self.image_proj = nn.Linear(image_dim, output_dim) if image_dim != output_dim else nn.Identity()

    def forward(self, expr_feat, image_feat):
        concat_input = torch.cat([expr_feat, image_feat], dim=1)
        alpha = self.gate(concat_input)
        raw = torch.sigmoid(alpha)
        gates = 0.1 + 0.8 * raw
        gates = gates / gates.sum(dim=1, keepdim=True)
        expr_proj  = self.expr_proj(expr_feat)
        image_proj = self.image_proj(image_feat)
        gate_expr  = gates[:, 0:1]
        gate_image = gates[:, 1:2]
        fused = gate_expr * expr_proj + gate_image * image_proj
        return fused, gates

    def reset_weights(self, new_prior=None):
        """软重置：只改bias，不动前面层"""
        if new_prior is None:
            new_prior = self.expr_prior
        device = self.gate[-1].bias.device
        raw_expr = max(0.01, min(0.99, (new_prior - 0.1) / 0.8))
        raw_img  = max(0.01, min(0.99, (1 - new_prior - 0.1) / 0.8))
        bias_expr = math.log(raw_expr / (1 - raw_expr))
        bias_img  = math.log(raw_img  / (1 - raw_img))
        self.gate[-1].bias.data = torch.tensor([bias_expr, bias_img], dtype=torch.float32).to(device)

class FiLMFusion(nn.Module):
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3):
        super().__init__()
        self.gamma_gen = nn.Sequential(nn.Linear(expr_dim, image_dim), nn.LayerNorm(image_dim), nn.Sigmoid())
        self.beta_gen = nn.Sequential(nn.Linear(expr_dim, image_dim), nn.LayerNorm(image_dim))
        self.fusion_proj = nn.Sequential(
            nn.Linear(image_dim + expr_dim, output_dim), nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(output_dim))
    def forward(self, expr_feat, image_feat):
        gamma = self.gamma_gen(expr_feat)
        beta = self.beta_gen(expr_feat)
        modulated_image = gamma * image_feat + beta
        concat = torch.cat([expr_feat, modulated_image], dim=1)
        fused = self.fusion_proj(concat)
        expr_strength = gamma.mean(dim=1, keepdim=True)
        weights = torch.cat([expr_strength, 1.0 - expr_strength], dim=1)
        return fused, weights

class BiFiLMFusion(nn.Module):
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3):
        super().__init__()
        self.expr_to_img_gamma = nn.Sequential(nn.Linear(expr_dim, image_dim), nn.LayerNorm(image_dim), nn.Sigmoid())
        self.expr_to_img_beta  = nn.Sequential(nn.Linear(expr_dim, image_dim), nn.LayerNorm(image_dim))
        self.img_to_expr_gamma = nn.Sequential(nn.Linear(image_dim, expr_dim), nn.LayerNorm(expr_dim), nn.Sigmoid())
        self.img_to_expr_beta  = nn.Sequential(nn.Linear(image_dim, expr_dim), nn.LayerNorm(expr_dim))
        self.fusion_proj = nn.Sequential(
            nn.Linear(expr_dim + image_dim, output_dim), nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(output_dim))
    def forward(self, expr_feat, image_feat):
        gamma_ie = self.img_to_expr_gamma(image_feat)
        beta_ie = self.img_to_expr_beta(image_feat)
        modulated_expr = gamma_ie * expr_feat + beta_ie
        gamma_ei = self.expr_to_img_gamma(expr_feat)
        beta_ei = self.expr_to_img_beta(expr_feat)
        modulated_image = gamma_ei * image_feat + beta_ei
        concat = torch.cat([modulated_expr, modulated_image], dim=1)
        fused = self.fusion_proj(concat)
        img_dominance = gamma_ie.mean(dim=1, keepdim=True)
        weights = torch.cat([1.0 - img_dominance, img_dominance], dim=1)
        return fused, weights

class HadamardFusion(nn.Module):
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3):
        super().__init__()
        self.expr_proj = nn.Linear(expr_dim, output_dim)
        self.image_proj = nn.Linear(image_dim, output_dim)
        self.interact = nn.Sequential(nn.Linear(output_dim * 2, output_dim), nn.Sigmoid())
        self.fusion = nn.Sequential(nn.Linear(output_dim, output_dim), nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(output_dim))
    def forward(self, expr_feat, image_feat):
        e = self.expr_proj(expr_feat)
        i = self.image_proj(image_feat)
        h = e * i
        g = self.interact(torch.cat([e, i], dim=1))
        mixed = h + g * e + (1 - g) * i
        fused = self.fusion(mixed)
        expr_strength = g.mean(dim=1, keepdim=True)
        weights = torch.cat([expr_strength, 1.0 - expr_strength], dim=1)
        return fused, weights

# ==================== SpaComNet ====================
class SpaComNet(nn.Module):
    def __init__(self, Image_input_size, Expression_input_size, GRN_Input_size, 
                 hidden_size, latent_size, use_gat=False, dropout=0.3,
                 fusion_mode='gated', expr_prior=0.65):
        super().__init__()
        self.Image_Encoder = Linear_Encoder(Image_input_size, hidden_size, latent_size, dropout)
        self.Expression_Encoder = Linear_Encoder(Expression_input_size, hidden_size, latent_size, dropout)
        self.GRN_Encoder = VGAE(GRN_Input_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout)
        self.fusion_mode = fusion_mode

        if fusion_mode == 'gated':
            self.GatedFusion = GatedFusion(latent_size, latent_size, 2*latent_size, dropout, expr_prior=expr_prior)
        elif fusion_mode == 'film':
            self.GatedFusion = FiLMFusion(latent_size, latent_size, 2*latent_size, dropout)
        elif fusion_mode == 'bifilm':
            self.GatedFusion = BiFiLMFusion(latent_size, latent_size, 2*latent_size, dropout)
        elif fusion_mode == 'hadamard':
            self.GatedFusion = HadamardFusion(latent_size, latent_size, 2*latent_size, dropout)
        else:
            raise ValueError(f"不支持的融合模式: {fusion_mode}")

        self.AttentionFusion = AttentionFusion(2*latent_size, Expression_input_size, dropout)
        self.Cell_Encoder = VGAE(latent_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout)

        self.linear_decoder = nn.Sequential(
            nn.Linear(2*latent_size, hidden_size), nn.ReLU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, Expression_input_size)
        )
        self.global_residual_proj = nn.Linear(Expression_input_size, 2*latent_size)
        nn.init.xavier_uniform_(self.global_residual_proj.weight)

    def reset_fusion_weights(self, new_prior=None):
        if hasattr(self.GatedFusion, 'reset_weights'):
            self.GatedFusion.reset_weights(new_prior)
            print(f"♻️  门控权重已软重置 (prior={new_prior:.2f})")

    def forward(self, X, adj, image_feature, GRN, training=True):
        N, G = X.shape
        if training:
            mask = torch.empty_like(X).bernoulli_(0.9) / 0.9
            X = X * mask
        image_emb = self.Image_Encoder(image_feature)
        expr_emb = self.Expression_Encoder(X)
        fusion_emb, fusion_gates = self.GatedFusion(expr_emb, image_emb)
        global_res = self.global_residual_proj(X)
        fusion_emb = fusion_emb + 0.05 * global_res
        gene_feat = X.t()
        _, gene_mean, _ = self.GRN_Encoder(gene_feat, GRN)
        cell_repr = self.AttentionFusion(fusion_emb, gene_mean)
        count = self.linear_decoder(fusion_emb)
        _, cell_mean, cell_std = self.Cell_Encoder(cell_repr, adj)
        Z = F.normalize(cell_mean, p=2, dim=1)
        rec_adj = torch.matmul(Z, Z.t())
        return rec_adj, count, cell_mean, cell_std, Z, fusion_gates

# ==================== 训练工具函数 ====================
def focal_loss_bce(inputs, targets, pos_weight=None, gamma=2., alpha=0.25):
    bce = F.binary_cross_entropy_with_logits(inputs, targets, pos_weight=pos_weight, reduction='none')
    probs = torch.sigmoid(inputs)
    p_t = probs * targets + (1 - probs) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * (1. - p_t) ** gamma * bce
    return loss.mean()

def hard_negative_mining(Z, adj_label_dense, num_neg, device):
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

def spatial_loss(Z, coords, threshold=100):
    dist = torch.cdist(coords, coords)
    spatial_neighbors = (dist < threshold).float()
    z_sim = torch.matmul(Z, Z.t())
    return F.binary_cross_entropy_with_logits(z_sim, spatial_neighbors)

def mask_test_edges(adj):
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
    adj_train = sp.csr_matrix((np.ones(train_edges.shape[0]), 
                               (train_edges[:, 0], train_edges[:, 1])), 
                              shape=adj.shape)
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

def get_acc(adj_rec, adj_label, mask=None):
    if mask is None:
        N = adj_rec.size(0)
        mask = ~torch.eye(N, dtype=torch.bool, device=adj_rec.device)
    return ((adj_rec[mask] > 0.5).float() == adj_label[mask]).float().mean()

def get_scores(edges_pos, edges_neg, adj_rec, adj_orig):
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

# ==================== 数据加载 ====================
def discover_datasets_in_path(path):
    if not os.path.exists(path):
        return []
    if os.path.exists(os.path.join(path, "spatial")):
        return [(path, os.path.basename(path))]
    datasets = []
    for item in sorted(os.listdir(path)):
        if item.startswith('.') or item in ['result', '__pycache__', 'TFTG', 'L_R_file']:
            continue
        sub_path = os.path.join(path, item)
        if os.path.isdir(sub_path):
            spatial_dir = os.path.join(sub_path, "spatial")
            if os.path.exists(spatial_dir) and os.path.isdir(spatial_dir):
                has_data = (glob.glob(os.path.join(spatial_dir, "*_count.tsv")) or 
                           glob.glob(os.path.join(spatial_dir, "count.tsv")) or
                           os.path.exists(os.path.join(spatial_dir, "image_feature.csv")))
                if has_data:
                    datasets.append((sub_path, item))
    return datasets

def resolve_paths_for_dataset(dataset_path, dataset_name):
    paths = {}
    spatial_dir = os.path.join(dataset_path, "spatial")
    count_candidates = glob.glob(os.path.join(spatial_dir, "*_count.tsv"))
    paths['count'] = count_candidates[0] if count_candidates else os.path.join(spatial_dir, "count.tsv")
    coord_candidates = glob.glob(os.path.join(spatial_dir, "*tissue_positions*.csv"))
    paths['coord'] = coord_candidates[0] if coord_candidates else os.path.join(spatial_dir, "tissue_positions_list.csv")
    grn_candidates = glob.glob(os.path.join(spatial_dir, "*_GRAN_matrix.csv"))
    paths['grn'] = grn_candidates[0] if grn_candidates else os.path.join(spatial_dir, "GRAN_matrix.csv")
    paths['image'] = os.path.join(spatial_dir, "image_feature.csv")
    paths['adj'] = os.path.join(spatial_dir, "adjacency_matrix.csv")
    parent_dir = os.path.basename(os.path.dirname(dataset_path))
    current_name = dataset_name
    if parent_dir.startswith("GSE"):
        result_dir = os.path.join(ROOT, "result", parent_dir, current_name)
    else:
        result_dir = os.path.join(ROOT, "result", f"{parent_dir}_{current_name}")
    paths['result'] = result_dir
    paths['model'] = os.path.join(result_dir, "SpaComNet_best.pth")
    paths['dataset_name'] = current_name
    os.makedirs(result_dir, exist_ok=True)
    return paths

def load_processed_data_from_paths(paths):
    print(f"\n📂 加载数据: {paths['dataset_name']}")
    for key in ['count', 'coord', 'grn', 'image', 'adj']:
        if not os.path.exists(paths[key]):
            raise FileNotFoundError(f"找不到文件: {paths[key]}")
    count = pd.read_csv(paths['count'], sep="\t", index_col=0)
    cell_feature = count.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32).values
    N, G = cell_feature.shape
    print(f"✓ 表达矩阵: {N}细胞 × {G}基因")
    coord_df = pd.read_csv(paths['coord'])
    if 'x' in coord_df.columns and 'y' in coord_df.columns:
        coords = coord_df[['x', 'y']].values
    else:
        coords = coord_df.iloc[:, -2:].values
    coords = coords[:N].astype(np.float32)
    print(f"✓ 坐标: {len(coords)} spots")
    grn_df = pd.read_csv(paths['grn'], index_col=0)
    grn_df = grn_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in grn_df.columns:
        grn_df[col] = pd.to_numeric(grn_df[col], errors='coerce').fillna(0)
    GRAN_matrix = grn_df.astype(np.float32).values
    print(f"✓ GRN: {GRAN_matrix.shape}")
    image_df = pd.read_csv(paths['image'], index_col=0)
    image_df = image_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in image_df.columns:
        image_df[col] = pd.to_numeric(image_df[col], errors='coerce').fillna(0)
    image_matrix = image_df.astype(np.float32).values
    print(f"✓ 图像: {image_matrix.shape}")
    adj_df = pd.read_csv(paths['adj'])
    adj_df = adj_df.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    cell_adj = adj_df.values
    print(f"✓ 邻接: {cell_adj.shape}")
    return cell_feature, GRAN_matrix, image_matrix, cell_adj, coords

# ==================== 核心训练函数 ====================
def train_single_dataset(paths):
    # 进程隔离
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    import gc
    gc.collect()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dataset_name = paths['dataset_name']
    result_dir = paths['result']

    # ========== 时间记录 ==========
    start_time = time.time()
    start_time_str = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*70}")
    print(f"⏰ 数据集 [{dataset_name}] 训练开始: {start_time_str}")
    print(f"{'='*70}")

    # 日志记录器
    log_entries = []
    def log(msg):
        print(msg)
        log_entries.append(msg)

    log(f"\n🔧 实际使用的超参数:")
    log(f"   Hidden: {HIDDEN_SIZE}, Latent: {LATENT_SIZE}")
    log(f"   Epoch: {NUM_EPOCH}, LR: {LEARNING_RATE}")
    log(f"   融合模式: {FUSION_MODE}, 表达先验: {EXPR_PRIOR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"\n🖥️  设备: {device}")
    if device.type == 'cuda':
        log(f"   GPU: {torch.cuda.get_device_name(0)}")

    # 加载数据
    cell_feature_np, GRAN_matrix_np, image_matrix_np, cell_adj_np, coords_np = load_processed_data_from_paths(paths)
    N, G = cell_feature_np.shape
    I = image_matrix_np.shape[1]

    # 小样本降容
    if N < 1500:
        actual_hidden = HIDDEN_SIZE // 2
        actual_latent = LATENT_SIZE // 2
        actual_dropout = min(DROPOUT + 0.2, 0.7)
        log(f"⚠️  小样本数据集(N={N})，自动降容: Hidden={actual_hidden}, Latent={actual_latent}, Dropout={actual_dropout}")
    else:
        actual_hidden, actual_latent, actual_dropout = HIDDEN_SIZE, LATENT_SIZE, DROPOUT

    expr_prior = EXPR_PRIOR

    cell_feature = torch.tensor(cell_feature_np).to(device)
    image_matrix = torch.tensor(image_matrix_np).to(device)
    coords = torch.tensor(coords_np).to(device)

    # 图数据准备
    cell_adj = csr_matrix(cell_adj_np)
    adj_orig = cell_adj - sp.dia_matrix((cell_adj.diagonal()[np.newaxis, :], [0]), shape=cell_adj.shape)
    adj_orig.eliminate_zeros()
    adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false = mask_test_edges(adj_orig)

    def to_sparse_tensor(mat):
        coo = mat.tocoo()
        indices = torch.LongTensor(np.vstack((coo.row, coo.col)))
        values = torch.FloatTensor(coo.data)
        return torch.sparse_coo_tensor(indices, values, coo.shape).to(device)

    adj_norm = to_sparse_tensor(adj_train)
    GRN_norm = to_sparse_tensor(csr_matrix(GRAN_matrix_np))
    adj_label = to_sparse_tensor(adj_train + sp.eye(adj_train.shape[0]))

    # 动态Gamma
    num_pos = adj_train.sum()
    num_neg = adj_train.shape[0]**2 - num_pos - adj_train.shape[0]
    imbalance_ratio = float(num_neg / num_pos) if num_pos > 0 else 1000.0
    def get_adaptive_gamma(ratio):
        if ratio > 1000: return 5.0
        elif ratio > 200: return 4.0
        elif ratio > 50: return 3.0
        elif ratio > 10: return 2.0
        else: return 1.0
    adaptive_gamma = get_adaptive_gamma(imbalance_ratio)
    pos_weight = torch.tensor([num_neg / num_pos * 0.1]).to(device)
    log(f"⚖️  类别不平衡比例 1:{imbalance_ratio:.1f}, 自适应 Gamma: {adaptive_gamma}")

    # 模型初始化
    model = SpaComNet(
        Image_input_size=I, Expression_input_size=G, GRN_Input_size=N,
        hidden_size=actual_hidden, latent_size=actual_latent,
        use_gat=USE_GAT, dropout=actual_dropout,
        fusion_mode=FUSION_MODE, expr_prior=expr_prior
    ).to(device)

    log(f"📊 参数量: {sum(p.numel() for p in model.parameters()):,}")
    log(f"🔧 融合模式: {FUSION_MODE} | 动态 Gamma | 小样本适配={'✅' if N<1500 else '❌'}")

    optimizer = optim.AdamW([
        {'params': model.Image_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.Expression_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.GRN_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.Cell_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.AttentionFusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 0},
        {'params': model.GatedFusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 1e-5},
        {'params': model.linear_decoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
    ], lr=LEARNING_RATE)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-7)

    best_val_roc = 0.0
    patience_counter = 0
    max_patience = 60 if N < 1500 else 40
    early_stop_start_epoch = 100
    train_acc_history = []
    stagnation_counter = 0
    last_reset_epoch = -50
    reset_count = 0  # 记录重置次数
    train_edges_tensor = torch.LongTensor(train_edges).to(device)

    # 权重历史记录
    weight_history = []

    log(f"\n⏳ 开始训练 ({NUM_EPOCH} epochs)...")
    for epoch in range(NUM_EPOCH):
        model.train()
        optimizer.zero_grad()
        t0 = time.time()

        rec_adj, count_recon, cell_mean, cell_std, Z, fusion_gates = model(
            cell_feature, adj_norm, image_matrix, GRN_norm, training=True
        )
        adj_label_dense = adj_label.to_dense()

        gamma_eff = 1.0 if epoch < FOCAL_WARMUP else adaptive_gamma
        loss_bce = focal_loss_bce(
            rec_adj.view(-1), adj_label_dense.view(-1),
            pos_weight=pos_weight, gamma=gamma_eff, alpha=0.25
        )

        # Hard Negative Mining
        loss_hard = 0
        if epoch % 5 == 0 and epoch > 30 and N >= 1500:
            hard_negs = hard_negative_mining(Z.detach(), adj_label_dense, num_neg=len(train_edges), device=device)
            Z_norm = F.normalize(Z, p=2, dim=1)
            hard_sim = torch.sum(Z_norm[hard_negs[:, 0]] * Z_norm[hard_negs[:, 1]], dim=1) / 0.05
            easy_sim = torch.sum(Z_norm[train_edges_tensor[:, 0]] * Z_norm[train_edges_tensor[:, 1]], dim=1) / 0.05
            loss_hard = -torch.mean(easy_sim) + torch.mean(F.relu(hard_sim - easy_sim.mean() + 0.5))

        # 空间约束
        loss_spatial_near = spatial_loss(Z, coords, threshold=50) * 0.02
        loss_spatial_far  = spatial_loss(Z, coords, threshold=200) * 0.005
        loss_spatial = loss_spatial_near + loss_spatial_far

        kl_weight = min(0.05, epoch * 0.001) if epoch > 20 else 0.0
        kl_loss = -0.5 * torch.mean(1 + 2*cell_std - cell_mean.pow(2) - torch.exp(2*cell_std))
        kl_loss = torch.clamp(kl_loss, 0, 10)

        # ========== 熵正则（修复版：加大权重）==========
        gate_entropy = -torch.sum(fusion_gates * torch.log(fusion_gates + 1e-8), dim=1).mean()
        entropy_weight = getattr(args_config, 'entropy_reg_weight', 0.5)
        entropy_target = getattr(args_config, 'entropy_reg_target', 0.6)
        entropy_reg = entropy_weight * F.relu(entropy_target - gate_entropy)

        # ========== 表达重建损失（修复多模态坍塌的核心）==========
        count_loss = 0
        expr_recon_weight = getattr(args_config, 'expr_recon_weight', 0.1)
        expr_warmup = getattr(args_config, 'expr_recon_warmup', 20)
        if expr_recon_weight > 0 and epoch >= expr_warmup:
            if FUSION_MODE != 'img_only':
                count_loss = expr_recon_weight * F.mse_loss(count_recon, cell_feature)

        total_loss = (loss_bce + 0.3 * loss_hard + kl_weight * kl_loss
                      + loss_spatial + entropy_reg + count_loss)

        if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        # 验证
        if epoch % 5 == 0 or epoch == NUM_EPOCH - 1:
            model.eval()
            with torch.no_grad():
                rec_adj_val, _, _, _, _, gates_val = model(
                    cell_feature, adj_norm, image_matrix, GRN_norm, training=False
                )
                rec_prob = torch.sigmoid(rec_adj_val)
                train_acc = get_acc(rec_prob, adj_label_dense)
                val_roc, val_ap = get_scores(val_edges, val_edges_false, rec_prob.cpu().numpy(), adj_orig)
                train_acc_history.append(train_acc.item() if torch.is_tensor(train_acc) else train_acc)

                # 记录权重历史
                if gates_val is not None:
                    expr_w = gates_val[:,0].mean().item()
                    img_w = gates_val[:,1].mean().item()
                    weight_history.append({
                        'epoch': epoch,
                        'expr_weight': round(expr_w, 4),
                        'img_weight': round(img_w, 4),
                        'entropy': round(gate_entropy.item(), 4),
                        'val_roc': round(val_roc, 4)
                    })

                # 每50 epoch打印监控
                if epoch % 50 == 0 and gates_val is not None:
                    e_mean = gates_val[:,0].mean().item()
                    i_mean = gates_val[:,1].mean().item()
                    log(f"\n{'='*60}")
                    log(f"🔍 [门控诊断 Epoch {epoch}] {FUSION_MODE.upper()} 模式")
                    log(f"   表达权重: {e_mean:.4f}±{gates_val[:,0].std().item():.3f} | "
                        f"图像权重: {i_mean:.4f}±{gates_val[:,1].std().item():.3f}")
                    log(f"   门控熵:  {gate_entropy:.4f} (目标≥0.6, 最大=0.693)")
                    if e_mean < 0.25:
                        log(f"   ⚠️ 警告：表达权重过低！门控可能已坍塌到图像模态")
                    elif e_mean < 0.35:
                        log(f"   ⚡ 表达权重偏低，模型正在平衡中...")
                    else:
                        log(f"   ✅ 双模态权重均衡，融合正常工作")
                    log(f"{'='*60}\n")

                # ========== 停滞检测 + 软重置 ==========
                if epoch >= 20 and (epoch - last_reset_epoch) > 50:
                    recent_acc = train_acc_history[-20:]
                    acc_range = max(recent_acc) - min(recent_acc)
                    if acc_range < 0.02:
                        stagnation_counter += 1
                        if stagnation_counter >= 1:
                            log(f"\n🚨 Epoch {epoch}: 训练停滞 detected (Train Acc 波动 {acc_range:.4f})")
                            expr_w = gates_val[:,0].mean().item()
                            img_w  = gates_val[:,1].mean().item()
                            log(f"   当前权重 → 表达:{expr_w:.2f} 图像:{img_w:.2f}")
                            if expr_w > img_w:
                                new_prior = max(0.35, expr_prior - 0.20)
                                log(f"   → 表达垄断，执行软重置：降低表达先验至 {new_prior:.2f}")
                            else:
                                new_prior = expr_prior
                                log(f"   → 执行标准软重置")
                            model.reset_fusion_weights(new_prior=new_prior)
                            # 短暂冲高门控LR
                            for pg in optimizer.param_groups:
                                if any('GatedFusion' in str(p) for p in pg['params']):
                                    pg['lr'] = LEARNING_RATE * 20
                                    log(f"   → 门控 LR 短暂冲至 {pg['lr']:.6f}")
                            last_reset_epoch = epoch
                            stagnation_counter = 0
                            reset_count += 1
                    else:
                        stagnation_counter = 0
                # =========================================

                if val_roc > best_val_roc:
                    best_val_roc = val_roc
                    patience_counter = 0
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_roc': val_roc
                    }, paths['model'])
                    log(f"📈 Epoch {epoch}: 最佳 Val ROC {val_roc:.4f}")
                else:
                    if epoch >= early_stop_start_epoch:
                        patience_counter += 1

                scheduler.step(val_roc)
                count_info = f" | Recon={count_loss.item():.4f}" if isinstance(count_loss, torch.Tensor) and count_loss.item() > 0 else ""
                gate_info = ""
                if gates_val is not None:
                    gate_info = (f" | Gate[E:{gates_val[:,0].mean():.3f} "
                                 f"I:{gates_val[:,1].mean():.3f}] H={gate_entropy:.3f}")
                log(f"Epoch {epoch:3d} | Loss: {total_loss.item():.4f} | Train: {train_acc:.4f} | Val: {val_roc:.4f}{count_info}{gate_info} | {time.time()-t0:.2f}s")

                if patience_counter >= max_patience and epoch >= early_stop_start_epoch:
                    log(f"⏹ 早停 (epoch {epoch})")
                    break

    # 测试
    checkpoint = torch.load(paths['model'], weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    with torch.no_grad():
        rec_adj_test, _, _, _, _, _ = model(
            cell_feature, adj_norm, image_matrix, GRN_norm, training=False
        )
        rec_prob_test = torch.sigmoid(rec_adj_test).cpu().numpy()
        test_roc, test_ap = get_scores(test_edges, test_edges_false, rec_prob_test, adj_orig)

    # ========== 结束时间记录 ==========
    end_time = time.time()
    end_time_str = time.strftime("%Y-%m-%d %H:%M:%S")
    elapsed = end_time - start_time
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)

    log(f"\n{'='*50}")
    log(f"✅ 最佳验证 ROC: {best_val_roc:.4f}")
    log(f"✅ 测试集 ROC: {test_roc:.4f}")
    log(f"✅ 测试集 AP:  {test_ap:.4f}")
    log(f"{'='*50}")
    log(f"⏰ 训练结束: {end_time_str}")
    log(f"⏱️  总耗时: {hours}h {minutes}m {seconds}s")

    # 保存 recon_prob 和 metrics
    np.savetxt(os.path.join(result_dir, "recon_prob.csv"), rec_prob_test, delimiter=',')
    pd.DataFrame({'test_roc': [test_roc], 'test_ap': [test_ap]}).to_csv(
        os.path.join(result_dir, "metrics.csv"), index=False
    )

    # ========== 保存训练日志文件 ==========
    log_path = os.path.join(result_dir, "training_log.txt")
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"=== SpaComNet 训练日志 ===\n")
        f.write(f"数据集: {dataset_name}\n")
        f.write(f"开始时间: {start_time_str}\n")
        f.write(f"结束时间: {end_time_str}\n")
        f.write(f"总耗时: {hours}h {minutes}m {seconds}s\n")
        f.write(f"细胞数: {N} | 基因数: {G} | 图像维度: {I}\n")
        f.write(f"超参数: Hidden={actual_hidden}, Latent={actual_latent}, Dropout={actual_dropout:.1f}\n")
        f.write(f"融合模式: {FUSION_MODE} | 表达先验: {expr_prior}\n")
        f.write(f"类别不平衡: 1:{imbalance_ratio:.1f} | 自适应Gamma: {adaptive_gamma}\n")
        f.write(f"软重置次数: {reset_count}\n")
        f.write(f"\n=== 关键指标 ===\n")
        f.write(f"最佳验证 ROC: {best_val_roc:.4f}\n")
        f.write(f"测试集 ROC: {test_roc:.4f}\n")
        f.write(f"测试集 AP: {test_ap:.4f}\n")
        f.write(f"\n=== 权重历史 (每5 epoch) ===\n")
        for wh in weight_history:
            f.write(f"Epoch {wh['epoch']:3d}: 表达={wh['expr_weight']:.4f}, 图像={wh['img_weight']:.4f}, "
                   f"熵={wh['entropy']:.4f}, ValROC={wh['val_roc']:.4f}\n")
        f.write(f"\n=== 完整训练日志 ===\n")
        for entry in log_entries:
            f.write(entry + "\n")
    log(f"📝 训练日志已保存: {log_path}")
    log(f"💾 结果保存目录: {result_dir}")

    # 返回结果字典（供汇总用）
    result_info = {
        'dataset': dataset_name,
        'n_cells': N,
        'n_genes': G,
        'img_dim': I,
        'hidden': actual_hidden,
        'latent': actual_latent,
        'dropout': actual_dropout,
        'fusion_mode': FUSION_MODE,
        'expr_prior': expr_prior,
        'imbalance_ratio': round(imbalance_ratio, 1),
        'adaptive_gamma': adaptive_gamma,
        'best_val_roc': round(best_val_roc, 4),
        'test_roc': round(test_roc, 4),
        'test_ap': round(test_ap, 4),
        'reset_count': reset_count,
        'start_time': start_time_str,
        'end_time': end_time_str,
        'elapsed_seconds': int(elapsed),
        'elapsed_formatted': f"{hours}h{minutes}m{seconds}s",
        'status': '✅ 成功'
    }

    return test_roc, test_ap, result_info

# ==================== 批量处理入口 ====================
def run_batch():
    data_root_config = args_config.data_root
    if isinstance(data_root_config, list):
        data_roots = data_root_config
        print(f"📝 检测到多路径列表，共 {len(data_roots)} 个路径:")
        for i, dr in enumerate(data_roots, 1):
            print(f"   {i}. {dr}")
    else:
        data_roots = [data_root_config]
        print(f"📝 单路径模式: {data_root_config}")

    all_results = []
    total_datasets = 0
    batch_start = time.time()
    batch_start_str = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n🚀 批量训练开始: {batch_start_str}")
    print(f"{'='*70}")

    for root_idx, current_root in enumerate(data_roots, 1):
        base_dir = os.path.normpath(os.path.join(ROOT, current_root))
        print(f"\n{'='*70}")
        print(f"🗂️  正在处理路径 [{root_idx}/{len(data_roots)}]: {current_root}")
        print(f"   绝对路径: {base_dir}")
        print(f"{'='*70}")

        if not os.path.exists(base_dir):
            print(f"❌ 路径不存在，跳过: {base_dir}")
            all_results.append({
                'dataset': os.path.basename(current_root),
                'test_roc': 0.0, 'test_ap': 0.0,
                'status': '❌ 路径不存在',
                'parent_path': current_root,
                'start_time': '-', 'end_time': '-', 'elapsed_formatted': '-'
            })
            continue

        datasets = discover_datasets_in_path(base_dir)
        if len(datasets) == 0:
            print(f"⚠️ 在 {current_root} 中未找到有效数据集")
            all_results.append({
                'dataset': os.path.basename(current_root),
                'test_roc': 0.0, 'test_ap': 0.0,
                'status': '❌ 无有效数据集',
                'parent_path': current_root,
                'start_time': '-', 'end_time': '-', 'elapsed_formatted': '-'
            })
            continue

        total_datasets += len(datasets)
        print(f"✅ 发现 {len(datasets)} 个数据集")

        for idx, (ds_path, ds_name) in enumerate(datasets, 1):
            print(f"\n{'='*70}")
            print(f"总进度: 路径 [{root_idx}/{len(data_roots)}] | 数据集 [{idx}/{len(datasets)}]")
            print(f"数据集名称: {ds_name}")
            print(f"{'='*70}")

            try:
                paths = resolve_paths_for_dataset(ds_path, ds_name)
                print(f"📁 结果将保存至: {paths['result']}")
                test_roc, test_ap, result_info = train_single_dataset(paths)
                result_info['parent_path'] = current_root
                all_results.append(result_info)
            except Exception as e:
                print(f"\n❌ {ds_name} 训练失败: {str(e)}")
                import traceback
                traceback.print_exc()
                end_time_str = time.strftime("%Y-%m-%d %H:%M:%S")
                all_results.append({
                    'dataset': ds_name,
                    'test_roc': 0.0, 'test_ap': 0.0,
                    'status': f'❌ 失败: {str(e)[:50]}',
                    'parent_path': current_root,
                    'start_time': '-', 'end_time': end_time_str,
                    'elapsed_formatted': '-',
                    'best_val_roc': 0.0, 'test_roc': 0.0, 'test_ap': 0.0,
                    'n_cells': 0, 'n_genes': 0, 'img_dim': 0,
                    'hidden': 0, 'latent': 0, 'dropout': 0.0,
                    'fusion_mode': FUSION_MODE, 'expr_prior': EXPR_PRIOR,
                    'imbalance_ratio': 0.0, 'adaptive_gamma': 0.0,
                    'reset_count': 0, 'elapsed_seconds': 0
                })
                continue

    # ========== 全局汇总 ==========
    batch_end = time.time()
    batch_elapsed = batch_end - batch_start
    batch_hours = int(batch_elapsed // 3600)
    batch_minutes = int((batch_elapsed % 3600) // 60)
    batch_seconds = int(batch_elapsed % 60)

    print(f"\n{'='*70}")
    print(f"🎉 全部处理完成！")
    print(f"   共处理 {len(data_roots)} 个路径，{total_datasets} 个数据集")
    print(f"   批量总耗时: {batch_hours}h {batch_minutes}m {batch_seconds}s")
    print(f"{'='*70}")

    # 按路径分组显示
    current_parent = None
    for r in all_results:
        if r.get('parent_path') != current_parent:
            print(f"\n📂 {r.get('parent_path', 'N/A')}:")
            current_parent = r.get('parent_path')
        print(f"   {r.get('status','')} {r.get('dataset',''):35s} | "
              f"ROC: {r.get('test_roc',0):.4f} | AP: {r.get('test_ap',0):.4f} | "
              f"耗时: {r.get('elapsed_formatted','-')}")

    # 保存汇总 CSV
    if all_results:
        summary_df = pd.DataFrame(all_results)
        timestamp = time.strftime("%m%d_%H%M")
        summary_dir = os.path.join(ROOT, "result")
        os.makedirs(summary_dir, exist_ok=True)
        summary_path = os.path.join(summary_dir, f"SUMMARY_{timestamp}.csv")

        # 选择关键列保存
        cols = ['dataset', 'status', 'test_roc', 'test_ap', 'best_val_roc',
                'n_cells', 'n_genes', 'img_dim', 'hidden', 'latent', 'dropout',
                'fusion_mode', 'expr_prior', 'imbalance_ratio', 'adaptive_gamma',
                'reset_count', 'start_time', 'end_time', 'elapsed_formatted', 
                'elapsed_seconds', 'parent_path']
        # 只保留存在的列
        cols = [c for c in cols if c in summary_df.columns]
        summary_df[cols].to_csv(summary_path, index=False, encoding='utf-8-sig')

        print(f"\n📊 全局汇总已保存: {summary_path}")
        print(f"   - 总行数: {len(summary_df)}")
        print(f"   - 成功数: {len([x for x in all_results if '✅' in str(x.get('status',''))])}")
        print(f"   - 失败数: {len([x for x in all_results if '❌' in str(x.get('status',''))])}")

if __name__ == '__main__':
    run_batch()
