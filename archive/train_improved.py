# ==========================================
# 实验 A：基线（支持批量处理 GSE175540 下多个子数据集）
# 改进版：Softmax门控融合 + 小样本自适应降维 + 提前HNM
# ==========================================
import os
import sys
import time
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
    torch.cuda.manual_seed_all(42)

# 【修复】彻底禁用 CUDA 非确定性算法，保证可复现
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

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
    args_config = DummyArgs()

# ==================== 新增：批量处理工具函数 ====================

def discover_datasets_in_path(path):
    """发现路径下的所有有效子数据集（包含spatial目录的文件夹）"""
    if not os.path.exists(path):
        return []

    # 如果本身就是数据集（有spatial目录）
    if os.path.exists(os.path.join(path, "spatial")):
        return [(path, os.path.basename(path))]

    # 否则作为父目录搜索子数据集
    datasets = []
    for item in sorted(os.listdir(path)):
        if item.startswith('.') or item in ['result', '__pycache__', 'TFTG', 'L_R_file']:
            continue
        sub_path = os.path.join(path, item)
        if os.path.isdir(sub_path):
            # 检查是否是有效数据集（有spatial目录且包含文件）
            spatial_dir = os.path.join(sub_path, "spatial")
            if os.path.exists(spatial_dir) and os.path.isdir(spatial_dir):
                # 检查是否有数据文件（count.tsv 或 image_feature.csv）
                has_data = (glob.glob(os.path.join(spatial_dir, "*_count.tsv")) or 
                           glob.glob(os.path.join(spatial_dir, "count.tsv")) or
                           os.path.exists(os.path.join(spatial_dir, "image_feature.csv")))
                if has_data:
                    datasets.append((sub_path, item))

    return datasets


def resolve_paths_for_dataset(dataset_path, dataset_name):
    """为特定数据集解析所有文件路径"""
    paths = {}
    spatial_dir = os.path.join(dataset_path, "spatial")

    # 自动发现文件（支持任意前缀）
    count_candidates = glob.glob(os.path.join(spatial_dir, "*_count.tsv"))
    paths['count'] = count_candidates[0] if count_candidates else os.path.join(spatial_dir, "count.tsv")

    coord_candidates = glob.glob(os.path.join(spatial_dir, "*tissue_positions*.csv"))
    paths['coord'] = coord_candidates[0] if coord_candidates else os.path.join(spatial_dir, "tissue_positions_list.csv")

    grn_candidates = glob.glob(os.path.join(spatial_dir, "*_GRAN_matrix.csv"))
    paths['grn'] = grn_candidates[0] if grn_candidates else os.path.join(spatial_dir, "GRAN_matrix.csv")

    paths['image'] = os.path.join(spatial_dir, "image_feature.csv")
    paths['adj'] = os.path.join(spatial_dir, "adjacency_matrix.csv")

    # ========== 关键修改：路径构建逻辑 ==========
    # 获取父目录名（如 GSE175540）和当前数据集名（如 GSM5924030_ffpe_c_2）
    parent_dir = os.path.basename(os.path.dirname(dataset_path))
    current_name = dataset_name

    # 构建结果目录：result/GSE175540/GSM5924030_ffpe_c_2/
    # 如果父目录是GSE开头，则使用层级结构；否则平铺
    if parent_dir.startswith("GSE"):
        result_dir = os.path.join(ROOT, "result", parent_dir, current_name)
    else:
        # 兜底：如果父目录不是GSE格式，使用平铺结构 GSE_currentName
        result_dir = os.path.join(ROOT, "result", f"{parent_dir}_{current_name}")

    paths['result'] = result_dir
    paths['model'] = os.path.join(result_dir, "SpaComNet_best.pth")
    paths['dataset_name'] = current_name

    # 确保结果目录存在
    os.makedirs(result_dir, exist_ok=True)

    return paths


# ==================== 超参数 ====================
HIDDEN_SIZE = getattr(args_config, 'hidden_size', 1024)
LATENT_SIZE = getattr(args_config, 'latent_size', 512)
DROPOUT = getattr(args_config, 'dropout', 0.3)
USE_GAT = getattr(args_config, 'use_gat', False)
NUM_EPOCH = getattr(args_config, 'num_epoch', 200)
LEARNING_RATE = getattr(args_config, 'learning_rate', 0.001)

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

# ==================== 【改进1】稳定的 Softmax 门控融合 ====================
class GatedFusion(nn.Module):
    """自适应门控融合：Softmax 双模态加权，行为稳定、可解释、不易过拟合"""
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(expr_dim + image_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),          # 仅 2 个模态权重
            nn.Softmax(dim=1)           # 严格保证和为 1
        )
        self.expr_proj = nn.Linear(expr_dim, output_dim) if expr_dim != output_dim else nn.Identity()
        self.image_proj = nn.Linear(image_dim, output_dim) if image_dim != output_dim else nn.Identity()

    def forward(self, expr_feat, image_feat):
        concat_input = torch.cat([expr_feat, image_feat], dim=1)
        gates = self.gate(concat_input)       # [N, 2]

        expr_proj = self.expr_proj(expr_feat)
        image_proj = self.image_proj(image_feat)

        gate_expr = gates[:, 0:1]             # [N, 1]
        gate_image = gates[:, 1:2]            # [N, 1]

        fused = gate_expr * expr_proj + gate_image * image_proj
        return fused, gates

# ==================== 【改进2】固定门控的 SpaComNet ====================
class SpaComNet(nn.Module):
    """固定门控融合，移除 GLU/Attention 等多模式分支，提升稳定性"""
    def __init__(self, Image_input_size, Expression_input_size, GRN_Input_size, 
                 hidden_size, latent_size, use_gat=False, dropout=0.3,
                 fusion_mode='gated'):  # 保留参数兼容 args.py，内部忽略
        super().__init__()
        self.Image_Encoder = Linear_Encoder(Image_input_size, hidden_size, latent_size, dropout)
        self.Expression_Encoder = Linear_Encoder(Expression_input_size, hidden_size, latent_size, dropout)
        self.GRN_Encoder = VGAE(GRN_Input_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout)

        # 固定使用稳定的 Softmax 门控
        self.GatedFusion = GatedFusion(latent_size, latent_size, 2*latent_size, dropout)

        self.AttentionFusion = AttentionFusion(2*latent_size, Expression_input_size, dropout)
        self.Cell_Encoder = VGAE(latent_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout)

        self.linear_decoder = nn.Sequential(
            nn.Linear(2*latent_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, Expression_input_size)
        )
        self.global_residual_proj = nn.Linear(Expression_input_size, 2*latent_size)
        nn.init.xavier_uniform_(self.global_residual_proj.weight)

    def forward(self, X, adj, image_feature, GRN, training=True):
        N, G = X.shape
        if training:
            mask = torch.empty_like(X).bernoulli_(0.9) / 0.9
            X = X * mask

        image_emb = self.Image_Encoder(image_feature)
        expr_emb = self.Expression_Encoder(X)

        # 门控融合（始终返回 fusion_gates 供监控）
        fusion_emb, fusion_gates = self.GatedFusion(expr_emb, image_emb)

        # 全局残差
        global_res = self.global_residual_proj(X)
        fusion_emb = fusion_emb + 0.05 * global_res

        # 后续流程
        gene_feat = X.t()
        _, gene_mean, _ = self.GRN_Encoder(gene_feat, GRN)
        cell_repr = self.AttentionFusion(fusion_emb, gene_mean)
        count = self.linear_decoder(fusion_emb)
        _, cell_mean, cell_std = self.Cell_Encoder(cell_repr, adj)
        Z = F.normalize(cell_mean, p=2, dim=1)
        rec_adj = torch.matmul(Z, Z.t())

        # 固定返回 6 个值，兼容原解包逻辑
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
    # 【修复】固定划分种子，确保批量跑第4个数据集时，划分与单独跑完全一致
    np.random.seed(42)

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

# ==================== 修改：支持传入路径的加载函数 ====================
def load_processed_data_from_paths(paths):
    """从指定路径加载数据（支持批量模式）"""
    print(f"\n📂 加载数据: {paths['dataset_name']}")

    count_path = paths['count']
    coord_path = paths['coord']
    grn_path = paths['grn']
    image_path = paths['image']
    adj_path = paths['adj']

    # 检查文件是否存在
    for key, path in paths.items():
        if key in ['count', 'coord', 'grn', 'image', 'adj'] and not os.path.exists(path):
            raise FileNotFoundError(f"找不到文件: {path}")

    # 1. 表达矩阵
    count = pd.read_csv(count_path, sep="\t", index_col=0)
    cell_feature = count.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32).values
    N, G = cell_feature.shape
    print(f"✓ 表达矩阵: {N}细胞 × {G}基因")

    # 2. 坐标
    coord_df = pd.read_csv(coord_path)
    if 'x' in coord_df.columns and 'y' in coord_df.columns:
        coords = coord_df[['x', 'y']].values
    else:
        coords = coord_df.iloc[:, -2:].values
    coords = coords[:N].astype(np.float32)
    print(f"✓ 坐标: {len(coords)} spots")

    # 3. GRN矩阵
    grn_df = pd.read_csv(grn_path, index_col=0)
    grn_df = grn_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in grn_df.columns:
        grn_df[col] = pd.to_numeric(grn_df[col], errors='coerce').fillna(0)
    GRAN_matrix = grn_df.astype(np.float32).values
    print(f"✓ GRN: {GRAN_matrix.shape}")

    # 4. 图像特征
    image_df = pd.read_csv(image_path, index_col=0)
    image_df = image_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in image_df.columns:
        image_df[col] = pd.to_numeric(image_df[col], errors='coerce').fillna(0)
    image_matrix = image_df.astype(np.float32).values
    print(f"✓ 图像: {image_matrix.shape}")

    # 5. 邻接矩阵
    adj_df = pd.read_csv(adj_path)
    adj_df = adj_df.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    cell_adj = adj_df.values
    print(f"✓ 邻接: {cell_adj.shape}")

    return cell_feature, GRAN_matrix, image_matrix, cell_adj, coords

# ==================== 【改进3】支持小样本自适应降维的训练函数 ====================
def train_single_dataset(paths, use_hnm=False):
    """训练单个数据集（传入路径字典）"""

    # 环境隔离
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False

    print(f"\n🔧 实际使用的超参数:")
    print(f"   Hidden: {HIDDEN_SIZE}, Latent: {LATENT_SIZE}")
    print(f"   Epoch: {NUM_EPOCH}, LR: {LEARNING_RATE}")
    print(f"   Attention LR: {LEARNING_RATE*10}")
    print(f"   Hard Negative Mining: {'开启(提前)' if use_hnm else '关闭'}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  设备: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")

    # 加载数据
    cell_feature_np, GRAN_matrix_np, image_matrix_np, cell_adj_np, coords_np = load_processed_data_from_paths(paths)
    N = cell_feature_np.shape[0]
    G = cell_feature_np.shape[1]
    I = image_matrix_np.shape[1]

    # ========== 【新增】小样本自适应降维（高变特征筛选） ==========
    ADAPTIVE_HIDDEN = HIDDEN_SIZE
    ADAPTIVE_LATENT = LATENT_SIZE
    ADAPTIVE_DROPOUT = DROPOUT

    if N < 1500:
        print(f"\n⚠️ 检测到小样本数据集 (N={N})，启用自适应降维与模型瘦身...")
        ADAPTIVE_HIDDEN = 256
        ADAPTIVE_LATENT = 128
        ADAPTIVE_DROPOUT = 0.5

        # 表达矩阵：筛选方差最高的 top 1024 基因（避免过参数化）
        if G > 5000:
            gene_vars = np.var(cell_feature_np, axis=0)
            top_k = min(1024, G)
            top_indices = np.argsort(-gene_vars)[:top_k]
            cell_feature_np = cell_feature_np[:, top_indices]
            # 同步缩小 GRN 矩阵（行列同步取子集）
            GRAN_matrix_np = GRAN_matrix_np[np.ix_(top_indices, top_indices)]
            G = top_k
            print(f"   表达高变基因筛选: {G} 维")

        # 图像特征：筛选方差最高的 top 1024 维度
        if I > 5000:
            img_vars = np.var(image_matrix_np, axis=0)
            top_k = min(1024, I)
            top_indices = np.argsort(-img_vars)[:top_k]
            image_matrix_np = image_matrix_np[:, top_indices]
            I = top_k
            print(f"   图像高变特征筛选: {I} 维")

    # 数据诊断
    print(f"\n📊 数据诊断 [{paths['dataset_name']}]:")
    print(f"   细胞数: {N}, 基因数: {G}, 图像维: {I}")
    expr_sparsity = (cell_feature_np == 0).sum() / cell_feature_np.size
    print(f"   表达稀疏度: {expr_sparsity:.2%}")
    adj_nonzero = (cell_adj_np != 0).sum()
    adj_density = adj_nonzero / (N * N)
    print(f"   邻接密度: {adj_density:.4%}")
    imbalance = (N * N - adj_nonzero) / adj_nonzero if adj_nonzero > 0 else 9999
    print(f"   正负样本比: 1:{imbalance:.1f}")
    img_variance = np.var(image_matrix_np, axis=0).mean()
    print(f"   图像特征平均方差: {img_variance:.4f}")

    # 【增强】硬阈值告警
    if img_variance < 0.01:
        print(f"   🚨 严重警告: 图像特征方差极低，建议检查 image_feature.csv！")
    if N < 1500 and imbalance > 500:
        print(f"   🚨 严重警告: 小样本+极度不平衡，已启用降维与模型瘦身！")
    if adj_density < 0.05:
        print(f"   🚨 严重警告: 邻接密度极低，空间图可能过于稀疏！")

    cell_feature = torch.tensor(cell_feature_np).to(device)
    image_matrix = torch.tensor(image_matrix_np).to(device)
    coords = torch.tensor(coords_np).to(device)

    # 准备图数据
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

    # 动态 Gamma 计算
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

    print(f"\n⚖️  类别不平衡比例 1:{imbalance_ratio:.1f}, 自适应 Gamma: {adaptive_gamma}")

    # 初始化模型（固定门控，不再读取 args 中的 fusion_mode）
    model = SpaComNet(
        Image_input_size=I,
        Expression_input_size=G,
        GRN_Input_size=N,
        hidden_size=ADAPTIVE_HIDDEN,
        latent_size=ADAPTIVE_LATENT,
        use_gat=USE_GAT,
        dropout=ADAPTIVE_DROPOUT
    ).to(device)

    print(f"📊 参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"🔧 Softmax 门控融合 | 动态 Gamma | Hard Negative Mining (提前)")

    # 优化器（固定结构，无需条件判断）
    optimizer = optim.AdamW([
        {'params': model.Image_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.Expression_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.GRN_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.Cell_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.AttentionFusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 0},
        {'params': model.GatedFusion.parameters(), 'lr': LEARNING_RATE*5, 'weight_decay': 1e-5},
        {'params': model.linear_decoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
    ], lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-7)

    best_val_roc = 0.0
    patience_counter = 0
    max_patience = 30 if N >= 1500 else 20   # 【改】小样本早停更激进
    train_edges_tensor = torch.LongTensor(train_edges).to(device)

    print(f"\n⏳ 开始训练 ({NUM_EPOCH} epochs)...")
    for epoch in range(NUM_EPOCH):
        model.train()
        optimizer.zero_grad()
        t0 = time.time()

        rec_adj, count_recon, cell_mean, cell_std, Z, _ = model(
            cell_feature, adj_norm, image_matrix, GRN_norm, training=True
        )
        adj_label_dense = adj_label.to_dense()

        loss_bce = focal_loss_bce(
            rec_adj.view(-1), 
            adj_label_dense.view(-1), 
            pos_weight=pos_weight, 
            gamma=adaptive_gamma, 
            alpha=0.25
        )

        # 【改】HNM 提前启动 + easy_sim 锚点（train.py 验证有效的版本）
        loss_hard = 0
        if use_hnm and epoch > 20 and epoch % 5 == 0:
            with torch.no_grad():
                hard_negs = hard_negative_mining(Z.detach(), adj_label_dense, num_neg=len(train_edges)//2, device=device)
            Z_norm = F.normalize(Z, p=2, dim=1)
            hard_sim = torch.sum(Z_norm[hard_negs[:, 0]] * Z_norm[hard_negs[:, 1]], dim=1) / 0.05
            easy_sim = torch.sum(Z_norm[train_edges_tensor[:, 0]] * Z_norm[train_edges_tensor[:, 1]], dim=1) / 0.05
            loss_hard = -torch.mean(easy_sim) + torch.mean(F.relu(hard_sim - easy_sim.mean() + 0.5))

        loss_spatial_near = spatial_loss(Z, coords, threshold=50) * 0.02
        loss_spatial_far = spatial_loss(Z, coords, threshold=200) * 0.005
        loss_spatial = loss_spatial_near + loss_spatial_far

        kl_weight = min(0.05, epoch * 0.001) if epoch > 20 else 0.0
        kl_loss = -0.5 * torch.mean(1 + 2*cell_std - cell_mean.pow(2) - torch.exp(2*cell_std))
        kl_loss = torch.clamp(kl_loss, 0, 10)

        # 【删】移除失效的 entropy_loss（回退版 GatedFusion 无此方法）
        total_loss = loss_bce + 0.3 * loss_hard + kl_weight * kl_loss + loss_spatial

        # Loss 异常保护
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"⚠️ Epoch {epoch}: Loss 异常 ({total_loss.item():.4f})，跳过本轮")
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)  # 【改】1.0 -> 5.0
            optimizer.step()

        if epoch % 5 == 0 or epoch == NUM_EPOCH - 1:
            model.eval()
            with torch.no_grad():
                rec_adj_val, _, _, _, _, gates_val = model(
                    cell_feature, adj_norm, image_matrix, GRN_norm, training=False
                )
                rec_prob = torch.sigmoid(rec_adj_val)
                train_acc = get_acc(rec_prob, adj_label_dense)
                val_roc, val_ap = get_scores(val_edges, val_edges_false, rec_prob.cpu().numpy(), adj_orig)

                # 打印 gate 分布
                if epoch % 50 == 0 and gates_val is not None:
                    print(f"   [Gate] 表达={gates_val[:,0].mean():.3f}±{gates_val[:,0].std():.3f}, "
                          f"图像={gates_val[:,1].mean():.3f}±{gates_val[:,1].std():.3f}")

                # Train Acc 监控
                if epoch > 100 and train_acc < 0.01:
                    for param_group in optimizer.param_groups:
                        param_group['lr'] *= 0.5
                    print(f"⚠️ Epoch {epoch}: Train Acc 异常低({train_acc:.4f})，紧急降LR至{optimizer.param_groups[0]['lr']:.2e}")

                if val_roc > best_val_roc:
                    best_val_roc = val_roc
                    patience_counter = 0
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_roc': val_roc
                    }, paths['model'])
                    print(f"📈 Epoch {epoch}: 最佳 Val ROC {val_roc:.4f}")
                else:
                    patience_counter += 1

                scheduler.step(val_roc)
                print(f"Epoch {epoch:3d} | Loss: {total_loss.item():.4f} | Train: {train_acc:.4f} | Val: {val_roc:.4f} | {time.time()-t0:.2f}s")

                if patience_counter >= max_patience:
                    print(f"⏹ 早停")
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

    print(f"\n{'='*50}")
    print(f"✅ 最佳验证 ROC: {best_val_roc:.4f}")
    print(f"✅ 测试集 ROC: {test_roc:.4f}")
    print(f"✅ 测试集 AP:  {test_ap:.4f}")
    print(f"{'='*50}")

    np.savetxt(os.path.join(paths['result'], "recon_prob.csv"), rec_prob_test, delimiter=',')
    pd.DataFrame({'test_roc': [test_roc], 'test_ap': [test_ap]}).to_csv(
        os.path.join(paths['result'], "metrics.csv"), index=False
    )
    print(f"💾 结果保存: {paths['result']}")

    # 清理
    del model, optimizer, scheduler, cell_feature, image_matrix, coords
    del adj_norm, GRN_norm, adj_label, cell_feature_np, cell_adj_np
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return test_roc, test_ap

# ==================== 批量处理入口 ====================
def run_batch():
    """
    批量处理支持单路径字符串或多路径列表
    示例:
    - 单路径: data_root = "Dataset/GSE252176/GSM7996201_SXR_1"
    - 多路径: data_root = ["Dataset/GSE225475", "Dataset/GSE175540", "Dataset/GSE158704"]
    """
    data_root_config = args_config.data_root

    # 【关键修改】统一转换为列表处理，支持字符串或列表输入
    if isinstance(data_root_config, list):
        data_roots = data_root_config
        print(f"📝 检测到多路径列表，共 {len(data_roots)} 个路径:")
        for i, dr in enumerate(data_roots, 1):
            print(f"   {i}. {dr}")
    else:
        data_roots = [data_root_config]
        print(f"📝 单路径模式: {data_root_config}")

    all_results = []  # 收集所有路径的所有数据集结果
    total_datasets = 0

    # 遍历每个根路径
    for root_idx, current_root in enumerate(data_roots, 1):
        base_dir = os.path.normpath(os.path.join(ROOT, current_root))

        print(f"\n{'='*70}")
        print(f"🗂️  正在处理路径 [{root_idx}/{len(data_roots)}]: {current_root}")
        print(f"   绝对路径: {base_dir}")
        print(f"{'='*70}")

        # 检查路径是否存在
        if not os.path.exists(base_dir):
            print(f"❌ 路径不存在，跳过: {base_dir}")
            all_results.append((
                os.path.basename(current_root), 
                0.0, 0.0, 
                f"❌ 路径不存在", 
                current_root
            ))
            continue

        # 发现该路径下的所有数据集
        datasets = discover_datasets_in_path(base_dir)

        if len(datasets) == 0:
            print(f"⚠️ 在 {current_root} 中未找到有效数据集（缺少 spatial 目录）")
            all_results.append((
                os.path.basename(current_root), 
                0.0, 0.0, 
                "❌ 无有效数据集", 
                current_root
            ))
            continue

        total_datasets += len(datasets)
        print(f"✅ 发现 {len(datasets)} 个数据集")

        # 处理该路径下的每个数据集
        for idx, (ds_path, ds_name) in enumerate(datasets, 1):
            print(f"\n{'='*70}")
            print(f"总进度: 路径 [{root_idx}/{len(data_roots)}] | 数据集 [{idx}/{len(datasets)}]")
            print(f"数据集名称: {ds_name}")
            print(f"{'='*70}")

            try:
                paths = resolve_paths_for_dataset(ds_path, ds_name)
                print(f"📁 结果将保存至: {paths['result']}")

                # 执行训练
                test_roc, test_ap = train_single_dataset(paths, use_hnm=True)
                all_results.append((ds_name, test_roc, test_ap, "✅ 成功", current_root))

            except Exception as e:
                print(f"\n❌ {ds_name} 训练失败: {str(e)}")
                import traceback
                traceback.print_exc()
                all_results.append((ds_name, 0.0, 0.0, f"❌ 失败: {str(e)[:30]}", current_root))
                continue

    # ========== 全局汇总报告 ==========
    print(f"\n{'='*70}")
    print(f"🎉 全部处理完成！共处理 {len(data_roots)} 个路径，{total_datasets} 个数据集")
    print(f"{'='*70}")

    # 按路径分组显示结果
    current_parent = None
    for name, roc, ap, status, parent in all_results:
        if parent != current_parent:
            print(f"\n📂 {parent}:")
            current_parent = parent
        print(f"   {status} {name:35s} | ROC: {roc:.4f} | AP: {ap:.4f}")

    # 保存全局汇总 CSV（带时间戳避免覆盖）
    if all_results:
        summary_df = pd.DataFrame(
            all_results, 
            columns=['dataset', 'test_roc', 'test_ap', 'status', 'parent_path']
        )
        timestamp = time.strftime("%m%d_%H%M")

        # 保存到 result 根目录
        summary_dir = os.path.join(ROOT, "result")
        os.makedirs(summary_dir, exist_ok=True)
        summary_path = os.path.join(summary_dir, f"SUMMARY_ALL_{timestamp}.csv")
        summary_df.to_csv(summary_path, index=False)

        print(f"\n📊 全局汇总已保存: {summary_path}")
        print(f"   - 总行数: {len(summary_df)}")
        print(f"   - 成功数: {len([x for x in all_results if '✅' in x[3]])}")
        print(f"   - 失败数: {len([x for x in all_results if '❌' in x[3]])}")

if __name__ == '__main__':
    run_batch()
