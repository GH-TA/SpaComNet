# ==========================================
# 实验 A：基线（原始改进版）
# 使用 Focal Loss + Hard Negative Mining
# 预期 ROC：~0.90
# ==========================================
import os.path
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
import random
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
warnings.filterwarnings("ignore")
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

# ==================== 配置参数 ====================
class Args:
    ROOT = "."
    data_root = "Dataset/GSM4797919_A1"
    _spatial_dir = os.path.join(ROOT, data_root, "spatial")
    
    # 自动查找文件（支持任意前缀）
    import glob
    
    # 查找坐标文件（匹配 *_tissue_positions_list.csv 或 *_positions.csv）
    _coord_files = glob.glob(os.path.join(_spatial_dir, "*tissue_positions*.csv"))
    coord_path = _coord_files[0] if _coord_files else os.path.join(_spatial_dir, "tissue_positions_list.csv")
    
    # 查找表达矩阵（匹配 GSM*_count.tsv 或 *_count.tsv）
    _count_files = glob.glob(os.path.join(_spatial_dir, "*_count.tsv"))
    count_path = _count_files[0] if _count_files else os.path.join(_spatial_dir, "count.tsv")
    
    # 查找GRN矩阵（匹配 *_GRAN_matrix.csv）
    _grn_files = glob.glob(os.path.join(_spatial_dir, "*_GRAN_matrix.csv"))
    grn_path = _grn_files[0] if _grn_files else os.path.join(_spatial_dir, "GRAN_matrix.csv")
    
    result_save_path = os.path.join(ROOT, "result_expA_C3")
    best_model_save = os.path.join(ROOT, "result_expA_C3", "SpaComNet_best.pth")
    
    hidden_size = 512
    latent_size = 256
    dropout = 0.3
    use_gat = False
    num_epoch = 300
args = Args()

# ==================== 模型定义（保持原样）====================

class GraphConvSparse(nn.Module):
    """稀疏图卷积层（GCN）"""
    def __init__(self, input_dim, output_dim, activation=F.relu):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        self.activation = activation
        self.layer_norm = nn.LayerNorm(output_dim)
        self.residual_proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self._init_weights()

    def _init_weights(self):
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
    """稀疏图注意力层（GAT）"""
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
        self._init_weights()
        
    def _init_weights(self):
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
    """变分图自编码器"""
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


class SpaComNet(nn.Module):
    def __init__(self, Image_input_size, Expression_input_size, GRN_Input_size, 
                 hidden_size, latent_size, use_gat=False, dropout=0.3):
        super().__init__()
        
        self.Image_Encoder = Linear_Encoder(Image_input_size, hidden_size, latent_size, dropout)
        self.Expression_Encoder = Linear_Encoder(Expression_input_size, hidden_size, latent_size, dropout)
        
        self.GRN_Encoder = VGAE(GRN_Input_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout)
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
        fusion_emb = torch.cat([expr_emb, image_emb], dim=1)
        global_res = self.global_residual_proj(X)
        fusion_emb = fusion_emb + 0.05 * global_res
        
        gene_feat = X.t()
        _, gene_mean, _ = self.GRN_Encoder(gene_feat, GRN)
        
        cell_repr = self.AttentionFusion(fusion_emb, gene_mean)
        count = self.linear_decoder(fusion_emb)
        
        _, cell_mean, cell_std = self.Cell_Encoder(cell_repr, adj)
        Z = F.normalize(cell_mean, p=2, dim=1)
        rec_adj = torch.matmul(Z, Z.t())
        
        return rec_adj, count, cell_mean, cell_std, Z


# ==================== 工具函数 ====================

def focal_loss_bce(inputs, targets, pos_weight=None, gamma=2., alpha=0.25):
    """Focal Loss for BCE"""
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


def load_processed_data():
    print("加载预处理数据...")
    
    count = pd.read_csv(args.count_path, sep="\t", index_col=0)
    cell_feature = count.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32).values
    N, G = cell_feature.shape
    print(f"表达矩阵: {N}细胞 × {G}基因")
    
    coord_df = pd.read_csv(args.coord_path)
    if 'x' in coord_df.columns and 'y' in coord_df.columns:
        coords = coord_df[['x', 'y']].values
    else:
        cols = coord_df.columns
        coords = coord_df[[cols[-2], cols[-1]]].values
    coords = coords[:N].astype(np.float32)
    
       # 自动查找 GRN 文件（支持任意前缀）
    import glob
    grn_candidates = glob.glob(os.path.join(args.data_root, "spatial", "*_GRAN_matrix.csv"))
    if grn_candidates:
        grn_path = grn_candidates[0]
    else:
        # fallback
        grn_path = os.path.join(args.data_root, "spatial", 
                               f"{os.path.basename(os.path.dirname(args.data_root))}_GRAN_matrix.csv")
    grn_df = pd.read_csv(grn_path, index_col=0)
    grn_df = grn_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in grn_df.columns:
        grn_df[col] = pd.to_numeric(grn_df[col], errors='coerce').fillna(0)
    GRAN_matrix = grn_df.astype(np.float32).values
    
    image_path = os.path.join(args.data_root, "spatial", "image_feature.csv")
    image_df = pd.read_csv(image_path, index_col=0)
    image_df = image_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in image_df.columns:
        image_df[col] = pd.to_numeric(image_df[col], errors='coerce').fillna(0)
    image_matrix = image_df.astype(np.float32).values
    
    adj_path = os.path.join(args.data_root, "spatial", "adjacency_matrix.csv")
    adj_df = pd.read_csv(adj_path)
    adj_df = adj_df.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    cell_adj = adj_df.values
    
    print(f"GRN: {GRAN_matrix.shape}, 图像: {image_matrix.shape}, 邻接: {cell_adj.shape}")
    return cell_feature, GRAN_matrix, image_matrix, cell_adj, coords


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[实验A-基线] 使用设备: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    cell_feature_np, GRAN_matrix_np, image_matrix_np, cell_adj_np, coords_np = load_processed_data()
    N, G = cell_feature_np.shape
    I = image_matrix_np.shape[1]
    
    cell_feature = torch.tensor(cell_feature_np).to(device)
    image_matrix = torch.tensor(image_matrix_np).to(device)
    coords = torch.tensor(coords_np).to(device)
    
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
    
    num_pos = adj_train.sum()
    num_neg = adj_train.shape[0]**2 - num_pos - adj_train.shape[0]
    # 实验A：Focal Loss 使用较小的 pos_weight（因为 Focal Loss 自带不平衡处理）
    pos_weight = torch.tensor([num_neg / num_pos * 0.1]).to(device)
    
    model = SpaComNet(
        Image_input_size=I,
        Expression_input_size=G,
        GRN_Input_size=N,
        hidden_size=args.hidden_size,
        latent_size=args.latent_size,
        use_gat=args.use_gat,
        dropout=args.dropout
    ).to(device)
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"使用: {'GAT' if args.use_gat else 'GCN'}")
    print("配置: Focal Loss + Hard Negative Mining (基线)")
    
    optimizer = optim.AdamW([
        {'params': model.Image_Encoder.parameters(), 'lr': 1e-4, 'weight_decay': 1e-5},
        {'params': model.Expression_Encoder.parameters(), 'lr': 1e-4, 'weight_decay': 1e-5},
        {'params': model.GRN_Encoder.parameters(), 'lr': 5e-5, 'weight_decay': 1e-5},
        {'params': model.Cell_Encoder.parameters(), 'lr': 5e-5, 'weight_decay': 1e-5},
        {'params': model.AttentionFusion.parameters(), 'lr': 1e-3, 'weight_decay': 0},
        {'params': model.linear_decoder.parameters(), 'lr': 1e-4, 'weight_decay': 1e-5},
    ], lr=1e-4)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-7
    )
    
    best_val_roc = 0.0
    patience_counter = 0
    max_patience = 30
    
    train_edges_tensor = torch.LongTensor(train_edges).to(device)
    os.makedirs(args.result_save_path, exist_ok=True)
    
    print("\n开始训练...")
    for epoch in range(args.num_epoch):
        model.train()
        optimizer.zero_grad()
        t0 = time.time()
        
        rec_adj, count_recon, cell_mean, cell_std, Z = model(
            cell_feature, adj_norm, image_matrix, GRN_norm, training=True
        )
        
        adj_label_dense = adj_label.to_dense()
        
        # ===== 实验A：Focal Loss =====
        # gamma=1.5 更关注整体分布，gamma=3.0 更聚焦极难样本，默认 2.0
        current_gamma = 3  # 建议先试试 1.5，如果效果好转 2.5 再对比
        loss_bce = focal_loss_bce(rec_adj.view(-1), adj_label_dense.view(-1), 
                                  pos_weight=pos_weight, gamma=current_gamma, alpha=0.25)
        
        # ===== 实验A：Hard Negative Mining =====
        loss_hard = 0
        if epoch % 5 == 0 and epoch > 10:
            hard_negs = hard_negative_mining(Z.detach(), adj_label_dense, 
                                            num_neg=len(train_edges), device=device)
            Z_norm = F.normalize(Z, p=2, dim=1)
            hard_sim = torch.sum(Z_norm[hard_negs[:, 0]] * Z_norm[hard_negs[:, 1]], dim=1) / 0.05
            easy_sim = torch.sum(Z_norm[train_edges_tensor[:, 0]] * Z_norm[train_edges_tensor[:, 1]], dim=1) / 0.05
            loss_hard = -torch.mean(easy_sim) + torch.mean(F.relu(hard_sim - easy_sim.mean() + 0.5))
        
        # loss_spatial = spatial_loss(Z, coords, threshold=100) * 0.01
        # ===== 实验A：多尺度空间约束（近距离+远距离）=====
        loss_spatial_near = spatial_loss(Z, coords, threshold=50) * 0.02   # 50px内：强约束（邻居必须像）
        loss_spatial_far = spatial_loss(Z, coords, threshold=200) * 0.005  # 200px内：弱约束（大致趋势）
        loss_spatial = loss_spatial_near + loss_spatial_far
        # 如果想保留原来的100px，可以用：loss_spatial_near + loss_spatial_mid + loss_spatial_far
        
        kl_weight = min(0.05, epoch * 0.001) if epoch > 20 else 0.0
        kl_loss = -0.5 * torch.mean(1 + 2*cell_std - cell_mean.pow(2) - torch.exp(2*cell_std))
        kl_loss = torch.clamp(kl_loss, 0, 10)
        
        # 实验A：包含 loss_hard
        total_loss = loss_bce + 0.3 * loss_hard + kl_weight * kl_loss + loss_spatial
        
        if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        
        if epoch % 5 == 0 or epoch == args.num_epoch - 1:
            model.eval()
            with torch.no_grad():
                rec_adj_val, _, _, _, _ = model(cell_feature, adj_norm, image_matrix, GRN_norm, training=False)
                rec_prob = torch.sigmoid(rec_adj_val)
                train_acc = get_acc(rec_prob, adj_label_dense)
                val_roc, val_ap = get_scores(val_edges, val_edges_false, rec_prob.cpu().numpy(), adj_orig)
                
                if val_roc > best_val_roc:
                    best_val_roc = val_roc
                    patience_counter = 0
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_roc': val_roc
                    }, args.best_model_save)
                    print(f"📈 Epoch {epoch}: 新最佳Val ROC {val_roc:.4f}")
                else:
                    patience_counter += 1
                
                current_lr = optimizer.param_groups[0]['lr']
                scheduler.step(val_roc)
                
                print(f"Epoch {epoch:3d} | Loss: {total_loss.item():.4f} | "
                      f"Train Acc: {train_acc:.4f} | Val ROC: {val_roc:.4f} | "
                      f"Val AP: {val_ap:.4f} | Time: {time.time()-t0:.2f}s | "
                      f"LR: {optimizer.param_groups[0]['lr']:.2e}")
                
                if patience_counter >= max_patience:
                    print(f"⏹ 早停：{max_patience}轮无改善")
                    break
    
    # 测试
    checkpoint = torch.load(args.best_model_save, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    with torch.no_grad():
        rec_adj_test, _, _, _, _ = model(cell_feature, adj_norm, image_matrix, GRN_norm, training=False)
        rec_prob_test = torch.sigmoid(rec_adj_test).cpu().numpy()
        test_roc, test_ap = get_scores(test_edges, test_edges_false, rec_prob_test, adj_orig)
    
    print(f"\n{'='*50}")
    print(f"[实验A结果] 最佳验证ROC: {best_val_roc:.4f}")
    print(f"[实验A结果] 测试集 ROC: {test_roc:.4f}")
    print(f"[实验A结果] 测试集 AP:  {test_ap:.4f}")
    print(f"{'='*50}")
    
    np.savetxt(f"{args.result_save_path}/recon_prob.csv", rec_prob_test, delimiter=',')
    pd.DataFrame({'test_roc': [test_roc], 'test_ap': [test_ap]}).to_csv(
        f"{args.result_save_path}/metrics.csv", index=False)


if __name__ == '__main__':
    train()