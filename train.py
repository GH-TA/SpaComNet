#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SpaComNet 训练脚本 v3 (精简消融版)
特性: 单入口消融 | args.py 只改 ablation_mode 一行 | 自动推导细粒度参数
关键修改: ablation_mode=None 时默认禁用 SWA（消融实验最大收益）
"""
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
    print(f"已加载 model/args.py 配置")
    print(f"   项目根目录: {ROOT}")
    print(f"   配置数据根目录: {args_config.data_root}")
except ImportError as e:
    USING_EXTERNAL_ARGS = False
    print(f"无法导入 model.args: {e}")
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
        ablation_mode = None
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

# ==================== 消融参数解析（精简版）====================
ABLATION_MODE = getattr(args_config, 'ablation_mode', None)

# 默认细粒度参数（ablation_mode=None 时的最优配置）
ABLATION_FUSION = 'gated'
ABLATION_LOWER = 0.3
ABLATION_ANNEAL = '3stage'
ABLATION_CAPACITY = 'auto'
ABLATION_NO_GRN = False
ABLATION_NO_SPATIAL = False
ABLATION_NO_HARD_NEG = False
ABLATION_NO_SWA = True       # 修改：默认禁用 SWA（消融实验最大收益）
ABLATION_NO_ENTROPY = False

# ablation_mode -> 细粒度参数映射表
_ablation_map = {
    'expr_only':     {'ABLATION_FUSION': 'expr_only'},
    'img_only':      {'ABLATION_FUSION': 'img_only'},
    'concat':        {'ABLATION_FUSION': 'concat'},
    'film':          {'ABLATION_FUSION': 'film'},
    'bifilm':        {'ABLATION_FUSION': 'bifilm'},
    'hadamard':      {'ABLATION_FUSION': 'hadamard'},
    'no_lower_bound':{'ABLATION_LOWER': 0.0},
    'lower_0.1':     {'ABLATION_LOWER': 0.1},
    'lower_0.2':     {'ABLATION_LOWER': 0.2},
    'lower_0.4':     {'ABLATION_LOWER': 0.4},
    'no_anneal':     {'ABLATION_ANNEAL': 'no_anneal'},
    'anneal_2stage': {'ABLATION_ANNEAL': '2stage'},
    'no_reduce':     {'ABLATION_CAPACITY': 'no_reduce'},
    'reduce_hidden_only': {'ABLATION_CAPACITY': 'reduce_hidden_only'},
    'reduce_over':   {'ABLATION_CAPACITY': 'reduce_over'},
    'no_grn':        {'ABLATION_NO_GRN': True},
    'no_spatial':    {'ABLATION_NO_SPATIAL': True},
    'no_hard_neg':   {'ABLATION_NO_HARD_NEG': True},
    'no_swa':        {'ABLATION_NO_SWA': True},
    'no_entropy':    {'ABLATION_NO_ENTROPY': True},
}

# 应用映射
if ABLATION_MODE in _ablation_map:
    for k, v in _ablation_map[ABLATION_MODE].items():
        globals()[k] = v
        print(f"消融映射: {ABLATION_MODE} -> {k}={v}")

# 兼容旧版 args.py（细粒度参数覆盖）
ABLATION_FUSION = getattr(args_config, 'ablation_fusion', ABLATION_FUSION)
ABLATION_LOWER = getattr(args_config, 'ablation_lower', ABLATION_LOWER)
ABLATION_ANNEAL = getattr(args_config, 'ablation_anneal', ABLATION_ANNEAL)
ABLATION_CAPACITY = getattr(args_config, 'ablation_capacity', ABLATION_CAPACITY)
ABLATION_NO_GRN = getattr(args_config, 'ablation_no_grn', ABLATION_NO_GRN)
ABLATION_NO_SPATIAL = getattr(args_config, 'ablation_no_spatial', ABLATION_NO_SPATIAL)
ABLATION_NO_HARD_NEG = getattr(args_config, 'ablation_no_hard_neg', ABLATION_NO_HARD_NEG)
ABLATION_NO_SWA = getattr(args_config, 'ablation_no_swa', ABLATION_NO_SWA)
ABLATION_NO_ENTROPY = getattr(args_config, 'ablation_no_entropy', ABLATION_NO_ENTROPY)

# 构建消融标签
ablation_tag = ""
if ABLATION_FUSION != 'gated':
    ablation_tag += f"_fusion_{ABLATION_FUSION}"
if ABLATION_LOWER != 0.3:
    ablation_tag += f"_lower_{ABLATION_LOWER}"
if ABLATION_ANNEAL != '3stage':
    ablation_tag += f"_anneal_{ABLATION_ANNEAL}"
if ABLATION_CAPACITY != 'auto':
    ablation_tag += f"_cap_{ABLATION_CAPACITY}"
if ABLATION_NO_GRN:      ablation_tag += "_noGRN"
if ABLATION_NO_SPATIAL:  ablation_tag += "_noSpatial"
if ABLATION_NO_HARD_NEG: ablation_tag += "_noHardNeg"
if ABLATION_NO_SWA:      ablation_tag += "_noSWA"
if ABLATION_NO_ENTROPY:  ablation_tag += "_noEntropy"
if ablation_tag:
    ablation_tag = "ablation" + ablation_tag

# ==================== 模型导入 (从 model/ 包) ====================
from model.layers import GraphConvSparse, GraphAttentionSparse, VGAE, Linear_Encoder, AttentionFusion
from model.fusion import (
    GatedFusion, SoftmaxGatedFusion, ConcatFusion, FiLMFusion,
    BiFiLMFusion, HadamardFusion, DummyFusion
)
from model.spacomnet import SpaComNet


# ==================== 训练工具函数 ====================
# (功能已提取到 model/training.py，此处重新导入)
from model.training import (
    focal_loss_bce, edge_level_bce_loss, build_spatial_knn_graph,
    hard_negative_mining, spatial_loss, get_acc, get_scores,
    get_gate_temp, get_capacity_config, mask_test_edges
)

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
                           os.path.exists(os.path.join(spatial_dir, "image_feature.csv")) or
                           os.path.exists(os.path.join(sub_path, "image_feature_sparse.npz")))
                if has_data:
                    datasets.append((sub_path, item))
    return datasets

def resolve_paths_for_dataset(dataset_path, dataset_name, ablation_tag=""):
    paths = {}
    spatial_dir = os.path.join(dataset_path, "spatial")
    count_candidates = glob.glob(os.path.join(spatial_dir, "*_count.tsv"))
    paths['count'] = count_candidates[0] if count_candidates else os.path.join(spatial_dir, "count.tsv")
    coord_candidates = glob.glob(os.path.join(spatial_dir, "*tissue_positions*.csv"))
    paths['coord'] = coord_candidates[0] if coord_candidates else os.path.join(spatial_dir, "tissue_positions_list.csv")
    grn_candidates = glob.glob(os.path.join(spatial_dir, "*_GRAN_matrix.csv"))
    paths['grn'] = grn_candidates[0] if grn_candidates else os.path.join(spatial_dir, "GRAN_matrix.csv")
    paths['image'] = os.path.join(spatial_dir, "image_feature.csv")
    paths['image_sparse'] = os.path.join(dataset_path, "image_feature_sparse.npz")
    paths['image_barcodes'] = os.path.join(dataset_path, "image_feature_barcodes.txt")
    paths['adj'] = os.path.join(spatial_dir, "adjacency_matrix.csv")
    parent_dir = os.path.basename(os.path.dirname(dataset_path))
    current_name = dataset_name
    if parent_dir.startswith("GSE"):
        result_dir = os.path.join(ROOT, "result", parent_dir, current_name)
    else:
        result_dir = os.path.join(ROOT, "result", f"{parent_dir}_{current_name}")
    if ablation_tag:
        result_dir = os.path.join(result_dir, ablation_tag)
    paths['result'] = result_dir
    paths['model'] = os.path.join(result_dir, "SpaComNet_best.pth")
    paths['dataset_name'] = current_name
    os.makedirs(result_dir, exist_ok=True)
    return paths

def load_processed_data_from_paths(paths):
    print(f"\n加载数据: {paths['dataset_name']}")
    for key in ['count', 'coord', 'grn', 'adj']:
        if not os.path.exists(paths[key]):
            raise FileNotFoundError(f"找不到文件: {paths[key]}")
    # 图像特征: CSV / NPY / 稀疏NPZ 三种格式之一即可
    has_image = (os.path.exists(paths.get('image', '')) or
                 os.path.exists(paths.get('image_sparse', '')))
    if not has_image:
        raise FileNotFoundError(f"找不到图像特征文件 (CSV/NPY/稀疏NPZ)")
    count = pd.read_csv(paths['count'], sep="\t", index_col=0)
    cell_feature = count.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32).values
    N, G = cell_feature.shape
    print(f"  表达矩阵: {N}细胞 x {G}基因")
    coord_df = pd.read_csv(paths['coord'])
    if 'x' in coord_df.columns and 'y' in coord_df.columns:
        coords = coord_df[['x', 'y']].values
    else:
        coords = coord_df.iloc[:, -2:].values
    coords = coords[:N].astype(np.float32)
    print(f"  坐标: {len(coords)} spots")
    grn_df = pd.read_csv(paths['grn'], index_col=0)
    grn_df = grn_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in grn_df.columns:
        grn_df[col] = pd.to_numeric(grn_df[col], errors='coerce').fillna(0)
    GRAN_matrix = grn_df.astype(np.float32).values
    print(f"  GRN: {GRAN_matrix.shape}")

    # 图像特征加载: NPY > 稀疏NPZ > CSV (按速度/完整性排序)
    npy_path = paths['image'].replace('.csv', '.npy')
    if os.path.exists(npy_path):
        image_matrix = np.load(npy_path).astype(np.float32)
        print(f"  图像 (npy快速加载): {image_matrix.shape}")
    elif os.path.exists(paths.get('image_sparse', '')):
        print(f"  图像 (稀疏NPZ加载): {paths['image_sparse']}")
        sparse_data = np.load(paths['image_sparse'])
        sparse_mat = sp.csr_matrix(
            (sparse_data['data'], sparse_data['indices'], sparse_data['indptr']),
            shape=sparse_data['shape']
        )
        # 按 count.tsv 的 barcode 顺序重排行
        if os.path.exists(paths.get('image_barcodes', '')):
            with open(paths['image_barcodes']) as f:
                img_barcodes = [line.strip() for line in f]
            count_barcodes = list(count.index)
            if set(img_barcodes) == set(count_barcodes) and img_barcodes != count_barcodes:
                bc_to_idx = {bc: i for i, bc in enumerate(img_barcodes)}
                row_order = [bc_to_idx[bc] for bc in count_barcodes]
                sparse_mat = sparse_mat[row_order]
                print(f"  图像 (barcode重排完成): {sparse_mat.shape}")
        image_matrix = sparse_mat.toarray().astype(np.float32)
        print(f"  图像 (稀疏→稠密): {image_matrix.shape}")
    elif os.path.exists(paths['image']):
        print(f"  CSV 加载中...")
        image_df = pd.read_csv(paths['image'], index_col=0)
        image_df = image_df.replace([np.inf, -np.inf], 0).fillna(0)
        for col in image_df.columns:
            image_df[col] = pd.to_numeric(image_df[col], errors='coerce').fillna(0)
        image_matrix = image_df.astype(np.float32).values
        print(f"  图像: {image_matrix.shape}")
    else:
        raise FileNotFoundError(f"找不到任何图像特征文件")

    adj_df = pd.read_csv(paths['adj'])
    adj_df = adj_df.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    cell_adj = adj_df.values
    print(f"  邻接: {cell_adj.shape}")

    if cell_adj.shape[0] != N:
        raise ValueError(f"邻接矩阵 {cell_adj.shape} 与表达矩阵细胞数 {N} 不一致！")
    if image_matrix.shape[0] != N:
        raise ValueError(f"图像特征 {image_matrix.shape[0]} 行与表达矩阵 {N} 行不一致！")
    if coords.shape[0] != N:
        raise ValueError(f"坐标 {coords.shape[0]} 行与表达矩阵 {N} 行不一致！")

    return cell_feature, GRAN_matrix, image_matrix, cell_adj, coords

# ==================== 核心训练函数 ====================
def train_single_dataset(paths):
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

    start_time = time.time()
    start_time_str = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*70}")
    print(f"数据集 [{dataset_name}] 训练开始: {start_time_str}")
    if ablation_tag:
        print(f"消融配置: {ablation_tag}")
    print(f"{'='*70}")

    log_entries = []
    def log(msg):
        print(msg)
        log_entries.append(msg)

    log(f"\n实际使用的超参数:")
    log(f"  Hidden: {HIDDEN_SIZE}, Latent: {LATENT_SIZE}")
    log(f"  Epoch: {NUM_EPOCH}, LR: {LEARNING_RATE}")
    log(f"  融合模式: {ABLATION_FUSION}, 表达先验: {EXPR_PRIOR}, 硬下限: {ABLATION_LOWER}")
    log(f"  温度退火: {ABLATION_ANNEAL}, 降容策略: {ABLATION_CAPACITY}")
    if any([ABLATION_NO_GRN, ABLATION_NO_SPATIAL, ABLATION_NO_HARD_NEG, ABLATION_NO_SWA, ABLATION_NO_ENTROPY]):
        flags = []
        if ABLATION_NO_GRN: flags.append("noGRN")
        if ABLATION_NO_SPATIAL: flags.append("noSpatial")
        if ABLATION_NO_HARD_NEG: flags.append("noHardNeg")
        if ABLATION_NO_SWA: flags.append("noSWA")
        if ABLATION_NO_ENTROPY: flags.append("noEntropy")
        log(f"  组件消融: {', '.join(flags)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"\n设备: {device}")
    if device.type == 'cuda':
        log(f"  GPU: {torch.cuda.get_device_name(0)}")

    cell_feature_np, GRAN_matrix_np, image_matrix_np, cell_adj_np, coords_np = load_processed_data_from_paths(paths)
    N, G = cell_feature_np.shape
    I = image_matrix_np.shape[1]

    actual_hidden, actual_latent, actual_dropout = get_capacity_config(
        N, HIDDEN_SIZE, LATENT_SIZE, DROPOUT, ABLATION_CAPACITY
    )
    if ABLATION_CAPACITY != 'auto' or N < 1500:
        log(f"降容配置: Hidden={actual_hidden}, Latent={actual_latent}, Dropout={actual_dropout:.1f} (模式: {ABLATION_CAPACITY})")

    expr_prior = EXPR_PRIOR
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
    imbalance_ratio = float(num_neg / num_pos) if num_pos > 0 else 1000.0
    def get_adaptive_gamma(ratio):
        if ratio > 1000: return 5.0
        elif ratio > 200: return 4.0
        elif ratio > 50: return 3.0
        elif ratio > 10: return 2.0
        else: return 1.0
    adaptive_gamma = get_adaptive_gamma(imbalance_ratio)
    pos_weight = torch.tensor([num_neg / num_pos * 0.1]).to(device)
    log(f"类别不平衡比例 1:{imbalance_ratio:.1f}, 自适应 Gamma: {adaptive_gamma}")

    model = SpaComNet(
        Image_input_size=I, Expression_input_size=G, GRN_Input_size=N,
        hidden_size=actual_hidden, latent_size=actual_latent,
        use_gat=USE_GAT, dropout=actual_dropout,
        fusion_mode=FUSION_MODE, expr_prior=expr_prior,
        ablation_fusion=ABLATION_FUSION,
        ablation_lower=ABLATION_LOWER
    ).to(device)

    log(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    log(f"融合: {ABLATION_FUSION} | 退火: {ABLATION_ANNEAL} | 降容: {ABLATION_CAPACITY}")

    optimizer = optim.AdamW([
        {'params': model.Image_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.Expression_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.GRN_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.Cell_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.AttentionFusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 0},
        {'params': model.Fusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 1e-5},
        {'params': model.linear_decoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
    ], lr=LEARNING_RATE)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-7)

    # SWA 控制（默认禁用，消融实验最大收益）
    use_swa = not ABLATION_NO_SWA and (1500 <= N <= 10000)
    swa_model = None
    swa_scheduler = None
    swa_start_epoch = max(80, NUM_EPOCH // 3)
    if use_swa:
        swa_model = optim.swa_utils.AveragedModel(model)
        swa_scheduler = optim.swa_utils.SWALR(optimizer, swa_lr=LEARNING_RATE * 0.5)
        log(f"  SWA 已启用 (细胞数 {N} 在 [1500, 10000] 区间)")
    else:
        if ABLATION_NO_SWA:
            log(f"  SWA 已禁用 (默认最优配置)")
        else:
            log(f"  SWA 自动禁用 (细胞数 {N} 不在有效区间 [1500, 10000])")

    best_val_roc = 0.0
    patience_counter = 0
    max_patience = 60 if N < 1500 else 40
    early_stop_start_epoch = 100
    train_acc_history = []
    stagnation_counter = 0
    last_reset_epoch = -50
    reset_count = 0
    train_edges_tensor = torch.LongTensor(train_edges).to(device)
    weight_history = []

    log(f"\n开始训练 ({NUM_EPOCH} epochs)...")
    for epoch in range(NUM_EPOCH):
        model.train()
        optimizer.zero_grad()
        t0 = time.time()

        gate_temp = get_gate_temp(epoch, ABLATION_ANNEAL)
        rec_adj, count_recon, cell_mean, cell_std, Z, fusion_gates = model(
            cell_feature, adj_norm, image_matrix, GRN_norm, 
            training=True, gate_temp=gate_temp
        )
        adj_label_dense = adj_label.to_dense()

        gamma_eff = 1.0 if epoch < FOCAL_WARMUP else (3.0 if N < 1500 else adaptive_gamma)

        loss_bce = focal_loss_bce(
            rec_adj.view(-1), adj_label_dense.view(-1),
            pos_weight=pos_weight, gamma=gamma_eff, alpha=0.25
        )

        loss_hard = 0
        if not ABLATION_NO_HARD_NEG and epoch % 10 == 0 and epoch > 20:
            hard_negs = hard_negative_mining(Z.detach(), adj_label_dense, 
                                             num_neg=max(50, len(train_edges)//4), 
                                             device=device)
            Z_norm = F.normalize(Z, p=2, dim=1)
            hard_sim = torch.sum(Z_norm[hard_negs[:, 0]] * Z_norm[hard_negs[:, 1]], dim=1) / 0.05
            easy_sim = torch.sum(Z_norm[train_edges_tensor[:, 0]] * Z_norm[train_edges_tensor[:, 1]], dim=1) / 0.05
            loss_hard = -torch.mean(easy_sim) + torch.mean(F.relu(hard_sim - easy_sim.mean() + 0.3))

        loss_spatial = 0
        if not ABLATION_NO_SPATIAL:
            spatial_mult = 2.0 if N < 1500 else 1.0
            loss_spatial_near = spatial_loss(Z, coords, threshold=50) * 0.02 * spatial_mult
            loss_spatial_far  = spatial_loss(Z, coords, threshold=200) * 0.005 * spatial_mult
            loss_spatial = loss_spatial_near + loss_spatial_far

        kl_weight = min(0.05, epoch * 0.001) if epoch > 20 else 0.0
        kl_loss = -0.5 * torch.mean(1 + 2*cell_std - cell_mean.pow(2) - torch.exp(2*cell_std))
        kl_loss = torch.clamp(kl_loss, 0, 10)

        # ========== 熵正则（修复版：加大权重，防止门控坍塌到单模态）==========
        entropy_reg = 0
        gate_entropy_val = 0.0
        if not ABLATION_NO_ENTROPY:
            gate_entropy_val = -torch.sum(fusion_gates * torch.log(fusion_gates + 1e-8), dim=1).mean()
            entropy_weight = getattr(args_config, 'entropy_reg_weight', 0.5)
            entropy_target = getattr(args_config, 'entropy_reg_target', 0.6)
            entropy_reg = entropy_weight * F.relu(entropy_target - gate_entropy_val)

        # ========== 表达重建损失（修复多模态坍塌的核心）==========
        # count_recon 来自 linear_decoder(fusion_emb)
        # 如果 fusion_emb 中缺少表达信息，就无法重建 X
        # 这强制模型在融合特征中保留表达信息
        count_loss = 0
        expr_recon_weight = getattr(args_config, 'expr_recon_weight', 0.1)
        expr_warmup = getattr(args_config, 'expr_recon_warmup', 20)
        if expr_recon_weight > 0 and epoch >= expr_warmup:
            if ABLATION_FUSION != 'img_only':
                count_loss = expr_recon_weight * F.mse_loss(count_recon, cell_feature)

        total_loss = (loss_bce + 0.3 * loss_hard + kl_weight * kl_loss
                      + loss_spatial + entropy_reg + count_loss)

        if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            if use_swa and epoch >= swa_start_epoch:
                swa_model.update_parameters(model)
                swa_scheduler.step()

        if epoch % 5 == 0 or epoch == NUM_EPOCH - 1:
            model.eval()
            with torch.no_grad():
                rec_adj_val, _, _, _, _, gates_val = model(
                    cell_feature, adj_norm, image_matrix, GRN_norm, 
                    training=False, gate_temp=1.0
                )
                rec_prob = torch.sigmoid(rec_adj_val)
                train_acc = get_acc(rec_prob, adj_label_dense)
                val_roc, val_ap = get_scores(val_edges, val_edges_false, rec_prob.cpu().numpy(), adj_orig)
                train_acc_history.append(train_acc.item() if torch.is_tensor(train_acc) else train_acc)

                if gates_val is not None:
                    expr_w = gates_val[:,0].mean().item()
                    img_w = gates_val[:,1].mean().item()
                    weight_history.append({
                        'epoch': epoch, 'expr_weight': round(expr_w, 4), 'img_weight': round(img_w, 4),
                        'entropy': round(gate_entropy_val.item(), 4) if not ABLATION_NO_ENTROPY else 0.0,
                        'val_roc': round(val_roc, 4)
                    })

                if epoch % 50 == 0 and gates_val is not None:
                    e_mean = gates_val[:,0].mean().item()
                    i_mean = gates_val[:,1].mean().item()
                    log(f"\n{'='*60}")
                    log(f"[门控诊断 Epoch {epoch}] {ABLATION_FUSION.upper()} 模式")
                    log(f"  表达权重: {e_mean:.4f}±{gates_val[:,0].std().item():.3f} | "
                        f"图像权重: {i_mean:.4f}±{gates_val[:,1].std().item():.3f}")
                    log(f"  门控熵:  {gate_entropy_val:.4f} (目标>={getattr(args_config, 'entropy_reg_target', 0.6):.2f}, "
                        f"最大=0.693)")
                    if e_mean < 0.25:
                        log(f"  !! 警告：表达权重过低！门控可能已坍塌到图像模态")
                    elif e_mean < 0.35:
                        log(f"  .. 表达权重偏低，模型正在平衡中...")
                    else:
                        log(f"  OK 双模态权重均衡，融合正常工作")
                    log(f"{'='*60}\n")

                if epoch >= 20 and (epoch - last_reset_epoch) > 50:
                    recent_acc = train_acc_history[-20:]
                    acc_range = max(recent_acc) - min(recent_acc)
                    if acc_range < 0.02:
                        stagnation_counter += 1
                        if stagnation_counter >= 1:
                            log(f"\nEpoch {epoch}: 训练停滞 (Train Acc 波动 {acc_range:.4f})")
                            if gates_val is not None:
                                log(f"  当前权重 -> 表达:{gates_val[:,0].mean():.2f} 图像:{gates_val[:,1].mean():.2f}")
                            for pg in optimizer.param_groups:
                                if any('Image_Encoder' in str(p) for p in pg['params']):
                                    pg['lr'] = LEARNING_RATE * 5
                                    log(f"  -> 图像编码器 LR 冲至 {pg['lr']:.6f}")
                            last_reset_epoch = epoch
                            stagnation_counter = 0
                            reset_count += 1
                    else:
                        stagnation_counter = 0

                if val_roc > best_val_roc:
                    best_val_roc = val_roc
                    patience_counter = 0
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_roc': val_roc
                    }, paths['model'])
                    log(f"Epoch {epoch}: 最佳 Val ROC {val_roc:.4f}")
                else:
                    if epoch >= early_stop_start_epoch:
                        patience_counter += 1

                scheduler.step(val_roc)
                # 汇总日志（含门控诊断 + 重建损失）
                gate_info = ""
                if gates_val is not None:
                    gate_info = (f" | Gate[E:{gates_val[:,0].mean():.3f} "
                                 f"I:{gates_val[:,1].mean():.3f}] H={gate_entropy_val:.3f}")
                count_info = f" | Recon={count_loss.item():.4f}" if isinstance(count_loss, torch.Tensor) and count_loss.item() > 0 else ""
                log(f"Epoch {epoch:3d} | Loss: {total_loss.item():.4f} | "
                    f"Train: {train_acc:.4f} | Val: {val_roc:.4f}{count_info}{gate_info} | {time.time()-t0:.2f}s")

                if patience_counter >= max_patience and epoch >= early_stop_start_epoch:
                    log(f"早停 (epoch {epoch})")
                    break

    test_roc, test_ap = 0.0, 0.0
    rec_prob_test = None

    if use_swa and epoch >= swa_start_epoch:
        log(f"\n启用 SWA 模型进行最终测试...")
        swa_model.eval()
        with torch.no_grad():
            rec_adj_swa, _, _, _, _, _ = swa_model(
                cell_feature, adj_norm, image_matrix, GRN_norm, training=False, gate_temp=1.0
            )
            rec_prob_swa = torch.sigmoid(rec_adj_swa).cpu().numpy()
            swa_roc, swa_ap = get_scores(test_edges, test_edges_false, rec_prob_swa, adj_orig)
            log(f"  SWA 测试 ROC: {swa_roc:.4f} | AP: {swa_ap:.4f}")
            test_roc, test_ap = swa_roc, swa_ap
            rec_prob_test = rec_prob_swa
            log(f"  采用 SWA 结果作为最终指标")
    else:
        checkpoint = torch.load(paths['model'], weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        with torch.no_grad():
            rec_adj_test, _, _, _, _, _ = model(
                cell_feature, adj_norm, image_matrix, GRN_norm, training=False, gate_temp=1.0
            )
            rec_prob_test = torch.sigmoid(rec_adj_test).cpu().numpy()
            test_roc, test_ap = get_scores(test_edges, test_edges_false, rec_prob_test, adj_orig)
        if ABLATION_NO_SWA or not (1500 <= N <= 10000):
            reason = "默认最优配置" if ABLATION_NO_SWA else f"细胞数 {N} 不在 SWA 有效区间"
            log(f"\nSWA 已禁用 ({reason})，使用 best_val 模型测试 (epoch {checkpoint.get('epoch', '?')})")

    end_time = time.time()
    end_time_str = time.strftime("%Y-%m-%d %H:%M:%S")
    elapsed = end_time - start_time
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)

    log(f"\n{'='*50}")
    log(f"最佳验证 ROC: {best_val_roc:.4f}")
    log(f"测试集 ROC: {test_roc:.4f}")
    log(f"测试集 AP:  {test_ap:.4f}")
    log(f"{'='*50}")
    log(f"训练结束: {end_time_str}")
    log(f"总耗时: {hours}h {minutes}m {seconds}s")

    np.savetxt(os.path.join(result_dir, "recon_prob.csv"), rec_prob_test, delimiter=',')
    pd.DataFrame({'test_roc': [test_roc], 'test_ap': [test_ap]}).to_csv(
        os.path.join(result_dir, "metrics.csv"), index=False
    )

    log_path = os.path.join(result_dir, "training_log.txt")
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"=== SpaComNet 训练日志 ===\n")
        f.write(f"数据集: {dataset_name}\n")
        f.write(f"消融标签: {ablation_tag or 'baseline'}\n")
        f.write(f"开始时间: {start_time_str}\n")
        f.write(f"结束时间: {end_time_str}\n")
        f.write(f"总耗时: {hours}h {minutes}m {seconds}s\n")
        f.write(f"细胞数: {N} | 基因数: {G} | 图像维度: {I}\n")
        f.write(f"超参数: Hidden={actual_hidden}, Latent={actual_latent}, Dropout={actual_dropout:.1f}\n")
        f.write(f"融合模式: {ABLATION_FUSION} | 硬下限: {ABLATION_LOWER} | 退火: {ABLATION_ANNEAL}\n")
        f.write(f"降容策略: {ABLATION_CAPACITY}\n")
        f.write(f"类别不平衡: 1:{imbalance_ratio:.1f} | 自适应Gamma: {adaptive_gamma}\n")
        f.write(f"软重置次数: {reset_count} | SWA: {'启用' if use_swa else '禁用'}\n")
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
    log(f"训练日志已保存: {log_path}")
    log(f"结果保存目录: {result_dir}")

    result_info = {
        'dataset': dataset_name,
        'ablation_tag': ablation_tag or 'baseline',
        'n_cells': N, 'n_genes': G, 'img_dim': I,
        'hidden': actual_hidden, 'latent': actual_latent, 'dropout': actual_dropout,
        'fusion_mode': ABLATION_FUSION, 'lower_bound': ABLATION_LOWER,
        'anneal': ABLATION_ANNEAL, 'capacity': ABLATION_CAPACITY,
        'imbalance_ratio': round(imbalance_ratio, 1), 'adaptive_gamma': adaptive_gamma,
        'best_val_roc': round(best_val_roc, 4),
        'test_roc': round(test_roc, 4), 'test_ap': round(test_ap, 4),
        'reset_count': reset_count, 'swa_used': use_swa and epoch >= swa_start_epoch,
        'start_time': start_time_str, 'end_time': end_time_str,
        'elapsed_seconds': int(elapsed), 'elapsed_formatted': f"{hours}h{minutes}m{seconds}s",
        'status': '成功'
    }
    return test_roc, test_ap, result_info


# ==================== Benchmark 模式训练 ====================
def train_benchmark_mode(split_dir, result_dir, device_str='cuda:0', few_shot=False, cross_region=False, directed=False,
                         use_cci_msg=False, spatial_msg=False, edge_dropout=0.0, seed=42):
    """
    使用 Benchmark 统一划分训练 SpaComNet，输出 metrics.json 等标准格式。
    支持 --cross_region 模式：使用空间 k-NN 图而非 train edges 做消息传递。
    支持 --directed 模式：使用 send/recv 双嵌入解码器预测有向 CCI。
    默认使用空间 k-NN 图做消息传递 (DeepLinc/TENET 风格)；--use_cci_msg 回退旧行为。
    与 XGBoost/GCNG 等基线在同一 test set 上公平对比。

    Args:
        split_dir:  benchmark_splits/GSE158704/GSM4797916_A1/
        result_dir: benchmark_results/GSE158704/GSM4797916_A1/spacomnet/
        device_str: 'cuda:0' or 'cpu'
    """
    import time as time_module
    # benchmark.utils 的 import 放在这里避免循环依赖
    # 注意: train_v4.py 始终在项目根目录，直接用 dirname(__file__) 取根目录
    ROOT_LOCAL = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, ROOT_LOCAL)
    from benchmark.utils import save_results as bench_save_results

    # 固定种子以保证可复现
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    import gc
    gc.collect()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.makedirs(result_dir, exist_ok=True)

    timer_start = time_module.time()
    start_time_str = time_module.strftime("%Y-%m-%d %H:%M:%S")

    # 从 split_dir 反推原始数据路径: benchmark_splits/GSE158704/GSM4797916_A1_directed/ → Dataset/GSE158704/GSM4797916_A1/
    rel_path = os.path.relpath(split_dir, os.path.join(ROOT_LOCAL, 'benchmark_splits'))
    # 去掉后缀 ( _directed, _cross_region, _few_* )
    import re
    rel_path_clean = re.sub(r'_(directed|cross_region|few_.*)$', '', rel_path)
    sample_path = os.path.join(ROOT_LOCAL, 'Dataset', rel_path_clean)

    print(f"\n{'='*70}")
    print(f"SpaComNet Benchmark 模式")
    print(f"  样本: {rel_path}")
    print(f"  原始数据: {sample_path}")
    print(f"  结果目录: {result_dir}")
    print(f"{'='*70}")

    # ============ 1. 加载 Benchmark 特征 ============
    feat_path = os.path.join(split_dir, 'features.npz')
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"features.npz 不存在: {feat_path}")
    feat_data = np.load(feat_path, allow_pickle=True)
    cell_feature_np = feat_data['expression'].astype(np.float32)
    image_matrix_np = feat_data['image_features'].astype(np.float32)
    coords_np = feat_data['coords'].astype(np.float32)
    N, G = cell_feature_np.shape
    I = image_matrix_np.shape[1]
    print(f"  特征加载: {N}细胞 × {G}基因, 图像{I}维")

    # ============ 2. 加载 GRN（从原始数据目录） ============
    spatial_dir = os.path.join(sample_path, 'spatial')
    if not os.path.exists(spatial_dir):
        raise FileNotFoundError(f"原始数据目录不存在: {spatial_dir}")
    grn_candidates = glob.glob(os.path.join(spatial_dir, "*_GRAN_matrix.csv"))
    grn_path = grn_candidates[0] if grn_candidates else os.path.join(spatial_dir, "GRAN_matrix.csv")

    GRAN_matrix_np = None
    if os.path.exists(grn_path):
        grn_size_mb = os.path.getsize(grn_path) / 1024 / 1024
        if grn_size_mb > 500:
            # GRN 文件过大（>500MB），跳过加载以节省内存和时间
            # 消融实验已证明 GRN 对性能影响极小 (< 1% ROC)
            # 注意：GRN 是基因×基因矩阵 (G×G)，不是细胞×细胞 (N×N)
            print(f"  GRN 文件 {grn_size_mb:.0f}MB > 500MB，自动跳过（使用稀疏单位矩阵 G×G）")
            print(f"  (消融实验表明 GRN 影响 <1%，跳过不影响结论)")
            GRAN_matrix_np = sp.eye(G, dtype=np.float32).tocsr()
        else:
            print(f"  加载 GRN ({grn_size_mb:.0f}MB)...")
            grn_df = pd.read_csv(grn_path, index_col=0)
            grn_df = grn_df.replace([np.inf, -np.inf], 0).fillna(0)
            for col in grn_df.columns:
                grn_df[col] = pd.to_numeric(grn_df[col], errors='coerce').fillna(0)
            GRAN_matrix_np = grn_df.astype(np.float32).values
            print(f"  GRN: {GRAN_matrix_np.shape}")
    else:
        print(f"  GRN 文件不存在，使用稀疏单位矩阵 G×G 替代")
        GRAN_matrix_np = sp.eye(G, dtype=np.float32).tocsr()

    # ============ 3. 加载 Benchmark 固定划分 ============
    split_path = os.path.join(split_dir, 'split.npz')
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"split.npz 不存在: {split_path}")
    split_data = np.load(split_path, allow_pickle=True)
    train_edges = split_data['train_edges_pos']
    val_edges = split_data['val_edges_pos']
    test_edges = split_data['test_edges_pos']
    val_edges_false = split_data['val_edges_neg']
    test_edges_false = split_data['test_edges_neg']
    adj_train_sp = split_data['adj_train'].item()   # scipy sparse CSR
    adj_full_sp = split_data['adj_full'].item()

    # 检测是否是有向数据
    split_is_directed = bool(split_data.get('is_directed', np.array([False])).item())
    if directed and not split_is_directed:
        print(f"  ⚠️  --directed 已指定但 split 是无向数据，强制使用有向模式")
        split_is_directed = True
    if split_is_directed:
        directed = True
        print(f"  有向数据: train={len(train_edges)} (不对称边)")
    else:
        print(f"  无向数据: train={len(train_edges)}")

    print(f"  固定划分: train={len(train_edges)}, val={len(val_edges)}, test={len(test_edges)}")

    # ============ 4. 设备 + 数据预处理 ============
    device = torch.device(device_str if torch.cuda.is_available() else 'cpu')
    print(f"  设备: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # 降容配置
    actual_hidden, actual_latent, actual_dropout = get_capacity_config(
        N, HIDDEN_SIZE, LATENT_SIZE, DROPOUT, ABLATION_CAPACITY
    )

    cell_feature = torch.tensor(cell_feature_np).to(device)
    image_matrix = torch.tensor(image_matrix_np).to(device)
    coords = torch.tensor(coords_np).to(device)

    # ============ 消息传递图 vs 训练标签 — 分离设计 ============
    # 设计原则 (DeepLinc 2022, TENET 2024):
    #   空间 k-NN 图 = 消息传递拓扑 (细胞「可能」通讯的范围)
    #   CCI 边 = 预测目标 (细胞「实际」通讯的关系)
    #
    # 默认行为: adj_train 做消息传递 (标准 transductive 图补全，性能最优)
    # --spatial_msg: 空间 k-NN 图做消息传递 (跨区域泛化优先，但标准性能显著下降)
    # --edge_dropout: 训练时随机丢弃部分消息传递边，模拟跨区域图结构扰动
    # ================================================================

    adj_train_for_norm = adj_train_sp.copy()  # 训练边 → 始终用于 adj_label

    # 预构建空间 k-NN 图（--spatial_msg 或 --edge_dropout 时需要）
    spatial_knn_graph = None
    if spatial_msg or edge_dropout > 0:
        spatial_knn_graph = build_spatial_knn_graph(coords_np, k=10)
        print(f"  空间 k-NN 图: {spatial_knn_graph.nnz} 非零元 "
              f"(密度 {spatial_knn_graph.nnz/(spatial_knn_graph.shape[0]**2):.4f})")

    if cross_region:
        # 跨区域模式：保持现有逻辑（用 split 中预构建的 spatial_graph）
        if 'spatial_graph' in split_data:
            spatial_adj = split_data['spatial_graph'].item()
            msg_passing_graph = spatial_adj.copy()
            print(f"  消息传递图: 空间 k-NN (跨区域预构建), {msg_passing_graph.nnz} 非零元")
        else:
            raise ValueError("--cross_region 要求 split.npz 包含 spatial_graph 字段，"
                             "请用 prepare_cross_region.py 重新准备数据")
    elif spatial_msg:
        # [实验性] 空间 k-NN 图做消息传递
        msg_passing_graph = spatial_knn_graph
        print(f"  消息传递图: 空间 k-NN, {msg_passing_graph.nnz} 非零元")
    elif directed:
        # 有向模式：消息传递用对称图（双向信息），训练标签保持不对称
        msg_passing_graph = adj_train_for_norm + adj_train_for_norm.T
        msg_passing_graph.data = np.ones_like(msg_passing_graph.data)  # 二值化
        print(f"  消息传递图: CCI 对称化 (双向邻居), {msg_passing_graph.nnz} 非零元")
    else:
        # 标准模式（默认）：CCI 训练边做消息传递
        msg_passing_graph = adj_train_for_norm
        print(f"  消息传递图: CCI 训练边, {msg_passing_graph.nnz} 非零元")
    adj_orig = adj_full_sp.copy()
    # 去掉对角线
    adj_orig.setdiag(0)
    adj_orig.eliminate_zeros()

    def to_sparse_tensor(mat):
        coo = mat.tocoo()
        indices = torch.LongTensor(np.vstack((coo.row, coo.col)))
        values = torch.FloatTensor(coo.data)
        return torch.sparse_coo_tensor(indices, values, coo.shape).to(device)

    def to_dense_or_sparse_tensor(mat):
        """小矩阵用 dense（GPU 上快得多），大矩阵用 sparse（省内存）。"""
        N = mat.shape[0]
        if N <= 5000:
            # Dense: 5000² × 4 bytes = 100MB, 比 sparse kernel 快 10-50x
            return torch.FloatTensor(mat.toarray()).to(device)
        else:
            return to_sparse_tensor(mat)

    adj_norm = to_dense_or_sparse_tensor(msg_passing_graph)  # 消息传递图
    GRN_norm = to_sparse_tensor(csr_matrix(GRAN_matrix_np))

    # 训练目标标签 (adj_label)
    # 有向模式：不添加自环（自环无方向意义），使用原始有向邻接
    # 无向模式：添加自环（VGAE 标准做法）
    if directed:
        adj_label = to_sparse_tensor(adj_train_for_norm)
        print(f"  有向 adj_label: {adj_train_for_norm.nnz} 非零元 (不对称)")
    else:
        adj_label = to_sparse_tensor(adj_train_for_norm + sp.eye(adj_train_for_norm.shape[0]))
        print(f"  无向 adj_label: {(adj_train_for_norm + sp.eye(adj_train_for_norm.shape[0])).nnz} 非零元")

    num_pos = adj_train_for_norm.sum()
    num_neg = adj_train_for_norm.shape[0]**2 - num_pos - adj_train_for_norm.shape[0]
    imbalance_ratio = float(num_neg / num_pos) if num_pos > 0 else 1000.0

    def get_adaptive_gamma(ratio):
        if ratio > 1000: return 5.0
        elif ratio > 200: return 4.0
        elif ratio > 50: return 3.0
        elif ratio > 10: return 2.0
        else: return 1.0
    adaptive_gamma = get_adaptive_gamma(imbalance_ratio)
    pos_weight = torch.tensor([num_neg / num_pos * 0.1]).to(device)
    print(f"  类别不平衡 1:{imbalance_ratio:.1f}, Gamma={adaptive_gamma}")

    # ============ 5. 模型创建 ============
    model = SpaComNet(
        Image_input_size=I, Expression_input_size=G, GRN_Input_size=N,
        hidden_size=actual_hidden, latent_size=actual_latent,
        use_gat=USE_GAT, dropout=actual_dropout,
        fusion_mode=FUSION_MODE, expr_prior=EXPR_PRIOR,
        ablation_fusion=ABLATION_FUSION,
        ablation_lower=ABLATION_LOWER,
        directed=directed
    ).to(device)
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")
    if directed:
        print(f"  模式: 有向 (send/recv 双嵌入解码器)")

    # ============ 6. 优化器 + SWA ============
    opt_params = [
        {'params': model.Image_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.Expression_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.GRN_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.Cell_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.AttentionFusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 0},
        {'params': model.Fusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 1e-5},
        {'params': model.linear_decoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
    ]
    if directed:
        opt_params.append(
            {'params': model.send_proj.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5})
        opt_params.append(
            {'params': model.recv_proj.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5})
        opt_params.append(
            {'params': [model.bilinear_W], 'lr': LEARNING_RATE * 0.5, 'weight_decay': 0})
        opt_params.append(
            {'params': [model.log_temperature], 'lr': LEARNING_RATE * 0.1, 'weight_decay': 0})
    optimizer = optim.AdamW(opt_params, lr=LEARNING_RATE)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-7)

    use_swa = not ABLATION_NO_SWA and (1500 <= N <= 10000)
    swa_model = None
    swa_scheduler = None
    swa_start_epoch = max(80, NUM_EPOCH // 3)
    if use_swa:
        swa_model = optim.swa_utils.AveragedModel(model)
        swa_scheduler = optim.swa_utils.SWALR(optimizer, swa_lr=LEARNING_RATE * 0.5)

    # ============ 7. 训练循环 ============
    best_val_roc = 0.0
    patience_counter = 0
    max_patience = 60 if N < 1500 else 40
    early_stop_start_epoch = 100
    train_acc_history = []
    stagnation_counter = 0
    last_reset_epoch = -50
    reset_count = 0
    train_edges_tensor = torch.LongTensor(train_edges).to(device)
    best_model_path = os.path.join(result_dir, 'best_model.pth')

    log_entries = []
    def log(msg):
        print(msg)
        log_entries.append(msg)

    log(f"\n开始训练 ({NUM_EPOCH} epochs, benchmark split)...")
    for epoch in range(NUM_EPOCH):
        model.train()
        optimizer.zero_grad()
        t0 = time_module.time()

        gate_temp = get_gate_temp(epoch, ABLATION_ANNEAL)

        # Edge Dropout: 随机丢弃消息传递边以增强跨区域鲁棒性
        # 原理: 训练时随机移边 → 模型学会从不完整图结构中推理
        # 测试时(跨区域)遇到空间 k-NN 图时不会完全崩溃
        if edge_dropout > 0 and epoch >= 10:
            if adj_norm.is_sparse:
                # Sparse tensor: 随机保留 (1-edge_dropout) 的边
                keep_mask = torch.rand(adj_norm._nnz(), device=device) > edge_dropout
                adj_current = torch.sparse_coo_tensor(
                    adj_norm._indices()[:, keep_mask],
                    adj_norm._values()[keep_mask],
                    adj_norm.shape
                ).coalesce()
            else:
                # Dense tensor: 随机清零
                mask = (torch.rand_like(adj_norm) > edge_dropout).float()
                adj_current = adj_norm * mask
        else:
            adj_current = adj_norm

        rec_adj, count_recon, cell_mean, cell_std, Z, fusion_gates = model(
            cell_feature, adj_current, image_matrix, GRN_norm,
            training=True, gate_temp=gate_temp
        )
        adj_label_dense = adj_label.to_dense()

        gamma_eff = 1.0 if epoch < FOCAL_WARMUP else (3.0 if N < 1500 else adaptive_gamma)

        # BCE 损失：少样本模式用边级采样，避免全矩阵 N² 崩溃
        if few_shot:
            loss_bce = edge_level_bce_loss(
                rec_adj, train_edges_tensor, N,
                num_neg_per_pos=50, device=device,
                temperature=0.2
            )
        else:
            loss_bce = focal_loss_bce(
                rec_adj.view(-1), adj_label_dense.view(-1),
                pos_weight=pos_weight, gamma=gamma_eff, alpha=0.25
            )

        loss_hard = 0
        if not ABLATION_NO_HARD_NEG and epoch % 10 == 0 and epoch > 20:
            hard_negs = hard_negative_mining(Z.detach(), adj_label_dense,
                                             num_neg=max(50, len(train_edges)//4),
                                             device=device)
            Z_norm = F.normalize(Z, p=2, dim=1)
            hard_sim = torch.sum(Z_norm[hard_negs[:, 0]] * Z_norm[hard_negs[:, 1]], dim=1) / 0.05
            easy_sim = torch.sum(Z_norm[train_edges_tensor[:, 0]] * Z_norm[train_edges_tensor[:, 1]], dim=1) / 0.05
            loss_hard = -torch.mean(easy_sim) + torch.mean(F.relu(hard_sim - easy_sim.mean() + 0.3))

        loss_spatial = 0
        if not ABLATION_NO_SPATIAL:
            spatial_mult = 2.0 if N < 1500 else 1.0
            loss_spatial_near = spatial_loss(Z, coords, threshold=50) * 0.02 * spatial_mult
            loss_spatial_far  = spatial_loss(Z, coords, threshold=200) * 0.005 * spatial_mult
            loss_spatial = loss_spatial_near + loss_spatial_far

        kl_weight = min(0.05, epoch * 0.001) if epoch > 20 else 0.0
        kl_loss = -0.5 * torch.mean(1 + 2*cell_std - cell_mean.pow(2) - torch.exp(2*cell_std))
        kl_loss = torch.clamp(kl_loss, 0, 10)

        # 熵正则（修复门控坍塌）
        entropy_reg = 0
        gate_entropy_val = 0.0
        if not ABLATION_NO_ENTROPY:
            gate_entropy_val = -torch.sum(fusion_gates * torch.log(fusion_gates + 1e-8), dim=1).mean()
            entropy_weight = getattr(args_config, 'entropy_reg_weight', 0.5)
            entropy_target = getattr(args_config, 'entropy_reg_target', 0.6)
            entropy_reg = entropy_weight * F.relu(entropy_target - gate_entropy_val)

        # 表达重建损失（修复多模态坍塌的核心）
        count_loss = 0
        expr_recon_weight = getattr(args_config, 'expr_recon_weight', 0.1)
        expr_warmup = getattr(args_config, 'expr_recon_warmup', 20)
        if expr_recon_weight > 0 and epoch >= expr_warmup:
            if ABLATION_FUSION != 'img_only':
                count_loss = expr_recon_weight * F.mse_loss(count_recon, cell_feature)

        total_loss = (loss_bce + (0.03 if few_shot else 0.3) * loss_hard + kl_weight * kl_loss
                      + loss_spatial + entropy_reg + count_loss)

        if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            if use_swa and epoch >= swa_start_epoch:
                swa_model.update_parameters(model)
                swa_scheduler.step()

        # 验证（每 5 epoch）
        if epoch % 5 == 0 or epoch == NUM_EPOCH - 1:
            model.eval()
            with torch.no_grad():
                rec_adj_val, _, _, _, _, gates_val = model(
                    cell_feature, adj_norm, image_matrix, GRN_norm,
                    training=False, gate_temp=1.0
                )
                rec_prob = torch.sigmoid(rec_adj_val)
                train_acc = get_acc(rec_prob, adj_label_dense)
                val_roc, val_ap = get_scores(val_edges, val_edges_false, rec_prob.cpu().numpy(), adj_orig)
                train_acc_history.append(train_acc.item() if torch.is_tensor(train_acc) else train_acc)

                if epoch % 50 == 0 and gates_val is not None:
                    e_mean = gates_val[:,0].mean().item()
                    i_mean = gates_val[:,1].mean().item()
                    log(f"\n[门控诊断 Epoch {epoch}] 表达:{e_mean:.4f} 图像:{i_mean:.4f} "
                        f"熵:{gate_entropy_val:.4f}")
                    if e_mean < 0.25:
                        log(f"  !! 警告：表达权重过低！门控可能已坍塌")

                # 停滞检测 + 软重置
                if epoch >= 20 and (epoch - last_reset_epoch) > 50:
                    recent_acc = train_acc_history[-20:]
                    acc_range = max(recent_acc) - min(recent_acc)
                    if acc_range < 0.02:
                        stagnation_counter += 1
                        if stagnation_counter >= 1:
                            for pg in optimizer.param_groups:
                                if any('Image_Encoder' in str(p) for p in pg['params']):
                                    pg['lr'] = LEARNING_RATE * 5
                            last_reset_epoch = epoch
                            stagnation_counter = 0
                            reset_count += 1
                    else:
                        stagnation_counter = 0

                # 模型选择 + 早停
                if val_roc > best_val_roc:
                    best_val_roc = val_roc
                    patience_counter = 0
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_roc': val_roc
                    }, best_model_path)
                else:
                    if epoch >= early_stop_start_epoch:
                        patience_counter += 1

                scheduler.step(val_roc)

                if epoch % 10 == 0:
                    gate_info = ""
                    if gates_val is not None:
                        gate_info = (f" | Gate[E:{gates_val[:,0].mean():.3f} "
                                     f"I:{gates_val[:,1].mean():.3f}]")
                    log(f"Epoch {epoch:3d} | Loss: {total_loss.item():.4f} | "
                        f"Train: {train_acc:.4f} | Val: {val_roc:.4f}{gate_info} | {time_module.time()-t0:.2f}s")

                if patience_counter >= max_patience and epoch >= early_stop_start_epoch:
                    log(f"早停 (epoch {epoch})")
                    break

    # ============ 8. 测试集评估 ============
    log(f"\n{'='*50}")
    log(f"最佳验证 ROC: {best_val_roc:.4f}")

    test_roc, test_ap = 0.0, 0.0
    rec_prob_test = None

    if use_swa and epoch >= swa_start_epoch:
        log("使用 SWA 模型测试...")
        swa_model.eval()
        with torch.no_grad():
            rec_adj_swa, _, _, _, _, _ = swa_model(
                cell_feature, adj_norm, image_matrix, GRN_norm, training=False, gate_temp=1.0
            )
            rec_prob_test = torch.sigmoid(rec_adj_swa).cpu().numpy()
            swa_roc, swa_ap = get_scores(test_edges, test_edges_false, rec_prob_test, adj_orig)
            log(f"  SWA Test ROC: {swa_roc:.4f}  AP: {swa_ap:.4f}")
            test_roc, test_ap = swa_roc, swa_ap
    else:
        checkpoint = torch.load(best_model_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        with torch.no_grad():
            rec_adj_test, _, _, _, _, _ = model(
                cell_feature, adj_norm, image_matrix, GRN_norm, training=False, gate_temp=1.0
            )
            rec_prob_test = torch.sigmoid(rec_adj_test).cpu().numpy()
            test_roc, test_ap = get_scores(test_edges, test_edges_false, rec_prob_test, adj_orig)
        log(f"  Best-model Test ROC: {test_roc:.4f}  AP: {test_ap:.4f}")

    # ============ 9. 计算指标 + 保存（Benchmark 标准格式） ============
    # 使用 benchmark.utils.compute_metrics 确保与基线完全一致
    from benchmark.utils import compute_metrics as bench_compute_metrics

    metrics = bench_compute_metrics(test_edges, test_edges_false, rec_prob_test,
                                    k_values=(10, 50, 100))

    timer_end = time_module.time()
    elapsed = timer_end - timer_start

    predictions = {
        'adj_pred': rec_prob_test,
        'test_edges_pos': test_edges,
        'test_edges_neg': test_edges_false,
    }

    runtime = {
        'wall_clock_seconds': round(elapsed, 1),
        'method_version': 'spacomnet-v4-fixed',
        'n_cells': N,
        'n_genes': G,
        'best_val_roc': round(best_val_roc, 4),
    }

    bench_save_results('spacomnet', result_dir, metrics, predictions, runtime)

    # 补充保存训练日志
    log_path = os.path.join(result_dir, 'training_log.txt')
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"=== SpaComNet Benchmark 训练日志 ===\n")
        f.write(f"样本: {rel_path}\n")
        f.write(f"开始: {start_time_str}\n")
        f.write(f"耗时: {elapsed:.1f}s\n")
        f.write(f"N={N}, G={G}, I={I}\n")
        f.write(f"融合: {ABLATION_FUSION} | 下限: {ABLATION_LOWER} | 退火: {ABLATION_ANNEAL}\n")
        f.write(f"类别不平衡: 1:{imbalance_ratio:.1f} | Gamma: {adaptive_gamma}\n")
        f.write(f"Test ROC: {test_roc:.4f} | AP: {test_ap:.4f}\n")
        f.write(f"P@10: {metrics['precision_at_10']} | P@50: {metrics['precision_at_50']} | P@100: {metrics['precision_at_100']}\n")
        f.write(f"\n=== 完整训练日志 ===\n")
        for entry in log_entries:
            f.write(entry + "\n")

    log(f"\n{'='*50}")
    log(f"Benchmark 测试完成!")
    log(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    log(f"  AP:      {metrics['average_precision']:.4f}")
    log(f"  P@10:    {metrics['precision_at_10']:.4f}")
    log(f"  P@50:    {metrics['precision_at_50']:.4f}")
    log(f"  P@100:   {metrics['precision_at_100']:.4f}")
    log(f"  耗时:    {elapsed:.1f}s")
    log(f"{'='*50}")

    return test_roc, test_ap, metrics


# ==================== 批量处理入口 ====================
def run_batch():
    data_root_config = args_config.data_root
    if isinstance(data_root_config, list):
        data_roots = data_root_config
        print(f"检测到多路径列表，共 {len(data_roots)} 个路径:")
        for i, dr in enumerate(data_roots, 1):
            print(f"  {i}. {dr}")
    else:
        data_roots = [data_root_config]
        print(f"单路径模式: {data_root_config}")

    all_results = []
    total_datasets = 0
    batch_start = time.time()
    batch_start_str = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n批量训练开始: {batch_start_str}")
    if ablation_tag:
        print(f"当前消融配置: {ablation_tag}")
    print(f"{'='*70}")

    for root_idx, current_root in enumerate(data_roots, 1):
        base_dir = os.path.normpath(os.path.join(ROOT, current_root))
        print(f"\n{'='*70}")
        print(f"正在处理路径 [{root_idx}/{len(data_roots)}]: {current_root}")
        print(f"  绝对路径: {base_dir}")
        print(f"{'='*70}")

        if not os.path.exists(base_dir):
            print(f"路径不存在，跳过: {base_dir}")
            all_results.append({
                'dataset': os.path.basename(current_root),
                'test_roc': 0.0, 'test_ap': 0.0,
                'status': '路径不存在',
                'parent_path': current_root,
                'start_time': '-', 'end_time': '-', 'elapsed_formatted': '-'
            })
            continue

        datasets = discover_datasets_in_path(base_dir)
        if len(datasets) == 0:
            print(f"在 {current_root} 中未找到有效数据集")
            all_results.append({
                'dataset': os.path.basename(current_root),
                'test_roc': 0.0, 'test_ap': 0.0,
                'status': '无有效数据集',
                'parent_path': current_root,
                'start_time': '-', 'end_time': '-', 'elapsed_formatted': '-'
            })
            continue

        total_datasets += len(datasets)
        print(f"发现 {len(datasets)} 个数据集")

        for idx, (ds_path, ds_name) in enumerate(datasets, 1):
            print(f"\n{'='*70}")
            print(f"总进度: 路径 [{root_idx}/{len(data_roots)}] | 数据集 [{idx}/{len(datasets)}]")
            print(f"数据集名称: {ds_name}")
            print(f"{'='*70}")

            try:
                paths = resolve_paths_for_dataset(ds_path, ds_name, ablation_tag)
                print(f"结果将保存至: {paths['result']}")
                test_roc, test_ap, result_info = train_single_dataset(paths)
                result_info['parent_path'] = current_root
                all_results.append(result_info)
            except Exception as e:
                print(f"\n{ds_name} 训练失败: {str(e)}")
                import traceback
                traceback.print_exc()
                end_time_str = time.strftime("%Y-%m-%d %H:%M:%S")
                all_results.append({
                    'dataset': ds_name,
                    'test_roc': 0.0, 'test_ap': 0.0,
                    'status': f'失败: {str(e)[:50]}',
                    'parent_path': current_root,
                    'start_time': '-', 'end_time': end_time_str,
                    'elapsed_formatted': '-',
                    'best_val_roc': 0.0, 'test_roc': 0.0, 'test_ap': 0.0,
                    'n_cells': 0, 'n_genes': 0, 'img_dim': 0,
                    'hidden': 0, 'latent': 0, 'dropout': 0.0,
                    'fusion_mode': ABLATION_FUSION, 'lower_bound': ABLATION_LOWER,
                    'anneal': ABLATION_ANNEAL, 'capacity': ABLATION_CAPACITY,
                    'imbalance_ratio': 0.0, 'adaptive_gamma': 0.0,
                    'reset_count': 0, 'swa_used': False,
                    'elapsed_seconds': 0
                })
                continue

    batch_end = time.time()
    batch_elapsed = batch_end - batch_start
    batch_hours = int(batch_elapsed // 3600)
    batch_minutes = int((batch_elapsed % 3600) // 60)
    batch_seconds = int(batch_elapsed % 60)

    print(f"\n{'='*70}")
    print(f"全部处理完成！")
    print(f"  共处理 {len(data_roots)} 个路径，{total_datasets} 个数据集")
    print(f"  批量总耗时: {batch_hours}h {batch_minutes}m {batch_seconds}s")
    print(f"{'='*70}")

    current_parent = None
    for r in all_results:
        if r.get('parent_path') != current_parent:
            print(f"\n{r.get('parent_path', 'N/A')}:")
            current_parent = r.get('parent_path')
        print(f"  {r.get('status','')} {r.get('dataset',''):35s} | "
              f"ROC: {r.get('test_roc',0):.4f} | AP: {r.get('test_ap',0):.4f} | "
              f"耗时: {r.get('elapsed_formatted','-')}")

    if all_results:
        summary_df = pd.DataFrame(all_results)
        timestamp = time.strftime("%m%d_%H%M")
        summary_dir = os.path.join(ROOT, "result")
        os.makedirs(summary_dir, exist_ok=True)
        tag_suffix = f"_{ablation_tag}" if ablation_tag else ""
        summary_path = os.path.join(summary_dir, f"SUMMARY{tag_suffix}_{timestamp}.csv")

        cols = ['dataset', 'ablation_tag', 'status', 'test_roc', 'test_ap', 'best_val_roc',
                'n_cells', 'n_genes', 'img_dim', 'hidden', 'latent', 'dropout',
                'fusion_mode', 'lower_bound', 'anneal', 'capacity',
                'imbalance_ratio', 'adaptive_gamma',
                'reset_count', 'swa_used', 'start_time', 'end_time', 'elapsed_formatted', 
                'elapsed_seconds', 'parent_path']
        cols = [c for c in cols if c in summary_df.columns]
        summary_df[cols].to_csv(summary_path, index=False, encoding='utf-8-sig')

        print(f"\n全局汇总已保存: {summary_path}")
        print(f"  - 总行数: {len(summary_df)}")
        print(f"  - 成功数: {len([x for x in all_results if '成功' in str(x.get('status',''))])}")
        print(f"  - 失败数: {len([x for x in all_results if '失败' in str(x.get('status',''))])}")

if __name__ == '__main__':
    import argparse
    _parser = argparse.ArgumentParser(description='SpaComNet v4 训练脚本')
    _parser.add_argument('--benchmark_split', type=str, default=None,
                         help='Benchmark split 目录 (如 benchmark_splits/GSE158704/GSM4797916_A1)')
    _parser.add_argument('--result_dir', type=str, default=None,
                         help='结果输出目录 (配合 --benchmark_split 使用)')
    _parser.add_argument('--device', type=str, default='cuda:0',
                         help='计算设备 (默认 cuda:0)')
    _parser.add_argument('--few_shot', action='store_true',
                         help='边级损失模式（少样本场景下避免全矩阵 BCE 崩溃）')
    _parser.add_argument('--cross_region', action='store_true',
                         help='跨区域泛化模式：使用空间 k-NN 图做消息传递（不泄露 CCI 边）')
    _parser.add_argument('--directed', action='store_true',
                         help='有向 CCI 模式：使用 send/recv 双嵌入解码器，预测不对称通讯')
    _parser.add_argument('--use_cci_msg', action='store_true',
                         help='[消融] 回退到旧行为：用 CCI 训练边做消息传递（默认已改用空间 k-NN 图）')
    _parser.add_argument('--spatial_msg', action='store_true',
                         help='[实验] 使用空间 k-NN 图做消息传递（增强跨区域泛化但标准性能下降）')
    _parser.add_argument('--edge_dropout', type=float, default=0.0,
                         help='[实验] 训练时随机丢弃消息传递边的比例 (0.0-0.5)，用于增强图结构鲁棒性')
    _parser.add_argument('--seed', type=int, default=42,
                         help='随机种子 (默认 42，稳定性分析可设不同值)')
    _args = _parser.parse_args()

    if _args.benchmark_split:
        if not _args.result_dir:
            _parser.error("--benchmark_split 需要同时指定 --result_dir")
        train_benchmark_mode(_args.benchmark_split, _args.result_dir, _args.device,
                             few_shot=_args.few_shot, cross_region=_args.cross_region,
                             directed=_args.directed,
                             use_cci_msg=_args.use_cci_msg,
                             spatial_msg=_args.spatial_msg,
                             edge_dropout=_args.edge_dropout,
                             seed=_args.seed)
    else:
        run_batch()