#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SpaComNet 训练脚本 v8 — 唯一训练入口 (benchmark split → 训练 → 评估保存)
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

# ==================== 超参数读取 ====================
HIDDEN_SIZE = 1024
LATENT_SIZE = 512
DROPOUT = 0.5
USE_GAT = False
NUM_EPOCH = 300
LEARNING_RATE = 0.0001
EXPR_PRIOR = 0.65
FOCAL_WARMUP = 20

# ==================== 默认细粒度参数 ====================
ABLATION_FUSION = 'gated'
ABLATION_LOWER = 0.1
ABLATION_ANNEAL = '3stage'
ABLATION_CAPACITY = 'auto'
ABLATION_NO_GRN = False
ABLATION_NO_SPATIAL = False
ABLATION_NO_HARD_NEG = False
ABLATION_NO_SWA = True       # 修改：默认禁用 SWA（消融实验最大收益）
ABLATION_NO_ENTROPY = False

# ==================== 模型导入 (从 model/ 包) ====================
from model.layers import GraphConvSparse, GraphAttentionSparse, VGAE, Linear_Encoder, AttentionFusion
from model.fusion import GatedFusion, DummyFusion
from model.spacomnet import SpaComNet


# ==================== 训练工具函数 ====================
# (功能已提取到 model/training.py，此处重新导入)
from model.training import (
    focal_loss_bce, edge_level_bce_loss, build_spatial_knn_graph,
    hard_negative_mining, spatial_loss, get_acc, get_scores,
    get_gate_temp, get_capacity_config
)

# ==================== Benchmark 模式训练 ====================
def _compute_hvg(expression, hvg_top_k):
    """Compute top-N highly variable genes (Seurat-style) on raw expression.

    Returns list of gene indices sorted by raw index order.
    """
    import warnings as _wrn
    with _wrn.catch_warnings():
        _wrn.simplefilter("ignore")
        expr_log = np.log1p(expression)  # [N, G_orig]
        means = expr_log.mean(axis=0)
        vars_ = expr_log.var(axis=0)
        dispersion = np.where(means > 0, vars_ / (means + 1e-8), 0)
        n_bins = 20
        n_per_bin = max(1, hvg_top_k // n_bins)
        mean_bins = np.digitize(means, np.percentile(
            means[means > 0], np.linspace(0, 100, n_bins + 1)[1:-1]))
        hvg = []
        for b in range(n_bins + 2):
            bin_mask = mean_bins == b
            if bin_mask.sum() == 0:
                continue
            bin_disp = dispersion[bin_mask]
            bin_idx = np.where(bin_mask)[0]
            top_local = bin_idx[np.argsort(bin_disp)[-min(n_per_bin, len(bin_idx)):]]
            hvg.extend(top_local.tolist())
        return np.array(sorted(hvg[:hvg_top_k]))

def train_benchmark_mode(split_dir, result_dir, device_str='cuda:0', seed=42,
                         few_shot=False, scc_protocol=True, scc_focal=False,
                         spatial_msg=False, edge_dropout=0.0,
                         contrastive_weight=0.0075, image_only=False,
                         image_only_fusion=False, expression_only=False, concat_fusion=False,
                         spatial_k=5, hvg_top_k=0, no_pca=False,
                         gran_hybrid=False, gran_only=True,
                         grn_adj_zeros=False, grn_adj_eye=False, grn_mlp=False,
                         grn_mlp_resln=False, train_gene_reduce=False,
                         freeze_grn_encoder=False, grn_linear=False,
                         gene_mlp_dims=None,
                         grn_shuffle_edges=False, grn_coexpr=False,
                         grn_drop_edges=0.0,
                         grn_mask_nodes=0.0, grn_mask_nodes_full=0.0,
                         grn_species='human',
                         num_epoch=0,
                         cv_fold=-1, cv_total=5,
                         decoder_type='vgae', gcn_layers=2,
                         no_msg_graph=False,
                         spatial_excl_label=False, spatial_excl_k=10,
                         drop_msg_edges=0.0,
                         drop_train_edges=0.0, false_graph_edges=0.0,
                         no_spatial_loss=True, no_hard_mining=True,
                         expr_recon_weight_cli=None,
                         no_gene_reduce=False, pca_dim=256,
                         use_mlp_encoders=False, encoder_layers=3,
                         gene_recon_weight=1.0, gene_kl_weight=1.0, noise_scale=0.1,
                         expr_recon_target='log_hvg', decoder_norm='prod'):
    """Train SpaComNet using benchmark split. Test edges never touched."""

    import time as time_module
    # benchmark.utils 的 import 放在这里避免循环依赖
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

    # 从 split_dir 反推原始数据路径: benchmark_splits_v3/GSE158704/GSM4797916_A1_v2_strat/ → Dataset/GSE158704/GSM4797916_A1/
    # 尝试多个可能的基准目录
    import re
    for base_dir in ['benchmark_splits_v3', 'benchmark_splits']:
        try:
            rel_path = os.path.relpath(split_dir, os.path.join(ROOT_LOCAL, base_dir))
            if not rel_path.startswith('..'):
                break
        except ValueError:
            continue
    # 去掉后缀 ( _directed, _cross_region, _few_*, _v2_* )
    rel_path_clean = re.sub(r'_(directed|cross_region|few_.*|v2_.*)$', '', rel_path)
    # Determine sample_path: use Dataset/ for real data, or fixed mapping for CV splits
    if split_dir.startswith('outputs/cv_splits/'):
        cv_sample = split_dir.split('/')[2]
        orig_sample = cv_sample.split('_fold')[0]
        from benchmark.config import KNOWN_SAMPLES
        if orig_sample in KNOWN_SAMPLES:
            ds, sm = KNOWN_SAMPLES[orig_sample]
            sample_path = os.path.join(ROOT_LOCAL, 'Dataset', ds, sm)
        else:
            sample_path = os.path.join(ROOT_LOCAL, 'Dataset', rel_path_clean)
    elif os.path.exists(os.path.join(ROOT_LOCAL, 'Dataset', rel_path_clean)):
        sample_path = os.path.join(ROOT_LOCAL, 'Dataset', rel_path_clean)
    else:
        sample_path = os.path.join(ROOT_LOCAL, rel_path_clean)  # fallback: split_dir relative to root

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
    cell_feature_orig_raw = feat_data['expression'].astype(np.float32)  # [N, G_orig] — 保留原始
    image_matrix_np = feat_data['image_features'].astype(np.float32)
    coords_np = feat_data['coords'].astype(np.float32)
    image_matrix_raw_np = image_matrix_np.copy()  # ★ 保留原始图像特征 (--no_pca 直进 MLP 编码器用)
    N, G_orig = cell_feature_orig_raw.shape
    I_raw = image_matrix_np.shape[1]
    print(f"  特征加载: {N}细胞 × {G_orig}基因, 图像{I_raw}维")

    if no_pca:
        # ★ 去 PCA: 原始特征直进逐模态 MLP 编码器 (Linear_Encoder 学降维)
        #   Image_Encoder = Linear_Encoder(100352→512→256); Expression_Encoder = Linear_Encoder(33538→512→256)
        image_matrix_np = image_matrix_raw_np                       # [N, 100352]
        cell_feature_np = cell_feature_orig_raw                     # [N, 33538] (全基因, 不做 HVG)
        print(f"  [no_pca] 原始特征直进 MLP 编码器: 图像 [N,{image_matrix_np.shape[1]}], 表达 [N,{cell_feature_np.shape[1]}]")
    else:
        # ============ PCA 降维 (图像 100352→256, 表达 G_orig→256) ============
        # 缓存到 split_dir 下避免重复计算
        PCA_CACHE_DIR = os.path.join(split_dir, '_pca_cache')
        os.makedirs(PCA_CACHE_DIR, exist_ok=True)
        # 缓存文件名包含 HVG 信息，避免不同配置混淆
        hvg_suffix = f'_hvg{hvg_top_k}' if hvg_top_k > 0 else ''
        img_pca_path = os.path.join(PCA_CACHE_DIR, f'img_pca_{pca_dim}{hvg_suffix}.npy')
        expr_pca_path = os.path.join(PCA_CACHE_DIR, f'expr_pca_{pca_dim}{hvg_suffix}.npy')

        hvg_indices_path = os.path.join(PCA_CACHE_DIR, f'hvg_indices{hvg_suffix}.npy')

        if os.path.exists(img_pca_path) and os.path.exists(expr_pca_path):
            print(f"  PCA 缓存命中, 加载已降维特征...")
            image_matrix_np = np.load(img_pca_path).astype(np.float32)
            cell_feature_np = np.load(expr_pca_path).astype(np.float32)
            # Also load cached HVG indices (needed for feedback module etc.)
            if hvg_top_k > 0 and hvg_top_k < G_orig:
                if os.path.exists(hvg_indices_path):
                    hvg_indices = np.load(hvg_indices_path)
                    print(f"  HVG 索引缓存命中: {len(hvg_indices)} 基因")
                else:
                    # PCA cache hit but HVG cache missing (race condition) → recompute
                    print(f"  HVG 索引缓存缺失, 重新计算...")
                    hvg_indices = _compute_hvg(cell_feature_orig_raw, hvg_top_k)
        else:
            # --- HVG 过滤: 在 PCA 之前只保留高可变基因 ---
            if hvg_top_k > 0 and hvg_top_k < G_orig:
                print(f"  HVG 过滤: {G_orig} → {hvg_top_k} 高可变基因...")
                hvg_indices = _compute_hvg(cell_feature_orig_raw, hvg_top_k)
                cell_feature_orig_hvg = cell_feature_orig_raw[:, hvg_indices]
                G_hvg = len(hvg_indices)
                np.save(hvg_indices_path, hvg_indices)  # cache for feedback module reuse
                print(f"    保留 {G_hvg} 个高可变基因 (目标 {hvg_top_k})")
                # PCA on HVG subset (import at the right scope level)
                from sklearn.decomposition import PCA
                print(f"  图像 PCA 降维: {I_raw} → {pca_dim} ...")
            else:
                from sklearn.decomposition import PCA
            img_pca = PCA(n_components=pca_dim, random_state=42)
            image_matrix_np = img_pca.fit_transform(image_matrix_np).astype(np.float32)
            np.save(img_pca_path, image_matrix_np)
            print(f"    解释方差比: {img_pca.explained_variance_ratio_.sum():.3f}")

            # 选择表达矩阵: HVG 过滤后用 HVG 子集，否则用全基因组
            if hvg_top_k > 0 and hvg_top_k < G_orig:
                expr_for_pca = cell_feature_orig_hvg
                print(f"  表达 PCA 降维: {G_hvg}(HVG) → {pca_dim} ...")
            else:
                expr_for_pca = cell_feature_orig_raw
                print(f"  表达 PCA 降维: {G_orig} → {pca_dim} ...")
            expr_pca = PCA(n_components=pca_dim, random_state=42)
            cell_feature_np = expr_pca.fit_transform(expr_for_pca).astype(np.float32)
            np.save(expr_pca_path, cell_feature_np)
            print(f"    解释方差比: {expr_pca.explained_variance_ratio_.sum():.3f}")


    I = image_matrix_np.shape[1]
    G = cell_feature_np.shape[1]
    print(f"  PCA 后: 表达 [N,{G}], 图像 [N,{I}]")

    # ============ 2. 加载 GRN（从原始数据目录） ============
    # 查找原始数据目录: 先尝试从 features.npz 中的 sample_dir 获取
    sample_dir_from_feat = feat_data.get('sample_dir', None)
    if sample_dir_from_feat is None:
        if split_dir.startswith('outputs/cv_splits/'):
            cv_sample = split_dir.split('/')[2]
            orig_sample = cv_sample.split('_fold')[0]
            from benchmark.config import KNOWN_SAMPLES
            if orig_sample in KNOWN_SAMPLES:
                ds, sm = KNOWN_SAMPLES[orig_sample]
                sample_path = os.path.join(ROOT_LOCAL, 'Dataset', ds, sm)
            else:
                sample_path = os.path.join(ROOT_LOCAL, 'Dataset', rel_path_clean)
        elif rel_path_clean:
            sample_path = os.path.join(ROOT_LOCAL, 'Dataset', rel_path_clean)
        else:
            sample_path = split_dir
    else:
        sample_path = str(sample_dir_from_feat)

    # ============ 2. GRN (gene regulatory network) ============
    # --gran_only/--gran_hybrid: 在 HVG 基因空间构建 TF-TG + L-R 生物学边 GRAN
    # 默认: eye(G) — 无基因级图, VGAE 在 PCA 基因 (256) 上
    if num_epoch > 0:
        globals()['NUM_EPOCH'] = num_epoch
        print(f"  NUM_EPOCH overridden by CLI: {num_epoch}")
    n_genes_grn = G  # default: PCA gene count

    # X_raw_hvg_np / X_raw_hvg_tensor: raw expression for GRN
    X_raw_hvg_np = None
    X_raw_hvg_tensor = None
    # X_log_hvg_np / X_log_hvg_tensor: 归一化 log 表达 (逐基因表达重建目标)
    X_log_hvg_np = None
    X_log_hvg_tensor = None
    cell_feature_orig_hvg = None
    # NOTE: hvg_indices is set in the PCA block above (section 1).
    hvg_indices_grn = None  # populated in GRAN path below
    GRAN_binary_sp = None   # ★ binary GRAN (基因-基因重建目标), 仅 bio-GRN 时非空

    # ★ --gran_only/--gran_hybrid: 纯生物边 GRAN (TF-TG + L-R) 在 HVG 基因空间构建
    build_gran_bio = gran_hybrid or gran_only
    if build_gran_bio:
        # Build GRN on HVG-filtered raw genes for manageable size
        # If --hvg_top_k is set, use that subset; otherwise default to 5000 HVG
        grn_hvg_k = hvg_top_k if hvg_top_k > 0 else 5000
        grn_hvg_k = min(grn_hvg_k, G_orig)

        # Select HVG genes (reuse _compute_hvg)
        hvg_indices_grn = _compute_hvg(cell_feature_orig_raw, grn_hvg_k)
        X_raw_hvg_np = cell_feature_orig_raw[:, hvg_indices_grn].astype(np.float32)
        n_genes_grn = len(hvg_indices_grn)
        # ★ 归一化 log HVG 表达 (逐基因表达重建目标, --expr_recon_target log_hvg)
        if expr_recon_target == 'log_hvg':
            _lib = cell_feature_orig_raw.sum(axis=1, keepdims=True)
            X_log_hvg_np = np.log1p(10000.0 * X_raw_hvg_np / np.maximum(_lib, 1e-8)).astype(np.float32)
        print(f"  纯生物 GRAN 模式: HVG top {grn_hvg_k} 基因")
        print(f"    GRN 基因: {n_genes_grn} (HVG top {grn_hvg_k})")
        GRAN_matrix_np = None

        # GRAN 生物学边 (TF-TG 转录调控 + L-R 配体受体)
        import pandas as pd
        from model.create_link_matrix import GRAN
        hvg_names = list(feat_data.get('gene_names', []))[:G_orig]
        hvg_names_grn = [hvg_names[i] for i in hvg_indices_grn]
        count_df = pd.DataFrame(cell_feature_orig_raw[:, hvg_indices_grn],
                                columns=hvg_names_grn)
        if grn_species == 'mouse':
            tf_df = pd.read_csv('Dataset/TFTG/Curate/mouse_TF_Target_clean.txt', sep='\t')
            lr_df = pd.read_csv('Dataset/L_R_file/mouse_lr_pair.txt', sep='\t')
            print(f"  GRN species: mouse (mouse_TF_Target_clean + mouse_lr_pair)")
        else:
            tf_df = pd.read_csv('Dataset/TFTG/Curate/Curate.txt', sep='\t')
            lr_df = pd.read_csv('Dataset/L_R_file/human_lr_pair.txt', sep='\t')
        gran_bin_df = GRAN(tf_df, count_df, lr_df)
        gran_bin = sp.csr_matrix(gran_bin_df.values.astype(np.float32))
        if gran_hybrid and not gran_only:
            print("  [warning] --gran_hybrid 需配共表达 GRN (已移除), 按 gran_only 处理")
        # ★ 消融: GRN 先验 null 对照
        rng_grn = np.random.RandomState(seed + 7777)
        if grn_coexpr:
            from model.create_link_matrix import build_coexpression_grn
            grn_norm, _ = build_coexpression_grn(cell_feature_orig_raw[:, hvg_indices_grn], top_k=10)
            GRAN_matrix_np = grn_norm.astype(np.float32).tocsr()
            print(f"  GRN: 共表达图 (Pearson top-10, {grn_norm.nnz} nnz)")
        else:
            # bio-GRN 基础上做修改 (shuffle / drop / mask 互斥)
            if grn_shuffle_edges:
                from model.create_link_matrix import shuffle_edges_preserve_degree
                gran_bin = shuffle_edges_preserve_degree(gran_bin, rng_grn)
                print(f"  GRN: 度数保持边交换 (边数 {gran_bin.nnz}, 边 identity 打乱)")
            elif grn_drop_edges > 0:
                from model.create_link_matrix import drop_edges_random
                gran_bin = drop_edges_random(gran_bin, grn_drop_edges, rng_grn)
                print(f"  GRN: 删除 {grn_drop_edges*100:.0f}% 边 (剩余 {gran_bin.nnz})")
            elif grn_mask_nodes > 0 or grn_mask_nodes_full > 0:
                frac = grn_mask_nodes if grn_mask_nodes > 0 else grn_mask_nodes_full
                G_grn = gran_bin.shape[0]
                drop_idx = rng_grn.choice(G_grn, int(G_grn * frac), replace=False)
                gran_bin = gran_bin.tolil()
                gran_bin[drop_idx, :] = 0
                gran_bin[:, drop_idx] = 0
                gran_bin = gran_bin.tocsr()
                if grn_mask_nodes_full > 0:
                    X_raw_hvg_np[:, drop_idx] = 0  # 连带删基因表达
                tag = 'GRN+gene_feat' if grn_mask_nodes_full > 0 else '仅GRN'
                print(f"  GRN: 删除 {frac*100:.0f}% 基因节点 ({tag}, 剩 {gran_bin.nnz} nnz)")
            GRAN_binary_sp = gran_bin.copy()  # ★ 归一化前的 binary GRAN, 供基因重建目标
            # 归一化
            deg = np.array(gran_bin.sum(axis=1)).flatten() + 1e-8
            deg_inv_sqrt = sp.diags(1.0 / np.sqrt(deg))
            GRAN_matrix_np = (deg_inv_sqrt @ gran_bin @ deg_inv_sqrt).tocsr().astype(np.float32)
    else:
        GRAN_matrix_np = sp.eye(G, dtype=np.float32).tocsr()
        print(f"  GRN: eye({G}) — unit matrix (消融已确认对结果影响微小于1%)")

    # ★ 消融: GRN 邻接替换 (保持 HVG 基因空间与 gene_feat 路径不变, 仅换 adj 矩阵)
    if grn_adj_zeros:
        GRAN_matrix_np = sp.csr_matrix((n_genes_grn, n_genes_grn), dtype=np.float32)
        GRAN_binary_sp = sp.csr_matrix((n_genes_grn, n_genes_grn), dtype=np.float32)  # 基因重建目标也置零
        print(f"  [消融] GRN adj = 全0 ({n_genes_grn}×{n_genes_grn}) — 基因间零聚合, 仅残差支路")
    elif grn_adj_eye:
        GRAN_matrix_np = sp.eye(n_genes_grn, dtype=np.float32).tocsr()
        GRAN_binary_sp = sp.csr_matrix((n_genes_grn, n_genes_grn), dtype=np.float32)  # 目标=仅自环(无 off-diagonal 边)
        print(f"  [消融] GRN adj = 单位阵 ({n_genes_grn}×{n_genes_grn}) — 基因只有自环, 无基因间边")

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

    # ── CV 模式: 将 train_edges 按密度分层拆分为 cv_total 折 ──
    if 0 <= cv_fold < cv_total:
        from sklearn.model_selection import StratifiedKFold
        rng = np.random.RandomState(seed + cv_fold * 100)
        # 按距离分层: 将 CCI 标签按长度分组，保证每折 Long/Short CCI 比例一致
        coords_for_cv = coords_np
        train_dists = np.sqrt(np.sum((coords_for_cv[train_edges[:, 0]] -
                                      coords_for_cv[train_edges[:, 1]]) ** 2, axis=1))
        # 分为 5 个距离层
        dist_bins = np.digitize(train_dists, np.percentile(train_dists, [20, 40, 60, 80]))
        n_edges = len(train_edges)
        fold_idx = np.zeros(n_edges, dtype=int)
        for bin_val in range(6):
            bin_mask = dist_bins == bin_val
            n_in_bin = bin_mask.sum()
            if n_in_bin >= 5:
                bin_folds = rng.permutation(np.tile(np.arange(cv_total), (n_in_bin // cv_total + 1))[:n_in_bin])
                fold_idx[np.where(bin_mask)[0]] = bin_folds
            else:
                fold_idx[np.where(bin_mask)[0]] = rng.randint(0, cv_total, size=n_in_bin)
        cv_val_mask = fold_idx == cv_fold
        val_edges_cv = train_edges[cv_val_mask]
        train_edges_cv = train_edges[~cv_val_mask]
        # 负边也从 train 密度区域采样
        n_val_neg = min(len(val_edges_cv) * 2, n_edges // 5)
        val_edges_false_cv = np.zeros((n_val_neg, 2), dtype=np.int64)
        for i in range(n_val_neg):
            u = rng.randint(0, N)
            v = rng.randint(0, N)
            while u == v or adj_train_sp[u, v] > 0 or adj_train_sp[v, u] > 0:
                u, v = rng.randint(0, N), rng.randint(0, N)
            val_edges_false_cv[i] = [u, v]
        print(f"  5折CV fold {cv_fold}: train={len(train_edges_cv)}, val={len(val_edges_cv)}")
        val_edges = val_edges_cv
        val_edges_false = val_edges_false_cv
        # 训练时只使用此 fold 的 train edges
        train_edges = train_edges_cv
        # 更新 adj_train: 仅保留当前 fold 的训练边
        adj_train_sp_cv = sp.lil_matrix((N, N), dtype=np.float32)
        for u, v in train_edges:
            adj_train_sp_cv[u, v] = adj_train_sp[u, v] if adj_train_sp[u, v] > 0 else 1.0
            adj_train_sp_cv[v, u] = adj_train_sp[v, u] if adj_train_sp[v, u] > 0 else 1.0
        adj_train_sp = adj_train_sp_cv.tocsr()

    # ★ 稳定性分析①: 随机删除训练集的边 (标签 + 消息图一致删除)
    if drop_train_edges > 0:
        rng = np.random.RandomState(seed)
        n_keep = int(len(train_edges) * (1.0 - drop_train_edges))
        keep = rng.choice(len(train_edges), n_keep, replace=False)
        train_edges = train_edges[keep]
        at = sp.csr_matrix((np.ones(len(train_edges)), (train_edges[:, 0], train_edges[:, 1])),
                           shape=(N, N))
        at = (at + at.T).tocsr()
        at.data = np.ones_like(at.data)
        at.eliminate_zeros()
        adj_train_sp = at
        print(f"  [训练边删除] ratio={drop_train_edges}, 保留 {len(train_edges)} 训练边 (标签+消息图)")

    # 检测是否是有向数据 (数据层标记, 不再支持 --directed 模式)
    split_is_directed = bool(split_data.get('is_directed', np.array([False])).item())
    if split_is_directed:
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

    # Convert HVG raw expression to GPU tensor (for coexpression GRN / 纯生物 GRAN forward pass)
    if X_raw_hvg_np is not None:
        X_raw_hvg_tensor = torch.FloatTensor(X_raw_hvg_np).to(device)
        print(f"  GRN 基因特征: {X_raw_hvg_tensor.shape} (G_grn={n_genes_grn})")
    else:
        X_raw_hvg_tensor = None
    # 归一化 log HVG 表达 → GPU (逐基因表达重建目标)
    if X_log_hvg_np is not None:
        X_log_hvg_tensor = torch.FloatTensor(X_log_hvg_np).to(device)
        print(f"  表达重建目标: log_hvg {X_log_hvg_tensor.shape}")
    else:
        X_log_hvg_tensor = None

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

    # 预构建空间图（--spatial_msg / --edge_dropout 时需要）
    spatial_knn_graph = None

    if spatial_msg or edge_dropout > 0:
        spatial_knn_graph = build_spatial_knn_graph(coords_np, k=spatial_k)
        print(f"  空间 k-NN 图 (k={spatial_k}): {spatial_knn_graph.nnz} 非零元 "
              f"(密度 {spatial_knn_graph.nnz/(spatial_knn_graph.shape[0]**2):.4f})")

    gene_names_orig = list(feat_data.get('gene_names', []))
    if len(gene_names_orig) == 0:
        gene_names_orig = [f'GENE_{i}' for i in range(G_orig)]

    if no_msg_graph:
        # ★ 无消息图 (消融 A5): 恒等图 → GCN 退化为逐节点变换 (纯特征模型)
        msg_passing_graph = sp.eye(N, dtype=np.float32).tocsr()
        msg_graph_mode = 'none'
        print(f"  消息传递图: 无 (恒等图, GCN 退化为逐节点变换)")
    elif spatial_excl_label:
        # ★ 最严格空间图 (消融 A5): k=spatial_excl_k 空间图剔除全部标签边
        #   → 零标签边的纯空间上下文 (6~(excl_k)-近邻边)
        excl_graph = build_spatial_knn_graph(coords_np, k=spatial_excl_k)
        label_mask = (adj_full_sp > 0).astype(np.float32)
        excl_graph = (excl_graph - excl_graph.multiply(label_mask)).tocsr()
        excl_graph.setdiag(0)
        excl_graph.eliminate_zeros()
        # 剔除后重新对称度归一化 + 自环 (与 build_spatial_knn_graph 相同后处理)
        deg = np.array(excl_graph.sum(axis=1)).flatten() + 1e-8
        excl_graph = sp.diags(1.0 / np.sqrt(deg)) @ excl_graph @ sp.diags(1.0 / np.sqrt(deg))
        excl_graph = (excl_graph + sp.eye(N, dtype=np.float32)).tocsr()
        msg_passing_graph = excl_graph
        msg_graph_mode = 'spatial_excl_label'
        print(f"  消息传递图: 空间 k-NN(k={spatial_excl_k}) 剔除全部标签边, "
              f"{msg_passing_graph.nnz} 非零元 (零标签边)")
    elif spatial_msg:
        # [实验性] 空间 k-NN 图做消息传递
        msg_passing_graph = spatial_knn_graph
        msg_graph_mode = 'spatial_knn'
        print(f"  消息传递图: 空间 k-NN, {msg_passing_graph.nnz} 非零元")
    else:
        # 标准模式（默认）：CCI 训练边做消息传递 (val/test 边不在图中, 标准 GAE 协议)
        msg_passing_graph = adj_train_for_norm
        msg_graph_mode = 'adj_train'
        if drop_msg_edges > 0:
            # 消融: 随机删除 adj_train 消息图 frac 比例的边 (标签/训练边不变, 测消息图重要性)
            g = msg_passing_graph.tocoo()
            n_edges = g.nnz
            keep_n = int(n_edges * (1.0 - drop_msg_edges))
            rng = np.random.RandomState(seed)
            keep_idx = rng.choice(n_edges, keep_n, replace=False)
            g = sp.coo_matrix((g.data[keep_idx], (g.row[keep_idx], g.col[keep_idx])),
                              shape=g.shape).tocsr()
            g = (g + g.T).tocsr()
            g.data = np.ones_like(g.data)
            g.eliminate_zeros()
            msg_passing_graph = g
            msg_graph_mode = f'adj_train_drop{int(drop_msg_edges * 100)}'
            print(f"  消息传递图: 训练边随机删除 {int(drop_msg_edges * 100)}% "
                  f"({n_edges}→{msg_passing_graph.nnz} 非零元, 标签不变)")
        else:
            print(f"  消息传递图: CCI 训练边 (标准 GAE, 无 val/test 边), {msg_passing_graph.nnz} 非零元")

    # ★ 稳定性分析②: 随机在消息图注入假边 (标签保持 0 = 标记为假) — 图污染
    if false_graph_edges > 0 and msg_graph_mode == 'adj_train':
        rng2 = np.random.RandomState(seed)
        n_fake = int(false_graph_edges * msg_passing_graph.nnz)
        adj_full_np = adj_full_sp.toarray()
        nonedges = np.argwhere((adj_full_np == 0) & ~np.eye(N, dtype=bool))
        fake = nonedges[rng2.choice(len(nonedges), n_fake, replace=False)]
        fg = sp.csr_matrix((np.ones(len(fake)), (fake[:, 0], fake[:, 1])), shape=(N, N))
        fg = (fg + fg.T).tocsr()
        fg.data = np.ones_like(fg.data)
        msg_passing_graph = (msg_passing_graph + fg).tocsr()
        msg_graph_mode = f'adj_train_false{int(false_graph_edges * 100)}'
        print(f"  [假边标记] ratio={false_graph_edges}, 注入 {n_fake} 条假边到消息图 (标签保持 0 = 标记为假)")

    adj_orig = adj_full_sp.copy()
    # 去掉对角线
    adj_orig.setdiag(0)
    adj_orig.eliminate_zeros()

    # ★ 预计算 adj_full 真边 key (min*N+max), 供 1:1 负采样排除真边 (对齐 DeepLinc sample_neg_edges_clean)
    _af = adj_full_sp.tocoo()
    _keep = _af.row < _af.col
    edge_keys = torch.LongTensor(
        (_af.row[_keep].astype(np.int64) * N + _af.col[_keep].astype(np.int64))
    ).to(device)

    def to_sparse_tensor(mat):
        coo = mat.tocoo()
        indices = torch.LongTensor(np.vstack((coo.row, coo.col)))
        values = torch.FloatTensor(coo.data)
        return torch.sparse_coo_tensor(indices, values, coo.shape).to(device)

    def to_dense_or_sparse_tensor(mat):
        # Small matrix -> dense, large -> sparse.
        N = mat.shape[0]
        if N <= 5000:
            return torch.FloatTensor(mat.toarray()).to(device)
        else:
            return to_sparse_tensor(mat)

    adj_norm = to_dense_or_sparse_tensor(msg_passing_graph)  # 消息传递图
    GRN_norm = to_sparse_tensor(csr_matrix(GRAN_matrix_np))

    # ★ 基因-基因重建目标 (binary GRAN + 自环), 供基因分支 VGAE 的 gene_recon 损失
    if GRAN_binary_sp is not None:
        _Gg = GRAN_binary_sp.shape[0]
        _gene_adj_label = (GRAN_binary_sp + sp.eye(_Gg, dtype=np.float32)).tocsr()
        gene_adj_label_t = to_sparse_tensor(_gene_adj_label)
        gene_pos_weight = torch.tensor(
            float(_Gg * _Gg - _gene_adj_label.nnz) / max(_gene_adj_label.nnz, 1),
            device=device)
    else:
        gene_adj_label_t = None
        gene_pos_weight = None

    # 训练目标标签 (adj_label)
    # 无向模式：添加自环（VGAE 标准做法）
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
    if few_shot:
        print("  训练负采样: 1:50 (few-shot)")
    elif scc_protocol:
        print(f"  训练负采样: 1:1 (scc_protocol{' + focal γ=2' if scc_focal else ' BCE'})")
    else:
        print(f"  训练负采样: 全矩阵 focal (1:{imbalance_ratio:.1f}, γ={adaptive_gamma})")

    # ============ 5. 模型创建 ============
    # SKIP_MLP: 标准配置跳过逐模态 MLP (PCA 特征直进融合); --no_pca / --use_mlp_encoders 时启用 MLP 编码器
    SKIP_MLP = (not no_pca) and (not use_mlp_encoders)

    # 应用 CLI flags 覆写消融配置
    actual_ablation_fusion = ABLATION_FUSION
    if concat_fusion:
        actual_ablation_fusion = 'concat'
        print(f"  [concat_fusion 消融] 简单 concat 融合 (无门控, A2)")
    elif image_only:
        actual_ablation_fusion = 'img_only'
        print(f"  [image_only 消融] 仅使用图像模态 (融合+GRN+残差均无表达)")
    elif image_only_fusion:
        actual_ablation_fusion = 'img_only_fusion'
        print(f"  [image_only_fusion 消融] 仅融合层用图像 (GRN 分支与表达残差保留)")
    elif expression_only:
        actual_ablation_fusion = 'expr_only'
        print(f"  [expression_only 消融] 仅使用表达模态 (MERFISH 等无 H&E 平台)")

    if SKIP_MLP:
        model_I = G
        model_G = G
        actual_latent = G
        actual_hidden = 512
    elif use_mlp_encoders:
        # PCA + MLP 编码器 (解耦): PCA 到 pca_dim, MLP 压缩到固定 latent 256, latent 不随 PCA 维变
        model_I = pca_dim
        model_G = pca_dim
        actual_latent = 256
        actual_hidden = 512
    else:
        model_I = I
        model_G = G

    model = SpaComNet(
        Image_input_size=model_I, Expression_input_size=model_G, GRN_Input_size=N,
        hidden_size=actual_hidden, latent_size=actual_latent,
        use_gat=USE_GAT, dropout=actual_dropout,
        expr_prior=EXPR_PRIOR,
        ablation_fusion=actual_ablation_fusion,
        ablation_lower=ABLATION_LOWER,
        skip_mlp_encoders=SKIP_MLP,
        use_coexpr_grn=build_gran_bio, n_genes_grn=n_genes_grn,
        decoder_type=decoder_type,
        gcn_layers=gcn_layers,
        no_gene_reduce=no_gene_reduce,
        encoder_layers=encoder_layers,
        grn_mlp=grn_mlp,
        grn_mlp_resln=grn_mlp_resln,
        grn_linear=grn_linear,
        gene_mlp_dims=gene_mlp_dims,
        noise_scale=noise_scale,
        recon_output_size=(n_genes_grn if expr_recon_target == 'log_hvg' and X_log_hvg_np is not None else None),
        decoder_norm=decoder_norm,
    ).to(device)

    # ★ config.json: 模型构造参数唯一事实来源 (跨样本迁移 eval-only 用)
    import json as json_mod
    cfg = {
        'Image_input_size': model_I, 'Expression_input_size': model_G,
        'GRN_Input_size': N,
        'hidden_size': actual_hidden, 'latent_size': actual_latent,
        'use_gat': USE_GAT, 'dropout': actual_dropout,
        'expr_prior': EXPR_PRIOR,
        'ablation_fusion': actual_ablation_fusion,
        'ablation_lower': ABLATION_LOWER,
        'skip_mlp_encoders': SKIP_MLP,
        'use_coexpr_grn': build_gran_bio,
        'n_genes_grn': n_genes_grn,
        'decoder_type': decoder_type,
        'gcn_layers': gcn_layers,
        'no_gene_reduce': no_gene_reduce,
        'encoder_layers': encoder_layers,
        'noise_scale': noise_scale,
        'decoder_norm': decoder_norm,
        'recon_output_size': model.linear_decoder[-1].out_features,
        'gene_recon_weight': gene_recon_weight,
        'gene_kl_weight': gene_kl_weight,
        'expr_recon_target': expr_recon_target,
        'expr_recon_weight': (expr_recon_weight_cli if expr_recon_weight_cli is not None else 0.1),
        'scc_protocol': scc_protocol,
        'scc_focal': scc_focal,
        'contrastive_weight': contrastive_weight,
        'grn_species': grn_species,
        'grn_adj_zeros': grn_adj_zeros,
        'grn_adj_eye': grn_adj_eye,
        'grn_mlp': grn_mlp,
        'grn_mlp_resln': grn_mlp_resln,
        'grn_linear': grn_linear,
        'gene_mlp_dims': gene_mlp_dims,
        'freeze_grn_encoder': freeze_grn_encoder,
        'train_gene_reduce': train_gene_reduce,
        'msg_graph_mode': msg_graph_mode,
        'drop_msg_edges': drop_msg_edges,
        'seed': seed, 'N': N,
        'split_dir': split_dir, 'rel_path': rel_path,
        'hvg_top_k': hvg_top_k,
    }
    with open(os.path.join(result_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json_mod.dump(cfg, f, indent=1, ensure_ascii=False)
    print(f"  config.json 已保存 (消息图={msg_graph_mode})")
    # Keep the actual training source identifiable after defaults change.
    import hashlib
    source_root = os.path.dirname(os.path.abspath(__file__))
    source_files = ['train.py', 'model/spacomnet.py', 'model/layers.py',
                    'model/fusion.py', 'model/create_link_matrix.py']
    source_hashes = {}
    for source_name in source_files:
        with open(os.path.join(source_root, source_name), 'rb') as source_handle:
            source_hashes[source_name] = hashlib.sha256(source_handle.read()).hexdigest()
    with open(os.path.join(result_dir, 'training_source_hashes.json'), 'w', encoding='utf-8') as f:
        json_mod.dump(source_hashes, f, indent=2)

    # ============ 6. 优化器 + SWA ============
    opt_params = [
        {'params': model.Image_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.Expression_Encoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': model.Cell_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5},
        {'params': model.AttentionFusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 0},
        {'params': model.Fusion.parameters(), 'lr': LEARNING_RATE*10, 'weight_decay': 1e-5},
        {'params': model.linear_decoder.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5},
        {'params': [model.w_norm_prod], 'lr': LEARNING_RATE, 'weight_decay': 0},  # ★ 范数积系数 (可学习)
    ]
    if not grn_mlp and not grn_linear and not freeze_grn_encoder \
            and not gene_mlp_dims:
        # grn_mlp / grn_linear / gene_mlp_dims 下同样不进 (被 gene_mlp / gene_linear 替代, 见下方)
        # freeze_grn_encoder 下不进 (保持随机初始化, GRN 模块消融对照)
        opt_params.append(
            {'params': model.GRN_Encoder.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5})
    if model.gene_mlp is not None and not freeze_grn_encoder:
        # grn_mlp / gene_mlp_dims 创建的 gene_mlp; freeze_grn_encoder 下冻结 (随机初始化对照)
        opt_params.append(
            {'params': model.gene_mlp.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5})
    if grn_linear and model.gene_linear is not None and not freeze_grn_encoder:
        opt_params.append(
            {'params': model.gene_linear.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5})
    if grn_mlp_resln and model.gene_mlp_resln is not None:
        opt_params.append(
            {'params': model.gene_mlp_resln.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5})
    if model.gene_reduce is not None and train_gene_reduce:
        # 默认冻结 gene_reduce (随机投影, 不进 optimizer); 仅 --train_gene_reduce 时训练
        opt_params.append(
            {'params': model.gene_reduce.parameters(), 'lr': LEARNING_RATE*0.5, 'weight_decay': 1e-5})
    if actual_ablation_fusion in ('img_only', 'img_only_fusion') and model.fusion_proj is not None:
        opt_params.append(
            {'params': model.fusion_proj.parameters(), 'lr': LEARNING_RATE, 'weight_decay': 1e-5})
    optimizer = optim.AdamW(opt_params, lr=LEARNING_RATE)

    def _parameter_l2_norm(module):
        if module is None:
            return None
        squared = sum(
            float(torch.sum(parameter.detach().double() ** 2).cpu())
            for parameter in module.parameters()
        )
        return float(squared ** 0.5)

    gene_reduce_initial_norm = _parameter_l2_norm(model.gene_reduce)
    gene_reduce_nonzero_grad_seen = False
    gene_reduce_grad_finite = True
    gene_reduce_params_finite = True
    gene_reduce_max_grad_norm = 0.0
    nonfinite_loss_seen = False

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-7)

    use_swa = not ABLATION_NO_SWA and (1500 <= N <= 10000)
    swa_model = None
    swa_scheduler = None
    swa_start_epoch = max(80, NUM_EPOCH // 3)
    if use_swa:
        swa_model = optim.swa_utils.AveragedModel(model)
        swa_scheduler = optim.swa_utils.SWALR(optimizer, swa_lr=LEARNING_RATE * 0.5)

    # ============ 7. 训练循环 ============

    # X_raw_forward: passed to model.forward() as source for gene_feat
    # --gran_only/--gran_hybrid: X_raw_hvg_tensor [N, G_grn] → gene_feat.t() [G_grn, N]
    X_raw_forward = X_raw_hvg_tensor

    # Define log before any potential use
    log_entries = []
    def log(msg):
        print(msg)
        log_entries.append(msg)

    patience_counter = 0
    max_patience = 60 if N < 1500 else 40
    early_stop_start_epoch = 100
    train_acc_history = []
    stagnation_counter = 0
    last_reset_epoch = -50
    reset_count = 0
    train_edges_tensor = torch.LongTensor(train_edges).to(device)
    # Square (~8000 cells) model checkpoint is ~800MB; skip save for N>7000
    best_model_path = os.path.join(result_dir, 'best_model.pth')
    skip_save = N > 7000  # avoid disk OOM on largest samples

    best_val_roc = 0.0
    epoch_metrics = []  # 验证集曲线: epoch, AUROC, Accuracy, AUPRC, F1, AP

    log(f"\n开始训练 ({NUM_EPOCH} epochs, benchmark split)...")

    for epoch in range(NUM_EPOCH):
        # --- 可学习 α: 每 epoch 重建扩散图 ---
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

        result = model(
            cell_feature, adj_current, image_matrix, GRN_norm,
            training=True, gate_temp=gate_temp,
            X_raw=X_raw_forward,
        )
        rec_adj = result[0]
        count_recon = result[1]
        cell_mean = result[2]
        cell_std = result[3]
        Z = result[4]
        fusion_gates = result[5]
        adj_label_dense = adj_label.to_dense()

        gamma_eff = 1.0 if epoch < FOCAL_WARMUP else (3.0 if N < 1500 else adaptive_gamma)

        if few_shot:
            loss_bce = edge_level_bce_loss(
                rec_adj, train_edges_tensor, N,
                num_neg_per_pos=50, device=device,
                temperature=0.2,
                edge_keys=edge_keys,
            )
        elif scc_protocol:
            # SpaGraphCCI 协议: 训练用随机 1:1 负边采样 (可选 focal BCE)
            loss_bce = edge_level_bce_loss(
                rec_adj, train_edges_tensor, N,
                num_neg_per_pos=1, device=device,
                temperature=0.2,
                gamma=2.0 if scc_focal else 0.0,
                edge_keys=edge_keys,
            )
        else:
            loss_bce = focal_loss_bce(
                rec_adj.view(-1), adj_label_dense.view(-1),
                pos_weight=pos_weight, gamma=gamma_eff, alpha=0.25
            )

        loss_hard = 0
        if (not no_hard_mining) and (not ABLATION_NO_HARD_NEG) and epoch % 10 == 0 and epoch > 20:
            hard_negs = hard_negative_mining(Z.detach(), adj_label_dense,
                                             num_neg=max(50, len(train_edges)//4),
                                             device=device)
            Z_norm = F.normalize(Z, p=2, dim=1)
            hard_sim = torch.sum(Z_norm[hard_negs[:, 0]] * Z_norm[hard_negs[:, 1]], dim=1) / 0.05
            easy_sim = torch.sum(Z_norm[train_edges_tensor[:, 0]] * Z_norm[train_edges_tensor[:, 1]], dim=1) / 0.05
            loss_hard = -torch.mean(easy_sim) + torch.mean(F.relu(hard_sim - easy_sim.mean() + 0.3))

        loss_spatial = 0
        if (not no_spatial_loss) and (not ABLATION_NO_SPATIAL):
            spatial_mult = 2.0 if N < 1500 else 1.0
            loss_spatial_near = spatial_loss(Z, coords, threshold=50) * 0.02 * spatial_mult
            loss_spatial_far  = spatial_loss(Z, coords, threshold=200) * 0.005 * spatial_mult
            loss_spatial = loss_spatial_near + loss_spatial_far

        # 对比学习损失 (默认 contrastive_weight=0.0075)
        loss_contrastive = 0
        if contrastive_weight > 0:
            from model.training import contrastive_loss as cl_fn
            loss_contrastive = contrastive_weight * cl_fn(
                Z, train_edges_tensor, N,
                num_neg=5000, temperature=0.2, device=device
            )

        kl_weight = min(0.05, epoch * 0.001) if epoch > 20 else 0.0
        kl_loss = -0.5 * torch.mean(1 + 2*cell_std - cell_mean.pow(2) - torch.exp(2*cell_std))
        kl_loss = torch.clamp(kl_loss, 0, 10)

        # 熵正则（修复门控坍塌）
        entropy_reg = 0
        gate_entropy_val = 0.0
        if not ABLATION_NO_ENTROPY:
            gate_entropy_val = -torch.sum(fusion_gates * torch.log(fusion_gates + 1e-8), dim=1).mean()
            entropy_weight = 0.5
            entropy_target = 0.6
            entropy_reg = entropy_weight * F.relu(entropy_target - gate_entropy_val)

        # 表达重建损失（修复多模态坍塌的核心）
        count_loss = 0
        if expr_recon_weight_cli is not None:
            expr_recon_weight = expr_recon_weight_cli
        else:
            expr_recon_weight = 0.1
        expr_warmup = 20
        if expr_recon_weight > 0 and epoch >= expr_warmup:
            if ABLATION_FUSION != 'img_only':
                _recon_target = (X_log_hvg_tensor
                                 if (expr_recon_target == 'log_hvg' and X_log_hvg_tensor is not None)
                                 else cell_feature)
                count_loss = expr_recon_weight * F.mse_loss(count_recon, _recon_target)

        # ★ 基因-基因重建损失 (让 GRN_Encoder 也变完整 VGAE): A_pred [G,G] 对 binary GRAN 做 BCE
        gene_recon_loss = 0
        if gene_recon_weight > 0 and gene_adj_label_t is not None:
            _gene_A_pred = getattr(model, 'gene_A_pred_out', None)
            if _gene_A_pred is not None:
                gene_recon_loss = gene_recon_weight * F.binary_cross_entropy_with_logits(
                    _gene_A_pred, gene_adj_label_t.to_dense(), pos_weight=gene_pos_weight)

        # ★ 基因分支 KL (对齐细胞分支 kl_weight 节奏): 让 GRN_Encoder 也变完整 VGAE
        gene_kl_loss = 0
        if gene_kl_weight > 0 and kl_weight > 0:
            _gene_logstd = getattr(model, 'gene_logstd_out', None)
            _gene_mean = getattr(model, 'gene_mean_out', None)
            if _gene_logstd is not None and _gene_mean is not None:
                gene_kl_loss = gene_kl_weight * kl_weight * (
                    -0.5 * torch.mean(1 + 2 * _gene_logstd - _gene_mean.pow(2) - torch.exp(2 * _gene_logstd))
                )
                gene_kl_loss = torch.clamp(gene_kl_loss, 0, 10)

        total_loss = (loss_bce + (0.03 if few_shot else 0.3) * loss_hard + kl_weight * kl_loss
                      + loss_spatial + loss_contrastive + entropy_reg + count_loss + gene_recon_loss
                      + gene_kl_loss)

        if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
            total_loss.backward()
            if model.gene_reduce is not None:
                for parameter in model.gene_reduce.parameters():
                    if parameter.grad is None:
                        continue
                    grad = parameter.grad.detach()
                    gene_reduce_nonzero_grad_seen |= bool(torch.count_nonzero(grad).item())
                    gene_reduce_grad_finite &= bool(torch.isfinite(grad).all().item())
                    gene_reduce_max_grad_norm = max(
                        gene_reduce_max_grad_norm, float(torch.linalg.vector_norm(grad).cpu())
                    )
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            if model.gene_reduce is not None:
                gene_reduce_params_finite &= all(
                    bool(torch.isfinite(parameter.detach()).all().item())
                    for parameter in model.gene_reduce.parameters()
                )
            if use_swa and epoch >= swa_start_epoch:
                swa_model.update_parameters(model)
                swa_scheduler.step()
        else:
            nonfinite_loss_seen = True

        # 验证（每 5 epoch）
        if epoch % 5 == 0 or epoch == NUM_EPOCH - 1:
            model.eval()
            with torch.no_grad():
                result_eval = model(
                    cell_feature, adj_norm, image_matrix, GRN_norm,
                    training=False, gate_temp=1.0,
                    X_raw=X_raw_forward,
                )
                rec_adj_val = result_eval[0]
                gates_val = result_eval[5]
                rec_prob = torch.sigmoid(rec_adj_val)
                train_acc = get_acc(rec_prob, adj_label_dense)
                val_roc, val_ap = get_scores(val_edges, val_edges_false, rec_prob.cpu().numpy(), adj_orig)
                # ★ train ROC (train_edges 正边 + 采样等量非边, 诊断过拟合)
                try:
                    from sklearn.metrics import roc_auc_score as _troc
                    _tr_vp = rec_prob.cpu().numpy()
                    _tr_pos = _tr_vp[train_edges[:, 0], train_edges[:, 1]]
                    _af = adj_full_sp.toarray()
                    _nonedge = np.argwhere((_af == 0) & ~np.eye(N, dtype=bool))
                    _tr_rng = np.random.RandomState(42 + epoch)
                    _idx = _tr_rng.choice(len(_nonedge), size=len(_tr_pos), replace=False)
                    _tr_neg = _tr_vp[_nonedge[_idx, 0], _nonedge[_idx, 1]]
                    _tr_y = np.concatenate([np.ones(len(_tr_pos)), np.zeros(len(_tr_neg))])
                    _tr_s = np.concatenate([_tr_pos, _tr_neg])
                    train_roc = float(_troc(_tr_y, _tr_s))
                except Exception:
                    train_roc = float('nan')
                # 验证集曲线: 每 5 epoch 计算五项指标；Accuracy/F1 对齐 SpaGraphCCI 的 np.round。
                try:
                    from sklearn.metrics import (roc_auc_score as _roc, average_precision_score as _ap,
                                                 f1_score as _f1, accuracy_score as _acc,
                                                 precision_recall_curve as _pr_curve, auc as _auc)
                    _vp = rec_prob.cpu().numpy()
                    _pos_p = _vp[val_edges[:, 0], val_edges[:, 1]]
                    _neg_p = _vp[val_edges_false[:, 0], val_edges_false[:, 1]]
                    _y = np.concatenate([np.ones(len(_pos_p)), np.zeros(len(_neg_p))])
                    _p = np.concatenate([_pos_p, _neg_p])
                    _precision, _recall, _ = _pr_curve(_y, _p)
                    _pred = np.round(_p)
                    epoch_metrics.append([
                        epoch,
                        float(_roc(_y, _p)),
                        float(_acc(_y, _pred)),
                        float(_auc(_recall, _precision)),
                        float(_f1(_y, _pred)),
                        float(_ap(_y, _p)),
                    ])
                except Exception:
                    pass
                train_acc_history.append(train_acc.item() if torch.is_tensor(train_acc) else train_acc)

                if epoch % 50 == 0 and gates_val is not None:
                    if gates_val.shape[1] == 3:
                        e_mean = gates_val[:,0].mean().item()
                        i_mean = gates_val[:,1].mean().item()
                        lr_mean = gates_val[:,2].mean().item()
                        log(f"\n[门控诊断 Epoch {epoch}] 表达:{e_mean:.4f} 图像:{i_mean:.4f} LR:{lr_mean:.4f} "
                            f"熵:{gate_entropy_val:.4f}")
                    else:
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
                    if not skip_save:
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
                        f"TrainROC: {train_roc:.4f} | ValROC: {val_roc:.4f}{gate_info} | {time_module.time()-t0:.2f}s")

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
                cell_feature, adj_norm, image_matrix, GRN_norm, training=False, gate_temp=1.0,
                X_raw=X_raw_forward,
            )
            rec_prob_test = torch.sigmoid(rec_adj_swa).cpu().numpy()
            swa_roc, swa_ap = get_scores(test_edges, test_edges_false, rec_prob_test, adj_orig)
            log(f"  SWA Test ROC: {swa_roc:.4f}  AP: {swa_ap:.4f}")
            test_roc, test_ap = swa_roc, swa_ap
    elif not skip_save and os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        with torch.no_grad():
            result_test = model(
                cell_feature, adj_norm, image_matrix, GRN_norm, training=False, gate_temp=1.0,
                X_raw=X_raw_forward,
            )
            rec_adj_test = result_test[0]
            rec_prob_test = torch.sigmoid(rec_adj_test).cpu().numpy()
            test_roc, test_ap = get_scores(test_edges, test_edges_false, rec_prob_test, adj_orig)
        log(f"  Best-model Test ROC: {test_roc:.4f}  AP: {test_ap:.4f}")
    else:
        # skip_save or no checkpoint: use current model directly
        model.eval()
        with torch.no_grad():
            result_test = model(
                cell_feature, adj_norm, image_matrix, GRN_norm, training=False, gate_temp=1.0,
                X_raw=X_raw_forward,
            )
            rec_adj_test = result_test[0]
            rec_prob_test = torch.sigmoid(rec_adj_test).cpu().numpy()
            test_roc, test_ap = get_scores(test_edges, test_edges_false, rec_prob_test, adj_orig)

    # ============ 9. 计算指标 + 保存（Benchmark 标准格式） ============
    # 使用 benchmark.utils.compute_metrics 确保与基线完全一致
    from benchmark.utils import compute_metrics as bench_compute_metrics

    metrics = bench_compute_metrics(test_edges, test_edges_false, rec_prob_test,
                                    k_values=(10, 50, 100))

    selected_model = swa_model.module if use_swa and epoch >= swa_start_epoch else model
    sanity = {
        'sample': rel_path,
        'seed': seed,
        'model': ('custom-MLP' if gene_mlp_dims else ('Linear' if grn_linear else ('MLP' if grn_mlp else ('identity-GRN' if grn_adj_eye else 'bio-GRN')))),
        'gene_reduce_initial_parameter_l2_norm': gene_reduce_initial_norm,
        'gene_reduce_final_parameter_l2_norm': _parameter_l2_norm(model.gene_reduce),
        'gene_reduce_evaluation_parameter_l2_norm': _parameter_l2_norm(selected_model.gene_reduce),
        'gene_reduce_nonzero_gradient_seen': gene_reduce_nonzero_grad_seen,
        'gene_reduce_gradients_all_finite': gene_reduce_grad_finite,
        'gene_reduce_parameters_all_finite': gene_reduce_params_finite,
        'gene_reduce_max_preclip_gradient_l2_norm': gene_reduce_max_grad_norm,
        'nonfinite_loss_seen': nonfinite_loss_seen,
        'total_parameter_count': int(sum(parameter.numel() for parameter in model.parameters())),
        'trainable_parameter_count': int(sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )),
        'gene_reduce_parameter_count': int(sum(
            parameter.numel() for parameter in model.gene_reduce.parameters()
        )) if model.gene_reduce is not None else 0,
    }
    with open(os.path.join(result_dir, 'optimizer_sanity.json'), 'w', encoding='utf-8') as handle:
        json_mod.dump(sanity, handle, indent=2, ensure_ascii=False, allow_nan=False)

    # ★ GRN hook: 保存 gene_mean 基因嵌入供生物学验证 (--gran_only 时每 HVG 基因一个嵌入)
    try:
        if use_swa and epoch >= swa_start_epoch:
            gm = getattr(swa_model.module, 'gene_mean_out', None)
        else:
            gm = getattr(model, 'gene_mean_out', None)
        if gm is not None:
            gm_np = gm.detach().cpu().numpy()
            gm_genes = None
            if gene_names_orig and hvg_indices_grn is not None:
                if len(hvg_indices_grn) == gm_np.shape[0]:
                    gm_genes = np.array([gene_names_orig[i] for i in hvg_indices_grn])
            np.savez(os.path.join(result_dir, 'gene_mean.npz'),
                     gene_mean=gm_np, gene_names=gm_genes)
            log(f"  gene_mean 已保存: {gm_np.shape} → gene_mean.npz")
    except Exception as _e:
        log(f"  ⚠️ gene_mean 保存失败: {_e}")

    # Export the actual gene draw from the same final evaluation as predictions.
    # Do not call forward again: VGAE sampling is stochastic even in eval mode.
    try:
        _gene_logits = getattr(selected_model, 'gene_A_pred_out', None)
        if _gene_logits is not None and not (grn_mlp or grn_mlp_resln or grn_linear):
            _gene_payload = {
                'logits': _gene_logits.detach().cpu().numpy(),
                'gene_logstd': selected_model.gene_logstd_out.detach().cpu().numpy(),
                'same_evaluation_as_cell_predictions': np.array(True),
                'gene_recon_weight': np.array(gene_recon_weight),
                'gene_kl_weight': np.array(gene_kl_weight),
            }
            if gene_names_orig and hvg_indices_grn is not None:
                _gene_payload['gene_names'] = np.array([gene_names_orig[i] for i in hvg_indices_grn])
            np.savez_compressed(os.path.join(result_dir, 'gene_reconstruction.npz'), **_gene_payload)
            log(f"  gene_reconstruction 已保存: {tuple(_gene_logits.shape)} → gene_reconstruction.npz")
    except Exception as _e:
        log(f"  ⚠️ gene_reconstruction 保存失败: {_e}")

    # ★ hook: 保存注意力权重 alpha + 预测表达 count_recon (供下游基因归因/逐基因表达分析)
    try:
        _src = swa_model.module if (use_swa and epoch >= swa_start_epoch) else model
        _al = getattr(_src, 'attn_alpha_out', None)
        if _al is not None:
            _save = {'alpha': _al.detach().cpu().numpy()}
            if gene_names_orig and hvg_indices_grn is not None and len(hvg_indices_grn) == _al.shape[1]:
                _save['gene_names'] = np.array([gene_names_orig[i] for i in hvg_indices_grn])
            np.savez(os.path.join(result_dir, 'attn_weights.npz'), **_save)
            log(f"  attn_weights 已保存: {tuple(_al.shape)} → attn_weights.npz")
        _ce = getattr(_src, 'count_out', None)
        if _ce is not None:
            np.savez(os.path.join(result_dir, 'expr_recon.npz'),
                     count_recon=_ce.detach().cpu().numpy())
            log(f"  expr_recon 已保存: {tuple(_ce.shape)} → expr_recon.npz")
    except Exception as _e:
        log(f"  ⚠️ attn_weights/expr_recon 保存失败: {_e}")

    timer_end = time_module.time()
    elapsed = timer_end - timer_start

    # 验证集曲线 CSV (五项指标；Accuracy/F1 对预测概率使用 np.round)。
    if epoch_metrics:
        try:
            with open(os.path.join(result_dir, 'epoch_metrics.csv'), 'w', encoding='utf-8') as f:
                f.write('epoch,auroc,accuracy,auprc,f1,ap\n')
                for row in epoch_metrics:
                    f.write(','.join(f'{v:.6f}' for v in row) + '\n')
        except Exception:
            pass

    predictions = {
        'adj_pred': rec_prob_test,
        'test_edges_pos': test_edges,
        'test_edges_neg': test_edges_false,
    }

    runtime = {
        'wall_clock_seconds': round(elapsed, 1),
        'method_version': 'spacomnet-v8',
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
        f.write(f"融合: {actual_ablation_fusion} | 下限: {ABLATION_LOWER} | 退火: {ABLATION_ANNEAL}\n")
        if few_shot:
            f.write("训练负采样: 1:50 (few-shot)\n")
        elif scc_protocol:
            f.write(f"训练负采样: 1:1 (scc_protocol{' + focal γ=2' if scc_focal else ' BCE'})\n")
        else:
            f.write(f"训练负采样: 全矩阵 focal (1:{imbalance_ratio:.1f}, γ={adaptive_gamma})\n")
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


# ==================== 入口 ====================
if __name__ == '__main__':
    import argparse
    _parser = argparse.ArgumentParser(description='SpaComNet v8 训练脚本')
    _parser.add_argument('--benchmark_split', type=str, default=None,
                         help='Benchmark split 目录 (如 benchmark_splits_v3/GSE158704/GSM4797916_A1_v2_strat)')
    _parser.add_argument('--result_dir', type=str, default=None,
                         help='结果输出目录 (配合 --benchmark_split 使用)')
    _parser.add_argument('--device', type=str, default='cuda:0')
    _parser.add_argument('--seed', type=int, default=42)
    _parser.add_argument('--few_shot', action='store_true')
    _parser.add_argument('--scc_protocol', action='store_true',
                         help='(已默认开启, 保留兼容) 1:1 随机负边采样')
    _parser.add_argument('--no_scc_protocol', action='store_true',
                         help='★ 关闭 1:1 负采样, 退回全矩阵 focal BCE (旧默认)')
    _parser.add_argument('--scc_focal', action='store_true',
                         help='★ 1:1 负采样下用 focal BCE (gamma=2) 替代普通 BCE')
    _parser.add_argument('--spatial_msg', action='store_true')
    _parser.add_argument('--edge_dropout', type=float, default=0.0)
    _parser.add_argument('--concat_fusion', action='store_true',
                         help='★ 消融: 用简单 concat 融合替代门控融合 (A2)')
    _parser.add_argument('--contrastive_weight', type=float, default=0.0075)
    _parser.add_argument('--image_only', action='store_true',
                         help='★ 消融: 仅图像 (融合+GRN+残差均无表达)')
    _parser.add_argument('--image_only_fusion', action='store_true',
                         help='★ 消融: 仅融合层用图像 (GRN 分支与表达残差保留)')
    _parser.add_argument('--expression_only', action='store_true',
                         help='★ 仅使用表达模态 (MERFISH 等无 H&E 平台)')
    _parser.add_argument('--gran_hybrid', action='store_true',
                         help='★ 杂交 GRN: 共表达 + 原设计 GRAN 生物学边 (TF-TG 转录调控 + L-R 配体受体)')
    _parser.add_argument('--gran_only', action='store_true',
                         help='(已默认开启, 保留兼容) 纯 GRAN 生物学边 (TF-TG + L-R) 作为 GRN')
    _parser.add_argument('--no_gran_only', action='store_true',
                         help='★ 关闭生物边 GRAN, 退回恒等基因图 eye(G) (旧默认, 基因间无聚合)')
    _parser.add_argument('--grn_shuffle_edges', action='store_true',
                         help='★ 消融: GRN 度数保持边交换 (Maslov-Sneppen null, 破坏边 identity 保度数)')
    _parser.add_argument('--grn_coexpr', action='store_true',
                         help='★ 消融: GRN 用共表达图 (Pearson top-10) 替代生物边')
    _parser.add_argument('--grn_drop_edges', type=float, default=0.0,
                         help='★ 消融: 随机删除 GRN 边比例 (如 0.1=删10%%)')
    _parser.add_argument('--grn_mask_nodes', type=float, default=0.0,
                         help='★ 消融: 随机删除基因节点比例, 仅置零 GRAN 行/列 (如 0.1=删10%%基因)')
    _parser.add_argument('--grn_mask_nodes_full', type=float, default=0.0,
                         help='★ 消融: 随机删除基因节点比例, 置零 GRAN 行/列 + gene_feat (如 0.1)')
    _parser.add_argument('--grn_species', type=str, default='human', choices=['human', 'mouse'],
                         help='★ GRN 数据库物种: human=Curate+human_lr_pair, mouse=mouse_TF_Target_clean+mouse_lr_pair')
    _parser.add_argument('--hvg_top_k', type=int, default=0)
    _parser.add_argument('--no_pca', action='store_true',
                         help='★ 去 PCA: 原始特征(表达33538/图像100352)直进逐模态 MLP 编码器 Linear_Encoder')
    _parser.add_argument('--pca_dim', type=int, default=512,
                         help='PCA 降维维度 (默认 512)')
    _parser.add_argument('--no_mlp_encoders', action='store_true',
                         help='★ 消融: 不用 MLP 编码器 (PCA 直通 Identity); 默认用 MLP 编码器')
    _parser.add_argument('--use_mlp_encoders', action='store_true',
                         help='(已默认开启, 保留兼容)')
    _parser.add_argument('--encoder_layers', type=int, default=2, choices=[2, 3],
                         help='★ 编码器层数: 2=默认(2层无BN, 复刻 E:\\SpaComNet) / 3=3层+BN')
    _parser.add_argument('--spatial_k', type=int, default=5)
    _parser.add_argument('--decoder_type', type=str, default='vgae',
                         choices=['3c', 'dot', 'cos', 'cos_prod', 'cos_sum', 'vgae'],
                         help='无向解码器类型: 3c(cos+sum+prod) / dot(内积) / cos / cos_prod / cos_sum / vgae(默认, 用VGAE自带内积解码器)')
    _parser.add_argument('--gcn_layers', type=int, default=2,
                         help='Cell_Encoder VGAE 的 GCN 层数 (1=单层, 2=双层默认)')
    _parser.add_argument('--num_epoch', type=int, default=0,
                         help='Override NUM_EPOCH (default 0 = use 300)')
    _parser.add_argument('--no_msg_graph', action='store_true',
                         help='★ 消融: 无消息传递图 (恒等图, GCN 退化为逐节点变换)')
    _parser.add_argument('--use_gene_reduce', action='store_true',
                         help='★ 消融: 打开 gene_reduce 压缩 (默认关闭)')
    _parser.add_argument('--no_gene_reduce', action='store_true',
                         help='(已默认关闭, 保留兼容)')
    _parser.add_argument('--grn_adj_zeros', action='store_true',
                         help='★ 消融: GRN 邻接换成全0矩阵 (基因间零聚合, 仅残差支路)')
    _parser.add_argument('--grn_adj_eye', action='store_true',
                         help='★ 消融: GRN 邻接换成单位阵 (基因只有自环)')
    _parser.add_argument('--grn_mlp', action='store_true',
                         help='★ 消融: GRN VGAE 换成逐基因 MLP (表达→基因嵌入, 无基因间交互)')
    _parser.add_argument('--grn_mlp_resln', action='store_true',
                         help='★ 消融: 逐基因 MLP+残差+LayerNorm (镜像 adj=I 的 GCN 结构, 归因残差+LN)')
    _parser.add_argument('--grn_linear', action='store_true',
                         help='★ 消融: 逐基因线性投影 (N→latent, 无隐藏层无激活) 替代 GRN VGAE')
    _parser.add_argument('--gene_mlp_dims', type=str, default=None,
                         help='★ 消融: 自定义逐基因编码器维度 (逗号分隔, 如 512,256,128; 单值=纯线性)。'
                              '输入固定 N(细胞数), 层间 ReLU; 末维≠latent 时自动补投影到 latent')
    _parser.add_argument('--train_gene_reduce', action='store_true',
                         help='★ 消融: gene_reduce 进 optimizer (默认冻结为随机投影)')
    _parser.add_argument('--freeze_grn_encoder', action='store_true',
                         help='★ 消融: 冻结 GRN_Encoder 为随机初始化 (GRN 模块消融对照, 不进 optimizer)')
    _parser.add_argument('--spatial_excl_label', action='store_true',
                         help='★ 消融: 空间图剔除全部标签边 (零标签边的纯空间上下文)')
    _parser.add_argument('--spatial_excl_k', type=int, default=10,
                         help='spatial_excl_label 的空间 k (default 10, 剔除 5-NN 标签边后剩 6-10 近邻)')
    _parser.add_argument('--drop_msg_edges', type=float, default=0.0,
                         help='★ 消融: 随机删除 adj_train 消息图该比例(0-1)的边, 标签不变')
    _parser.add_argument('--drop_train_edges', type=float, default=0.0,
                         help='★ 稳定性①: 随机删除训练边该比例(0-1), 标签+消息图一致删除')
    _parser.add_argument('--false_graph_edges', type=float, default=0.0,
                         help='★ 稳定性②: 随机注入假边到消息图该比例(0-1), 标签保持 0 (图污染)')
    _parser.add_argument('--gene_recon_weight', type=float, default=1.0,
                         help='★ 基因-基因重建损失权重 (GRN VGAE 的 A_pred 对 binary GRAN 做 BCE, 默认 1.0)')
    _parser.add_argument('--gene_kl_weight', type=float, default=1.0,
                         help='★ 基因分支 VGAE KL 权重 (默认 1.0=开, 最终模型包含基因 KL; 0=关)')
    _parser.add_argument('--expr_recon_target', type=str, default='log_hvg', choices=['pca', 'log_hvg'],
                         help='★ 表达重建目标: log_hvg=归一化log的HVG表达(默认,逐基因可解释性); pca=表达PCA')
    _parser.add_argument('--decoder_norm', type=str, default='prod', choices=['none', 'sum', 'prod'],
                         help='★ vgae 解码器范数项: prod=范数积(默认,保留长度/度信息); sum=范数和; none=不加')
    _parser.add_argument('--noise_scale', type=float, default=0.1,
                         help='★ VGAE 重参数化噪声尺度 (默认 0.1; 标准 VGAE=1.0)')
    _parser.add_argument('--no_spatial_loss', action='store_true',
                         help='(已默认关闭, 保留兼容) 空间连续性损失')
    _parser.add_argument('--use_spatial_loss', action='store_true',
                         help='★ 打开空间连续性损失 (默认关闭)')
    _parser.add_argument('--no_hard_mining', action='store_true',
                         help='(已默认关闭, 保留兼容) 硬负挖掘损失')
    _parser.add_argument('--use_hard_mining', action='store_true',
                         help='★ 打开硬负挖掘损失 (默认关闭)')
    _parser.add_argument('--expr_recon_weight', type=float, default=None,
                         help='★ 消融: 表达重建损失权重覆写 (默认 None=读 model/args.py 的 0.1)')
    _args = _parser.parse_args()

    if not _args.benchmark_split:
        _parser.error("必须指定 --benchmark_split (如 benchmark_splits_v3/GSE158704/GSM4797916_A1_v2_strat)")
    if not _args.result_dir:
        _args.result_dir = os.path.join(ROOT, 'outputs', 'models', os.path.basename(_args.benchmark_split))
        os.makedirs(_args.result_dir, exist_ok=True)

    train_benchmark_mode(_args.benchmark_split, _args.result_dir, _args.device,
                         seed=_args.seed,
                         few_shot=_args.few_shot, scc_protocol=not _args.no_scc_protocol,
                         scc_focal=_args.scc_focal,
                         spatial_msg=_args.spatial_msg,
                         edge_dropout=_args.edge_dropout,
                         contrastive_weight=_args.contrastive_weight,
                         image_only=_args.image_only,
                         image_only_fusion=_args.image_only_fusion,
                         expression_only=_args.expression_only,
                         concat_fusion=_args.concat_fusion,
                         spatial_k=_args.spatial_k,
                         hvg_top_k=_args.hvg_top_k,
                         no_pca=_args.no_pca,
                         gran_hybrid=_args.gran_hybrid,
                         gran_only=not _args.no_gran_only,
                         num_epoch=_args.num_epoch,
                         decoder_type=_args.decoder_type,
                         gcn_layers=_args.gcn_layers,
                         no_msg_graph=_args.no_msg_graph,
                         no_gene_reduce=not _args.use_gene_reduce,
                         pca_dim=_args.pca_dim,
                         use_mlp_encoders=not _args.no_mlp_encoders,
                         encoder_layers=_args.encoder_layers,
                         grn_adj_zeros=_args.grn_adj_zeros,
                         grn_adj_eye=_args.grn_adj_eye,
                         grn_mlp=_args.grn_mlp,
                         grn_mlp_resln=_args.grn_mlp_resln,
                         grn_linear=_args.grn_linear,
                         gene_mlp_dims=([int(x.strip()) for x in _args.gene_mlp_dims.split(',')]
                                        if _args.gene_mlp_dims else None),
                         train_gene_reduce=_args.train_gene_reduce,
                         freeze_grn_encoder=_args.freeze_grn_encoder,
                         grn_shuffle_edges=_args.grn_shuffle_edges,
                         grn_coexpr=_args.grn_coexpr,
                         grn_drop_edges=_args.grn_drop_edges,
                         grn_mask_nodes=_args.grn_mask_nodes,
                         grn_mask_nodes_full=_args.grn_mask_nodes_full,
                         grn_species=_args.grn_species,
                         spatial_excl_label=_args.spatial_excl_label,
                         spatial_excl_k=_args.spatial_excl_k,
                         drop_msg_edges=_args.drop_msg_edges,
                         drop_train_edges=_args.drop_train_edges,
                         false_graph_edges=_args.false_graph_edges,
                         no_spatial_loss=not _args.use_spatial_loss,
                         no_hard_mining=not _args.use_hard_mining,
                         expr_recon_weight_cli=_args.expr_recon_weight,
                         gene_recon_weight=_args.gene_recon_weight,
                         gene_kl_weight=_args.gene_kl_weight,
                         noise_scale=_args.noise_scale,
                         expr_recon_target=_args.expr_recon_target,
                         decoder_norm=_args.decoder_norm)
