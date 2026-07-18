"""
prepare_directed_cci.py — 从 Ligand-Receptor 数据库生成有向 CCI 邻接矩阵
======================================================================
将基于空间近邻的无向 ground truth 替换为基于 L-R 配对的有向通讯矩阵。

有向 CCI 定义: A→B 的通讯强度 = Σ (ligand_expr[A] × receptor_expr[B])
对于每对 L-R，ligand 表达于发送细胞，receptor 表达于接收细胞 → 天然不对称。

用法:
    python benchmark/prepare_directed_cci.py                  # 处理所有样本
    python benchmark/prepare_directed_cci.py --sample GSM4797916_A1  # 单个样本
    python benchmark/prepare_directed_cci.py --top-k 500      # 只用 top-500 LR pairs
    python benchmark/prepare_directed_cci.py --threshold 0.5  # 二值化阈值 (分位数)
"""
import os
import sys
import io
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from benchmark.config import SPLITS_DIR


def load_lr_database(species='auto', sample_dir=None):
    """
    加载 L-R 数据库。

    对于 MERFISH 数据（human gene symbols→human），对于 Visium（human→human）。
    也支持 mouse gene symbols 的样本。
    """
    lr_dir = os.path.join(ROOT, 'Dataset', 'L_R_file')

    # 尝试自动检测物种
    if species == 'auto' and sample_dir is not None:
        feat_path = os.path.join(sample_dir, 'features.npz')
        if os.path.exists(feat_path):
            feat = np.load(feat_path, allow_pickle=True)
            gene_names = feat['gene_names']
            # Check if mouse gene symbols exist (lowercase first letter)
            mouse_markers = ['Wnt3', 'Fzd6', 'Egfr', 'Lrp5', 'Gapdh']
            human_markers = ['SEMA3F', 'PLXNA3', 'CX3CL1', 'EGFR', 'GAPDH']
            mouse_count = sum(1 for g in mouse_markers if g in gene_names)
            human_count = sum(1 for g in human_markers if g in gene_names)
            species = 'mouse' if mouse_count > human_count else 'human'
            print(f"  自动检测物种: {species} (mouse={mouse_count}, human={human_count})")

    lr_path = os.path.join(lr_dir, f'{species}_lr_pair.txt')
    if not os.path.exists(lr_path):
        # Fallback to human
        lr_path = os.path.join(lr_dir, 'human_lr_pair.txt')
        print(f"  使用 human L-R 数据库 (fallback)")

    lr_df = pd.read_csv(lr_path, sep='\t')
    print(f"  加载 L-R 数据库: {len(lr_df)} 对 ({species})")
    return lr_df


def filter_valid_pairs(lr_df, gene_names):
    """过滤出在当前数据集中有表达的 L-R 对。"""
    gene_set = set(gene_names)
    valid = []
    for _, row in lr_df.iterrows():
        lig = row['ligand_gene_symbol']
        rec = row['receptor_gene_symbol']
        if lig in gene_set and rec in gene_set:
            valid.append((lig, rec))
    print(f"  有效 L-R 对: {len(valid)}/{len(lr_df)} "
          f"({len(valid)/len(lr_df)*100:.1f}%)")
    return valid


def compute_directed_cci(expression, gene_names, lr_pairs, top_k=None,
                         normalize=True, log_transform=True):
    """
    从表达矩阵和 L-R 对计算有向 CCI 矩阵。

    Args:
        expression: [N, G] 基因表达矩阵
        gene_names: [G] 基因名列表
        lr_pairs: [(ligand, receptor), ...]
        top_k: 只用 top-k 高表达的 L-R 对 (None=全部使用)
        normalize: 是否归一化到 [0,1]
        log_transform: 是否对表达值做 log1p 变换

    Returns:
        adj_directed: [N, N] 有向邻接矩阵 (float32)
        stats: dict with summary statistics
    """
    N, G = expression.shape
    gene_index = {g: i for i, g in enumerate(gene_names)}

    # Log transform
    if log_transform:
        expr = np.log1p(expression.astype(np.float64))
    else:
        expr = expression.astype(np.float64)

    # Filter to top-k by mean expression if requested
    if top_k is not None and len(lr_pairs) > top_k:
        pair_scores = []
        for lig, rec in lr_pairs:
            li = gene_index.get(lig)
            ri = gene_index.get(rec)
            if li is not None and ri is not None:
                score = expr[:, li].mean() * expr[:, ri].mean()
                pair_scores.append((score, (lig, rec)))
        pair_scores.sort(reverse=True)
        lr_pairs = [p for _, p in pair_scores[:top_k]]
        print(f"  使用 top-{top_k} L-R 对")

    # Compute directed CCI matrix
    # adj[i,j] = Σ_lr ligand_expr[i] × receptor_expr[j]
    adj = np.zeros((N, N), dtype=np.float64)

    n_pairs = 0
    for lig, rec in lr_pairs:
        li = gene_index.get(lig)
        ri = gene_index.get(rec)
        if li is not None and ri is not None:
            # Outer product: ligand[i] × receptor[j] for all i,j
            lig_vec = expr[:, li]  # [N]
            rec_vec = expr[:, ri]  # [N]
            adj += np.outer(lig_vec, rec_vec)
            n_pairs += 1

    print(f"  使用 {n_pairs} 对 L-R 计算有向邻接矩阵")

    # Statistics before normalization
    adj_flat = adj.flatten()
    nonzero_frac = (adj_flat > 0).mean()

    # Normalize
    if normalize:
        adj_max = adj.max()
        if adj_max > 0:
            adj = adj / adj_max

    adj = adj.astype(np.float32)

    # Asymmetry check
    asym = np.abs(adj - adj.T).mean()

    stats = {
        'n_lr_pairs': n_pairs,
        'nonzero_fraction': nonzero_frac,
        'mean_value': float(adj.mean()),
        'max_value': float(adj.max()),
        'asymmetry': float(asym),
        'is_symmetric': bool(asym < 1e-6),
    }

    return adj, stats


def split_lr_pairs(lr_pairs, test_ratio=0.15, seed=42):
    """
    将 L-R 对拆分为 train/test，确保测试边来自未见过的 L-R 相互作用。
    这是修复 XGBoost 数据泄露的关键：模型必须从已知 L-R 对泛化到未知 L-R 对。

    Args:
        lr_pairs: [(ligand, receptor), ...]
        test_ratio: 测试集 L-R 对比例 (default 0.15)
        seed: 固定随机种子

    Returns:
        train_lr: [(ligand, receptor), ...] for training
        test_lr: [(ligand, receptor), ...] for testing
    """
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(lr_pairs))
    n_test = max(int(len(lr_pairs) * test_ratio), 1)
    test_set = set(indices[:n_test])
    train_lr = [lr_pairs[i] for i in range(len(lr_pairs)) if i not in test_set]
    test_lr = [lr_pairs[i] for i in range(len(lr_pairs)) if i in test_set]
    lig_set_train = set(l for l, r in train_lr)
    rec_set_train = set(r for l, r in train_lr)
    lig_set_test = set(l for l, r in test_lr)
    rec_set_test = set(r for l, r in test_lr)
    print(f"  L-R 对拆分: train={len(train_lr)}, test={len(test_lr)} "
          f"(test_ratio={test_ratio})")
    print(f"  Train 独有配体: {len(lig_set_train - lig_set_test)}, "
          f"受体: {len(rec_set_train - rec_set_test)}")
    print(f"  Test  独有配体: {len(lig_set_test - lig_set_train)}, "
          f"受体: {len(rec_set_test - rec_set_train)}")
    return train_lr, test_lr


def binarize_adjacency(adj, threshold='auto', strategy='quantile', target_density=0.10):
    """
    将连续有向 CCI 矩阵二值化。

    Args:
        adj: [N, N] float adjacency
        threshold: 'auto' (target ~10% density), float quantile (e.g., 0.9), or 'density'
        strategy: 'quantile' or 'density' (target exact density)
        target_density: target edge density (default 0.10 = 10%)

    Returns:
        adj_binary: [N, N] int (0/1)
    """
    N = adj.shape[0]
    adj_flat = adj[adj > 0]  # 只看非零值

    if len(adj_flat) == 0:
        return np.zeros_like(adj, dtype=np.int32)

    if strategy == 'density':
        # 直接按目标密度取 top-k 值
        target_edges = int(N * (N - 1) * target_density)
        if target_edges >= len(adj_flat):
            # 值不够 → 全部保留
            adj_binary = (adj > 0).astype(np.int32)
            thresh_val = 0.0
        else:
            thresh_val = np.partition(adj_flat, -target_edges)[-target_edges]
            adj_binary = (adj >= thresh_val).astype(np.int32)
        actual_density = adj_binary.mean()
        print(f"  二值化: 目标密度={target_density*100:.0f}%, 实际={actual_density*100:.1f}%, "
              f"阈值={thresh_val:.6f}")
    elif threshold == 'auto':
        # 使用 90 分位数 → 约 10% 密度（旧行为，向后兼容）
        threshold = 0.90
        thresh_val = np.quantile(adj_flat, threshold)
        adj_binary = (adj >= thresh_val).astype(np.int32)
        density = adj_binary.mean()
        print(f"  二值化: 阈值={threshold} (分位数), 实际值={thresh_val:.6f}")
        print(f"  密度: {density*100:.1f}%")
    else:
        thresh_val = np.quantile(adj_flat, threshold)
        adj_binary = (adj >= thresh_val).astype(np.int32)
        density = adj_binary.mean()
        print(f"  二值化: 阈值={threshold} (分位数), 实际值={thresh_val:.6f}")
        print(f"  密度: {density*100:.1f}%")

    asym = (adj_binary != adj_binary.T).mean()
    print(f"  不对称度: {asym*100:.1f}%")

    return adj_binary


def process_sample(sample_dir, lr_df, args):
    """
    处理单个样本。

    关键修复: 拆分 L-R 对为 train/test，生成两个独立邻接矩阵。
    - adj_train: 仅来自 train-LR 对（用于训练边）
    - adj_test: 仅来自 test-LR 对（用于测试边，排除与 train 重叠的部分）
    - adj_full: 来自所有 L-R 对（用于负采样和全局参考）

    这确保模型必须从已知 L-R 相互作用泛化到未知的 L-R 相互作用，
    而非简单学习「表达→标签」的循环映射。
    """
    feat_path = os.path.join(sample_dir, 'features.npz')
    if not os.path.exists(feat_path):
        print(f"  features.npz 不存在: {feat_path}")
        return None

    feat = np.load(feat_path, allow_pickle=True)
    expression = feat['expression']
    gene_names = feat['gene_names']
    N = expression.shape[0]
    print(f"  样本: {os.path.basename(sample_dir)}, N={N}, G={len(gene_names)}")

    # Filter valid L-R pairs
    lr_pairs = filter_valid_pairs(lr_df, gene_names)
    if len(lr_pairs) == 0:
        print(f"  没有有效的 L-R 对！")
        return None

    # ── 🔴 关键修复: 拆分 L-R 对 ──
    train_lr_pairs, test_lr_pairs = split_lr_pairs(
        lr_pairs, test_ratio=args.test_ratio, seed=args.lr_seed)

    threshold_val = float(args.threshold) if args.threshold != 'auto' else 'auto'
    common_kwargs = dict(
        top_k=args.top_k, normalize=True, log_transform=not args.no_log
    )

    # 1) Adjacency from ALL L-R pairs (full reference)
    print(f"\n  [1/3] 全量 L-R 邻接矩阵 ({len(lr_pairs)} 对)...")
    adj_all, stats_all = compute_directed_cci(
        expression, gene_names, lr_pairs, **common_kwargs)
    adj_full_binary = binarize_adjacency(adj_all, threshold=threshold_val,
                                          strategy=args.strategy,
                                          target_density=args.target_density)
    print(f"    density={adj_full_binary.mean()*100:.1f}%, "
          f"asym={(adj_full_binary != adj_full_binary.T).mean()*100:.1f}%")

    # 2) Adjacency from TRAIN L-R pairs only
    print(f"\n  [2/3] 训练 L-R 邻接矩阵 ({len(train_lr_pairs)} 对)...")
    adj_train_raw, stats_train = compute_directed_cci(
        expression, gene_names, train_lr_pairs, **common_kwargs)
    adj_train_binary = binarize_adjacency(adj_train_raw, threshold=threshold_val,
                                           strategy=args.strategy,
                                           target_density=args.target_density)
    n_train_edges = int(adj_train_binary.sum())
    print(f"    edges={n_train_edges}, density={adj_train_binary.mean()*100:.1f}%")

    # 3) Adjacency from TEST L-R pairs only
    print(f"\n  [3/3] 测试 L-R 邻接矩阵 ({len(test_lr_pairs)} 对)...")
    adj_test_raw, stats_test = compute_directed_cci(
        expression, gene_names, test_lr_pairs, **common_kwargs)
    adj_test_binary = binarize_adjacency(adj_test_raw, threshold=threshold_val,
                                          strategy=args.strategy,
                                          target_density=args.target_density)
    n_test_edges = int(adj_test_binary.sum())
    print(f"    edges={n_test_edges}, density={adj_test_binary.mean()*100:.1f}%")

    # ── 分析 train/test 重叠 ──
    train_test_overlap = int((adj_train_binary * adj_test_binary).sum())
    print(f"\n  Train ∩ Test 重叠: {train_test_overlap} 边 "
          f"({train_test_overlap/max(n_test_edges,1)*100:.1f}% of test)")
    print(f"  这些重叠边必须从测试集中排除")

    # ── 保存 ──
    # Full adjacency (for negative sampling)
    sp.save_npz(os.path.join(sample_dir, 'adjacency_directed.npz'),
                sp.csr_matrix(adj_full_binary))
    # Train adjacency (for training edges)
    sp.save_npz(os.path.join(sample_dir, 'adjacency_train_lr.npz'),
                sp.csr_matrix(adj_train_binary))
    # Test adjacency (for test edges — only from test-LR pairs)
    sp.save_npz(os.path.join(sample_dir, 'adjacency_test_lr.npz'),
                sp.csr_matrix(adj_test_binary))

    # Save L-R pair lists
    pd.DataFrame({'lr_pair': [f'{l}_{r}' for l, r in lr_pairs]}).to_csv(
        os.path.join(sample_dir, 'lr_pairs.csv'), index=False)
    pd.DataFrame({'lr_pair': [f'{l}_{r}' for l, r in train_lr_pairs]}).to_csv(
        os.path.join(sample_dir, 'lr_pairs_train.csv'), index=False)
    pd.DataFrame({'lr_pair': [f'{l}_{r}' for l, r in test_lr_pairs]}).to_csv(
        os.path.join(sample_dir, 'lr_pairs_test.csv'), index=False)

    stats = {
        'n_cells': N,
        'n_genes': len(gene_names),
        'n_lr_pairs_total': len(lr_pairs),
        'n_lr_pairs_train': len(train_lr_pairs),
        'n_lr_pairs_test': len(test_lr_pairs),
        'n_edges_full': int(adj_full_binary.sum()),
        'n_edges_train_lr': n_train_edges,
        'n_edges_test_lr': n_test_edges,
        'train_test_overlap': train_test_overlap,
        'density_full': float(adj_full_binary.mean()),
        'density_train': float(adj_train_binary.mean()),
        'density_test': float(adj_test_binary.mean()),
        'asymmetry': float((adj_full_binary != adj_full_binary.T).mean()),
    }

    print(f"\n  ✅ 完成: train={n_train_edges}边, test={n_test_edges}边, "
          f"重叠={train_test_overlap}")
    return adj_train_binary, adj_test_binary, adj_full_binary, stats


def main():
    parser = argparse.ArgumentParser(
        description='Generate Directed CCI Adjacency from Ligand-Receptor Pairs\n'
                    '🔴 关键修复: L-R 对拆分 → 测试边来自未见过的 L-R 对')
    parser.add_argument('--species', type=str, default='auto',
                        help='Species: auto, human, mouse')
    parser.add_argument('--sample', type=str, default=None,
                        help='Single sample name (e.g., GSM4797916_A1)')
    parser.add_argument('--top-k', type=int, default=None,
                        help='Use top-k LR pairs by expression (default: all)')
    parser.add_argument('--threshold', type=str, default='auto',
                        help='Binarization threshold: auto (90th percentile) or float')
    parser.add_argument('--strategy', type=str, default='density',
                        choices=['quantile', 'absolute', 'density'],
                        help='二值化策略: density=固定密度, quantile=分位数, absolute=绝对值')
    parser.add_argument('--target-density', type=float, default=0.10,
                        help='目标边密度 (配合 --strategy density, 默认 0.10)')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                        help='L-R 对测试比例 (默认 0.15 = 15%% L-R 对用于测试)')
    parser.add_argument('--lr-seed', type=int, default=42,
                        help='L-R 对拆分的随机种子 (默认 42)')
    parser.add_argument('--no-log', action='store_true',
                        help='Skip log1p transform on expression')
    parser.add_argument('--dry-run', action='store_true',
                        help='Only show what would be done')
    args = parser.parse_args()

    # Discover samples
    samples = {}
    for ds in sorted(os.listdir(SPLITS_DIR)):
        ds_dir = os.path.join(SPLITS_DIR, ds)
        if not os.path.isdir(ds_dir) or ds.startswith('_'):
            continue
        for sample in sorted(os.listdir(ds_dir)):
            if '_few_' in sample or '_cross_' in sample:
                continue
            sample_dir = os.path.join(ds_dir, sample)
            if os.path.exists(os.path.join(sample_dir, 'features.npz')):
                samples[sample] = (ds, sample_dir)

    target = [args.sample] if args.sample else list(samples.keys())
    valid = [(s, samples[s]) for s in target if s in samples]

    if not valid:
        print(f"Available: {list(samples.keys())}")
        return

    # Load L-R database
    first_dir = valid[0][1][1]
    lr_df = load_lr_database(species=args.species, sample_dir=first_dir)

    print(f"\n{'='*60}")
    print(f"Generating Directed CCI Adjacency (L-R Split Mode)")
    print(f"  Samples: {[s for s, _ in valid]}")
    print(f"  Top-K: {args.top_k or 'all'}")
    print(f"  Threshold: {args.threshold}")
    print(f"  🔴 L-R split: test_ratio={args.test_ratio}, seed={args.lr_seed}")
    print(f"{'='*60}\n")

    if args.dry_run:
        print("[DRY RUN] — would process these samples")
        return

    all_stats = {}
    for sample_name, (ds_name, sample_dir) in valid:
        print(f"\n--- {sample_name} ({ds_name}) ---")
        result = process_sample(sample_dir, lr_df, args)
        if result:
            adj_train, adj_test, adj_full, stats = result
            all_stats[sample_name] = stats

    # Summary
    print(f"\n{'='*60}")
    print("Summary: Directed CCI Adjacency (L-R Split)")
    print(f"{'='*60}")
    print(f"{'Sample':<22} {'LR total':>8} {'LR train':>8} {'LR test':>8} "
          f"{'Edges train':>10} {'Edges test':>10} {'Overlap':>8} {'Asym':>6}")
    print("-" * 85)
    for s, st in sorted(all_stats.items()):
        print(f"{s:<22} {st['n_lr_pairs_total']:>8} {st['n_lr_pairs_train']:>8} "
              f"{st['n_lr_pairs_test']:>8} {st['n_edges_train_lr']:>10} "
              f"{st['n_edges_test_lr']:>10} {st['train_test_overlap']:>8} "
              f"{st['asymmetry']*100:>5.1f}%")
    print(f"\nOutput: adjacency_directed.npz / adjacency_train_lr.npz / adjacency_test_lr.npz")


if __name__ == '__main__':
    main()
