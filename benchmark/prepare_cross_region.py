"""
prepare_cross_region.py — 跨区域泛化数据准备
===============================================
按空间 X 坐标将细胞分成左右两半，训练边来自左半，测试边来自右半。
使用空间 k-NN 图做消息传递（不泄露 CCI 边信息）。

输出格式:
    benchmark_splits/<dataset>/<sample>_cross_region/
    ├── split.npz       # 训练/测试边 + 空间图
    └── features.npz    # 复制的特征文件

用法:
    python benchmark/prepare_cross_region.py
    python benchmark/prepare_cross_region.py --k 10 --val-ratio 0.15
"""
import os
import sys
import io
import argparse
import numpy as np
import scipy.sparse as sp
import shutil
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from sklearn.neighbors import NearestNeighbors
from benchmark.config import SPLITS_DIR
from benchmark.utils import load_split, load_features


def build_spatial_knn_graph(coords, k=10):
    """
    从空间坐标构建 k-NN 对称图（作为消息传递图，不含 CCI 边泄露）。

    Args:
        coords: [N, 2] 空间坐标
        k: 邻居数

    Returns:
        scipy.sparse.csr_matrix: 对称归一化的邻接矩阵
    """
    N = coords.shape[0]
    nn = NearestNeighbors(n_neighbors=min(k + 1, N), metric='euclidean')
    nn.fit(coords)
    distances, indices = nn.kneighbors(coords)

    # 构建对称邻接
    rows, cols, data = [], [], []
    for i in range(N):
        for j_idx in range(1, len(indices[i])):  # 跳过自己
            j = indices[i][j_idx]
            w = np.exp(-distances[i][j_idx] ** 2 / (2 * np.median(distances[:, 1:]) ** 2))
            rows.extend([i, j])
            cols.extend([j, i])
            data.extend([w, w])

    adj = sp.csr_matrix((data, (rows, cols)), shape=(N, N))
    adj.setdiag(0)
    adj.eliminate_zeros()

    # Symmetric normalized Laplacian
    deg = np.array(adj.sum(axis=1)).flatten() + 1e-8
    deg_inv_sqrt = sp.diags(1.0 / np.sqrt(deg))
    adj_norm = deg_inv_sqrt @ adj @ deg_inv_sqrt
    # Add self-loops
    adj_norm = adj_norm + sp.eye(N, dtype=np.float32)
    return adj_norm.tocsr().astype(np.float32)


def prepare_cross_region_split(split_dir, output_dir, k=10, val_ratio=0.15, seed=42):
    """
    准备跨区域泛化 split。

    Process:
    1. 加载原始 split + 特征（坐标）
    2. 按 X 中位数分成 left/right
    3. 过滤边 → left-internal train, right-internal test
    4. 构建空间 k-NN 消息传递图
    5. 保存
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load original split + features
    split = load_split(split_dir)
    features = load_features(split_dir)
    coords = features['coords']
    N = coords.shape[0]

    # 1. Split by X-coordinate median
    x_coords = coords[:, 0]
    x_median = np.median(x_coords)
    left_mask = x_coords < x_median
    right_mask = ~left_mask

    left_cells = np.where(left_mask)[0]
    right_cells = np.where(right_mask)[0]

    print(f"  N={N}, X median={x_median:.0f}")
    print(f"  Left:  {len(left_cells)} cells (X < {x_median:.0f})")
    print(f"  Right: {len(right_cells)} cells (X >= {x_median:.0f})")

    left_set = set(left_cells.tolist())
    right_set = set(right_cells.tolist())

    # 2. Filter edges by region
    all_edges_pos = split['train_edges_pos']
    all_edges_neg = split['test_edges_neg']  # use test neg for negative samples

    # Left-internal positive edges
    left_pos_edges = np.array([
        e for e in all_edges_pos
        if e[0] in left_set and e[1] in left_set
    ])
    # Right-internal positive edges
    right_pos_edges = np.array([
        e for e in all_edges_pos
        if e[0] in right_set and e[1] in right_set
    ])
    # Cross-region edges (for info only)
    cross_pos_edges = np.array([
        e for e in all_edges_pos
        if (e[0] in left_set and e[1] in right_set) or
           (e[0] in right_set and e[1] in left_set)
    ])

    print(f"  Edges: {len(left_pos_edges)} left-internal, "
          f"{len(right_pos_edges)} right-internal, "
          f"{len(cross_pos_edges)} cross-region")

    # Split left edges into train/val
    rng = np.random.RandomState(seed)
    n_left = len(left_pos_edges)
    n_val = max(int(n_left * val_ratio), 50)
    perm = rng.permutation(n_left)
    val_idx = set(perm[:n_val].tolist())

    train_edges = []
    val_edges = []
    for i, e in enumerate(left_pos_edges):
        if i in val_idx:
            val_edges.append(e)
        else:
            train_edges.append(e)

    train_edges = np.array(train_edges)
    val_edges = np.array(val_edges)

    # Filter negative edges
    left_neg_edges = np.array([
        e for e in all_edges_neg if e[0] in left_set and e[1] in left_set
    ])
    right_neg_edges = np.array([
        e for e in all_edges_neg if e[0] in right_set and e[1] in right_set
    ])

    # Split left neg for val
    n_left_neg = len(left_neg_edges)
    # Use same val size
    val_neg = left_neg_edges[:n_val] if n_left_neg >= n_val else left_neg_edges
    test_neg = right_neg_edges

    print(f"  Train: {len(train_edges)} pos | Val: {len(val_edges)} pos, {len(val_neg)} neg "
          f"| Test: {len(right_pos_edges)} pos, {len(test_neg)} neg")

    # 3. Build spatial k-NN graph for message passing (NO CCI edge leakage)
    spatial_graph = build_spatial_knn_graph(coords, k=k)

    # Build adj_train from train edges (for consistency, but methods should use spatial_graph)
    adj_train = sp.csr_matrix(
        (np.ones(len(train_edges), dtype=np.float32),
         (train_edges[:, 0], train_edges[:, 1])),
        shape=(N, N))
    adj_train = adj_train + adj_train.T
    adj_train.eliminate_zeros()

    # Full adj from all edges for evaluation masking
    adj_full = sp.csr_matrix(
        (np.ones(len(all_edges_pos), dtype=np.float32),
         (all_edges_pos[:, 0], all_edges_pos[:, 1])),
        shape=(N, N))
    adj_full = adj_full + adj_full.T
    adj_full.eliminate_zeros()

    # 4. Save
    np.savez_compressed(
        os.path.join(output_dir, 'split.npz'),
        train_edges_pos=train_edges,
        val_edges_pos=val_edges,
        test_edges_pos=right_pos_edges,
        val_edges_neg=val_neg,
        test_edges_neg=test_neg,
        adj_train=adj_train,
        adj_full=adj_full,
        spatial_graph=spatial_graph,
        left_cells=left_cells,
        right_cells=right_cells,
        # Metadata
        x_median=np.array([x_median]),
        n_left=len(left_cells),
        n_right=len(right_cells),
        n_cross_edges=len(cross_pos_edges),
    )

    # Copy features
    src_feat = os.path.join(split_dir, 'features.npz')
    dst_feat = os.path.join(output_dir, 'features.npz')
    if not os.path.exists(dst_feat):
        shutil.copy2(src_feat, dst_feat)

    return {
        'n_left': len(left_cells), 'n_right': len(right_cells),
        'n_train': len(train_edges), 'n_test': len(right_pos_edges),
        'n_cross': len(cross_pos_edges),
    }


def main():
    parser = argparse.ArgumentParser(description='Prepare Cross-Region Generalization Splits')
    parser.add_argument('--k', type=int, default=10, help='Spatial k-NN graph neighbors')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Validation ratio')
    parser.add_argument('--samples', type=str, default=None, help='Sample names (comma-sep)')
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

    target = args.samples.split(',') if args.samples else list(samples.keys())
    valid = [s for s in target if s in samples]

    if not valid:
        print(f"Available samples: {list(samples.keys())}")
        return

    print(f"Preparing cross-region splits (k={args.k}, val_ratio={args.val_ratio})")
    print()

    stats = {}
    for sample_name in sorted(valid):
        ds_name, split_dir = samples[sample_name]
        output_dir = os.path.join(SPLITS_DIR, ds_name, f'{sample_name}_cross_region')
        print(f"{sample_name} ({ds_name}):")
        stat = prepare_cross_region_split(split_dir, output_dir, k=args.k,
                                          val_ratio=args.val_ratio)
        stats[sample_name] = stat
        print(f"  → {output_dir}")
        print()

    # Summary
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"{'Sample':<22} {'Left':>6} {'Right':>6} {'Train':>7} {'Test':>7} {'Cross':>7}")
    print("-" * 60)
    for s, st in sorted(stats.items()):
        print(f"{s:<22} {st['n_left']:>6} {st['n_right']:>6} "
              f"{st['n_train']:>7} {st['n_test']:>7} {st['n_cross']:>7}")
    print(f"\nOutput: {SPLITS_DIR}/<dataset>/<sample>_cross_region/")


if __name__ == '__main__':
    main()
