"""
annotate_cell_types.py — 对表达数据做 Leiden 聚类，生成细胞类型标注
=====================================================================
用于跨细胞类型通讯预测任务（Task 2: Cross-Cell-Type CCI）。
对每个样本的表达矩阵做标准单细胞聚类流程，输出 cluster 标签文件。

用法:
    python benchmark/annotate_cell_types.py
    python benchmark/annotate_cell_types.py --resolution 0.8
"""
import os
import sys
import io
import argparse
import numpy as np
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

import scanpy as sc
from benchmark.config import SPLITS_DIR

ANNOTATIONS_DIR = os.path.join(ROOT, 'benchmark_splits', '_cell_types')
os.makedirs(ANNOTATIONS_DIR, exist_ok=True)


def cluster_cells(expression, n_pcs=50, n_neighbors=15, resolution=0.8, seed=42):
    """
    标准单细胞聚类流程: normalize → log1p → HVG → PCA → neighbors → Leiden

    Args:
        expression: [N, G] raw count matrix

    Returns:
        cluster_labels: [N] integer cluster IDs
        adata: scanpy AnnData object (for diagnostics)
    """
    import scanpy as sc
    sc.settings.verbosity = 1  # suppress scanpy output

    adata = sc.AnnData(expression)
    adata.obs_names = [f"cell_{i}" for i in range(adata.n_obs)]
    adata.var_names = [f"gene_{i}" for i in range(adata.n_vars)]

    # Normalize to 10K counts per cell
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Highly variable genes
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor='seurat')

    # PCA
    sc.tl.pca(adata, n_comps=min(n_pcs, adata.n_obs - 1, adata.n_vars - 1),
              use_highly_variable=True, svd_solver='arpack')

    # Neighbors
    sc.pp.neighbors(adata, n_neighbors=min(n_neighbors, adata.n_obs - 2), n_pcs=min(n_pcs, adata.n_obs - 1))

    # Leiden clustering
    sc.tl.leiden(adata, resolution=resolution, random_state=seed)

    cluster_labels = adata.obs['leiden'].astype(int).values
    n_clusters = len(np.unique(cluster_labels))

    print(f"  → {n_clusters} clusters, sizes: {np.bincount(cluster_labels)}")
    return cluster_labels, adata


def annotate_sample(sample_name, split_dir, resolution=0.8):
    """标注单个样本的细胞类型。"""
    feat_path = os.path.join(split_dir, 'features.npz')
    if not os.path.exists(feat_path):
        print(f"  SKIP: no features.npz")
        return None

    features = np.load(feat_path, allow_pickle=True)
    expression = features['expression'].astype(np.float32)

    # 确保非负（有些数据已经是 log-normalized）
    if expression.min() < 0:
        expression = expression - expression.min()

    print(f"  Clustering {sample_name}: {expression.shape[0]} cells × {expression.shape[1]} genes...")
    labels, _ = cluster_cells(expression, resolution=resolution)

    return labels


def main():
    parser = argparse.ArgumentParser(description='Annotate cell types via Leiden clustering')
    parser.add_argument('--resolution', type=float, default=0.8,
                        help='Leiden clustering resolution (higher = more clusters)')
    parser.add_argument('--samples', type=str, default=None,
                        help='Comma-separated sample names (default: all)')
    args = parser.parse_args()

    # Discover samples
    samples = {}
    for ds in sorted(os.listdir(SPLITS_DIR)):
        ds_dir = os.path.join(SPLITS_DIR, ds)
        if not os.path.isdir(ds_dir) or ds.startswith('_'):
            continue
        for sample in sorted(os.listdir(ds_dir)):
            if '_few_' in sample:
                continue
            sample_dir = os.path.join(ds_dir, sample)
            if os.path.exists(os.path.join(sample_dir, 'features.npz')):
                samples[sample] = sample_dir

    target_samples = args.samples.split(',') if args.samples else list(samples.keys())
    valid_samples = [s for s in target_samples if s in samples]

    if not valid_samples:
        print(f"No valid samples! Available: {list(samples.keys())}")
        return

    print(f"Annotating {len(valid_samples)} samples (resolution={args.resolution})")
    print(f"Output dir: {ANNOTATIONS_DIR}")
    print()

    for sample_name in sorted(valid_samples):
        split_dir = samples[sample_name]
        labels = annotate_sample(sample_name, split_dir, args.resolution)
        if labels is not None:
            out_path = os.path.join(ANNOTATIONS_DIR, f'{sample_name}_clusters.npy')
            np.save(out_path, labels)

            n_clusters = len(np.unique(labels))
            sizes = np.bincount(labels)
            print(f"  Saved: {out_path} ({n_clusters} clusters, min_size={sizes.min()}, max_size={sizes.max()})")

    print(f"\nDone. Labels saved to {ANNOTATIONS_DIR}/")


if __name__ == '__main__':
    main()
