"""
prepare_benchmark.py — 统一数据划分与特征导出
================================================
为所有对比方法生成固定、可复用的 train/val/test 划分。
一次运行，所有方法共用同一份 split，确保公平比较。

用法:
    python benchmark/prepare_benchmark.py                    # 处理所有数据集
    python benchmark/prepare_benchmark.py --dataset GSE299573  # 只处理指定数据集
    python benchmark/prepare_benchmark.py --force            # 覆盖已有划分
"""
import os
import sys
import io
import json
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp
import warnings
warnings.filterwarnings("ignore")

# 修复 Windows GBK 编码问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 路径设置
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from benchmark.config import (
    BENCHMARK_DATASETS, BENCHMARK_SEED,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    SPLITS_DIR, MANIFEST_PATH,
)


def discover_datasets():
    """
    自动发现所有可用的数据集样本。
    返回: [(dataset_name, sample_name, sample_path), ...]
    """
    discovered = []
    dataset_dir = os.path.join(ROOT, 'Dataset')

    for gse_name in os.listdir(dataset_dir):
        gse_path = os.path.join(dataset_dir, gse_name)
        if not os.path.isdir(gse_path) or gse_name.startswith('.'):
            continue
        if gse_name in ['L_R_file', 'TFTG', 'TcoF', 'result', '__pycache__']:
            continue

        for sample_name in os.listdir(gse_path):
            sample_path = os.path.join(gse_path, sample_name)
            if not os.path.isdir(sample_path) or sample_name.startswith('.'):
                continue

            spatial_dir = os.path.join(sample_path, 'spatial')
            if not os.path.exists(spatial_dir):
                continue

            # 验证必要文件存在 (图像特征支持 CSV/NPY/稀疏NPZ 三种格式)
            has_image = (os.path.exists(os.path.join(spatial_dir, 'image_feature.csv')) or
                        os.path.exists(os.path.join(sample_path, 'image_feature_sparse.npz')))
            has_data = (
                (len([f for f in os.listdir(spatial_dir) if f.endswith('_count.tsv')]) > 0 or
                 os.path.exists(os.path.join(spatial_dir, 'count.tsv'))) and
                has_image and
                os.path.exists(os.path.join(spatial_dir, 'adjacency_matrix.csv'))
            )

            if has_data:
                discovered.append((gse_name, sample_name, sample_path))
                print(f"  发现: {gse_name}/{sample_name}")

    return discovered


def load_raw_data(sample_path):
    """
    加载原始数据文件，返回标准格式的矩阵。
    复用 train_v4.py 的加载逻辑。
    """
    spatial_dir = os.path.join(sample_path, 'spatial')

    # --- 表达矩阵 ---
    count_candidates = [f for f in os.listdir(spatial_dir) if f.endswith('_count.tsv')]
    if count_candidates:
        count_path = os.path.join(spatial_dir, count_candidates[0])
    else:
        count_path = os.path.join(spatial_dir, 'count.tsv')

    print(f"    加载表达矩阵: {os.path.basename(count_path)}")
    count_df = pd.read_csv(count_path, sep="\t", index_col=0)
    expression = count_df.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32).values
    gene_names = list(count_df.columns)
    N, G = expression.shape
    print(f"      {N} 细胞 × {G} 基因")

    # --- 坐标 ---
    coord_candidates = [f for f in os.listdir(spatial_dir)
                        if 'tissue_positions' in f and (f.endswith('.csv') or f.endswith('.parquet'))]
    if coord_candidates:
        coord_path = os.path.join(spatial_dir, coord_candidates[0])
    else:
        coord_path = os.path.join(spatial_dir, 'tissue_positions_list.csv')

    if coord_path.endswith('.parquet'):
        coord_df = pd.read_parquet(coord_path)
    else:
        coord_df = pd.read_csv(coord_path)

    # 找坐标列 — 优先匹配已知列名，否则取最后两列数值列
    coord_cols = None
    if 'x' in coord_df.columns and 'y' in coord_df.columns:
        coord_cols = ['x', 'y']
    elif 'pxl_col_in_fullres' in coord_df.columns and 'pxl_row_in_fullres' in coord_df.columns:
        coord_cols = ['pxl_col_in_fullres', 'pxl_row_in_fullres']
    elif 'imagecol' in coord_df.columns and 'imagerow' in coord_df.columns:
        coord_cols = ['imagecol', 'imagerow']
    else:
        # 取最后两列数值列
        numeric_cols = coord_df.select_dtypes(include=['number']).columns
        if len(numeric_cols) >= 2:
            coord_cols = list(numeric_cols[-2:])
        else:
            coord_cols = list(coord_df.columns[-2:])

    # 通过 barcode 对齐（坐标行数可能多于表达矩阵）
    if 'barcode' in coord_df.columns:
        count_barcodes = list(count_df.index)
        # 仅保留在表达矩阵中存在的 barcode
        valid_mask = coord_df['barcode'].isin(count_barcodes)
        coord_filtered = coord_df[valid_mask].copy()
        coord_filtered = coord_filtered.set_index('barcode')
        coord_filtered = coord_filtered.reindex(count_barcodes)
        coords = coord_filtered[coord_cols].values.astype(np.float32)
    else:
        coords = coord_df[coord_cols].values.astype(np.float32)
        if coords.shape[0] > N:
            coords = coords[:N]

    print(f"      坐标: {coords.shape} (列: {coord_cols})")

    # --- 图像特征 (NPY > 稀疏NPZ > CSV，按速度/完整性优先级) ---
    img_csv_path = os.path.join(spatial_dir, 'image_feature.csv')
    npy_path = img_csv_path.replace('.csv', '.npy')
    sparse_npz_path = os.path.join(sample_path, 'image_feature_sparse.npz')
    barcodes_path = os.path.join(sample_path, 'image_feature_barcodes.txt')

    if os.path.exists(npy_path):
        image_features = np.load(npy_path).astype(np.float32)
        print(f"      图像特征 (.npy): {image_features.shape}")
    elif os.path.exists(sparse_npz_path):
        print(f"      图像特征 (稀疏NPZ加载中...)")
        sparse_data = np.load(sparse_npz_path)
        sparse_mat = sp.csr_matrix(
            (sparse_data['data'], sparse_data['indices'], sparse_data['indptr']),
            shape=sparse_data['shape']
        )
        # 按 count.tsv 的 barcode 顺序重排行
        if os.path.exists(barcodes_path):
            with open(barcodes_path) as f:
                img_barcodes = [line.strip() for line in f]
            count_barcodes = list(count_df.index)
            if set(img_barcodes) == set(count_barcodes) and img_barcodes != count_barcodes:
                bc_to_idx = {bc: i for i, bc in enumerate(img_barcodes)}
                row_order = [bc_to_idx[bc] for bc in count_barcodes]
                sparse_mat = sparse_mat[row_order]
                print(f"      图像 (barcode重排完成)")
        image_features = sparse_mat.toarray().astype(np.float32)
        print(f"      图像特征 (稀疏→稠密): {image_features.shape}")
    elif os.path.exists(img_csv_path):
        print(f"      图像特征 (.csv, 大文件加载中...)")
        img_df = pd.read_csv(img_csv_path, index_col=0)
        img_df = img_df.replace([np.inf, -np.inf], 0).fillna(0)
        for col in img_df.columns:
            img_df[col] = pd.to_numeric(img_df[col], errors='coerce').fillna(0)
        image_features = img_df.astype(np.float32).values
        print(f"      图像特征: {image_features.shape}")
    else:
        raise FileNotFoundError(f"找不到图像特征文件 (CSV/NPY/稀疏NPZ)")

    # --- 邻接矩阵 ---
    adj_path = os.path.join(spatial_dir, 'adjacency_matrix.csv')
    adj_df = pd.read_csv(adj_path)
    adj_df = adj_df.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    adjacency = adj_df.values
    print(f"      邻接矩阵: {adjacency.shape}")

    # --- 一致性检查 ---
    if adjacency.shape[0] != N:
        raise ValueError(f"邻接矩阵 {adjacency.shape} 与表达矩阵 {N} 不一致!")
    if image_features.shape[0] != N:
        raise ValueError(f"图像特征 {image_features.shape[0]} 行与表达矩阵 {N} 不一致!")
    if coords.shape[0] != N:
        print(f"      WARNING: 坐标行数 {coords.shape[0]} != 表达行数 {N}, 截断处理")
        coords = coords[:N]

    return {
        'expression': expression,
        'image_features': image_features,
        'coords': coords,
        'adjacency': adjacency,
        'gene_names': gene_names,
        'cell_barcodes': list(count_df.index),
        'N': N,
        'G': G,
    }


def mask_test_edges_fixed(adj, seed=BENCHMARK_SEED):
    """
    生成固定的 train/val/test 边划分。
    移植自 train_v4.py:513-539，使用固定 seed。

    Args:
        adj: scipy sparse matrix, 原始邻接矩阵
        seed: 固定随机种子

    Returns:
        dict with train/val/test edges and sparse adjacencies
    """
    rng = np.random.RandomState(seed)

    # 去掉对角线
    adj = adj - sp.dia_matrix((adj.diagonal()[np.newaxis, :], [0]), shape=adj.shape)
    adj.eliminate_zeros()

    # 取上三角边
    adj_triu = sp.triu(adj)
    edges = np.column_stack((adj_triu.row, adj_triu.col))
    num_edges = edges.shape[0]

    # 计算划分数量
    num_test = int(np.floor(num_edges * TEST_RATIO))
    num_val = int(np.floor(num_edges * VAL_RATIO))

    # 用固定 seed shuffle
    perm = rng.permutation(num_edges)
    edges_shuffled = edges[perm]

    val_edges = edges_shuffled[:num_val]
    test_edges = edges_shuffled[num_val:(num_val + num_test)]
    train_edges = edges_shuffled[(num_val + num_test):]

    # 构建训练邻接矩阵
    adj_train = sp.csr_matrix(
        (np.ones(train_edges.shape[0]),
         (train_edges[:, 0], train_edges[:, 1])),
        shape=adj.shape
    )
    adj_train = adj_train + adj_train.T

    # 采样负边
    def sample_neg_edges(adj_shape, num, existing_adj, rng):
        neg_edges = []
        max_attempts = num * 100  # 防止死循环
        attempts = 0
        while len(neg_edges) < num and attempts < max_attempts:
            i = rng.randint(0, adj_shape[0])
            j = rng.randint(0, adj_shape[0])
            if i != j and existing_adj[i, j] == 0:
                neg_edges.append([i, j])
            attempts += 1
        if len(neg_edges) < num:
            print(f"      WARNING: 只采样到 {len(neg_edges)}/{num} 负边")
        return np.array(neg_edges) if neg_edges else np.zeros((0, 2), dtype=int)

    val_edges_false = sample_neg_edges(adj.shape, len(val_edges), adj, rng)
    test_edges_false = sample_neg_edges(adj.shape, len(test_edges), adj, rng)

    print(f"      总正边: {num_edges}, train: {len(train_edges)}, val: {len(val_edges)}, test: {len(test_edges)}")

    return {
        'train_edges_pos': train_edges,
        'val_edges_pos': val_edges,
        'test_edges_pos': test_edges,
        'val_edges_neg': val_edges_false,
        'test_edges_neg': test_edges_false,
        'adj_train': adj_train,
        'adj_full': adj.copy(),
    }


def process_one_sample(dataset_name, sample_name, sample_path, force=False):
    """
    处理单个样本：加载 → 划分 → 保存。
    """
    output_dir = os.path.join(SPLITS_DIR, dataset_name, sample_name)

    # 检查是否已存在
    if os.path.exists(os.path.join(output_dir, 'split.npz')) and not force:
        print(f"  ⏭️  已存在，跳过 (--force 覆盖)")
        return True

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"处理: {dataset_name}/{sample_name}")
    print(f"{'='*60}")

    # 1. 加载原始数据
    data = load_raw_data(sample_path)

    # 2. 生成固定划分
    print(f"    生成固定划分 (seed={BENCHMARK_SEED})...")
    adj_csr = sp.csr_matrix(data['adjacency'])
    split = mask_test_edges_fixed(adj_csr, seed=BENCHMARK_SEED + hash(sample_name) % 10000)

    # 3. 保存 split.npz
    split_path = os.path.join(output_dir, 'split.npz')
    np.savez_compressed(
        split_path,
        train_edges_pos=split['train_edges_pos'],
        val_edges_pos=split['val_edges_pos'],
        test_edges_pos=split['test_edges_pos'],
        val_edges_neg=split['val_edges_neg'],
        test_edges_neg=split['test_edges_neg'],
        adj_train=split['adj_train'],
        adj_full=split['adj_full'],
    )
    print(f"    ✓ split.npz 已保存")

    # 4. 保存 features.npz
    feat_path = os.path.join(output_dir, 'features.npz')
    np.savez_compressed(
        feat_path,
        expression=data['expression'],
        image_features=data['image_features'],
        coords=data['coords'],
        gene_names=np.array(data['gene_names'], dtype=object),
        cell_barcodes=np.array(data['cell_barcodes'], dtype=object),
    )
    print(f"    ✓ features.npz 已保存 ({data['N']}x{data['G']} expr + {data['image_features'].shape[1]}d img)")

    # 5. 导出 expression.csv（供外部工具）
    expr_csv_path = os.path.join(output_dir, 'expression.csv')
    expr_df = pd.DataFrame(
        data['expression'],
        index=data['cell_barcodes'],
        columns=data['gene_names']
    )
    expr_df.to_csv(expr_csv_path, sep='\t')
    print(f"    ✓ expression.csv 已保存")

    # 6. 导出 coords.csv
    coords_csv_path = os.path.join(output_dir, 'coords.csv')
    pd.DataFrame(data['coords'], columns=['x', 'y']).to_csv(coords_csv_path, index=False)
    print(f"    ✓ coords.csv 已保存")

    # 7. 导出 LR pairs
    lr_path = os.path.join(ROOT, 'Dataset', 'L_R_file', 'human_lr_pair.txt')
    if os.path.exists(lr_path):
        lr_df = pd.read_csv(lr_path, sep='\t')
        if 'lr_pair' in lr_df.columns:
            gene_set = set(data['gene_names'])
            valid_pairs = []
            for _, row in lr_df.iterrows():
                pair = str(row['lr_pair'])
                if '_' in pair:
                    g1, g2 = pair.split('_', 1)
                    if g1 in gene_set and g2 in gene_set:
                        valid_pairs.append(pair)
            lr_out = os.path.join(output_dir, 'lr_pairs.csv')
            pd.DataFrame({'lr_pair': valid_pairs}).to_csv(lr_out, index=False)
            print(f"    ✓ lr_pairs.csv 已保存 ({len(valid_pairs)} 对)")

    # 8. 保存 metadata.json
    num_pos = split['train_edges_pos'].shape[0] + split['val_edges_pos'].shape[0] + split['test_edges_pos'].shape[0]
    num_neg = data['N'] ** 2 - num_pos - data['N']
    metadata = {
        'dataset': dataset_name,
        'sample': sample_name,
        'N_cells': data['N'],
        'G_genes': data['G'],
        'image_feature_dim': data['image_features'].shape[1],
        'num_pos_edges_total': int(num_pos),
        'num_train_pos': int(split['train_edges_pos'].shape[0]),
        'num_val_pos': int(split['val_edges_pos'].shape[0]),
        'num_test_pos': int(split['test_edges_pos'].shape[0]),
        'num_val_neg': int(split['val_edges_neg'].shape[0]),
        'num_test_neg': int(split['test_edges_neg'].shape[0]),
        'imbalance_ratio': round(num_neg / num_pos, 1) if num_pos > 0 else 0,
        'random_seed': BENCHMARK_SEED,
    }
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"    ✓ 完成! (N={data['N']}, G={data['G']}, pos_edges={num_pos})")

    return True


def generate_manifest(all_samples):
    """生成 manifest.json 汇总所有划分"""
    manifest = {'created_at': pd.Timestamp.now().isoformat(), 'samples': []}

    for dataset_name in os.listdir(SPLITS_DIR):
        dataset_dir = os.path.join(SPLITS_DIR, dataset_name)
        if not os.path.isdir(dataset_dir):
            continue
        for sample_name in os.listdir(dataset_dir):
            sample_dir = os.path.join(dataset_dir, sample_name)
            meta_path = os.path.join(sample_dir, 'metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                manifest['samples'].append({
                    'dataset': dataset_name,
                    'sample': sample_name,
                    'split_dir': sample_dir,
                    'metadata': meta,
                })

    with open(MANIFEST_PATH, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"\n📋 manifest.json: {len(manifest['samples'])} 个样本")


def main():
    parser = argparse.ArgumentParser(description='SpaComNet 对比实验数据准备')
    parser.add_argument('--dataset', type=str, default=None,
                        help='只处理指定数据集 (如 GSE299573)')
    parser.add_argument('--force', action='store_true',
                        help='覆盖已有划分')
    args = parser.parse_args()

    print("=" * 60)
    print("SpaComNet Benchmark — 统一数据准备")
    print(f"随机种子: {BENCHMARK_SEED}")
    print(f"划分比例: train={TRAIN_RATIO} / val={VAL_RATIO} / test={TEST_RATIO}")
    print("=" * 60)

    # 发现数据集
    print("\n🔍 扫描数据集...")
    all_samples = discover_datasets()

    if not all_samples:
        print("❌ 未找到任何有效数据集！请检查 Dataset/ 目录。")
        return

    print(f"\n找到 {len(all_samples)} 个样本\n")

    # 过滤
    if args.dataset:
        all_samples = [(d, s, p) for d, s, p in all_samples if d == args.dataset]
        if not all_samples:
            print(f"❌ 未找到数据集: {args.dataset}")
            return

    # 逐个处理
    success = 0
    for dataset_name, sample_name, sample_path in all_samples:
        try:
            if process_one_sample(dataset_name, sample_name, sample_path, force=args.force):
                success += 1
        except Exception as e:
            print(f"  ❌ 失败: {e}")
            import traceback
            traceback.print_exc()

    # 生成 manifest
    generate_manifest(all_samples)

    print(f"\n{'='*60}")
    print(f"✅ 完成: {success}/{len(all_samples)} 个样本处理成功")
    print(f"输出目录: {SPLITS_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
