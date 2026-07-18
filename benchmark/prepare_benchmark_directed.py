"""
prepare_benchmark_directed.py — 为有向 CCI 生成固定数据划分（L-R 拆分版）
==========================================================================
🔴 关键修复 (2026-07-18): L-R 对拆分 → 杜绝循环依赖

问题: 旧版本用全部 L-R 对生成邻接矩阵，然后拆分边 → XGBoost 从表达特征中学到
      标签生成公式 (adj = Σ expr[ligand] × expr[receptor]) → ROC 0.98-1.00

修复: L-R 对分为 train (85%) 和 test (15%)
  - Train edges 来自 train-LR 对的邻接矩阵
  - Test edges  来自 test-LR 对的邻接矩阵（排除与 train 重叠的边）
  - 模型必须从已知 L-R 相互作用泛化到未知 L-R 相互作用

用法:
    python benchmark/prepare_benchmark_directed.py
    python benchmark/prepare_benchmark_directed.py --samples GSM4797916_A1
"""
import os
import sys
import io
import argparse
import numpy as np
import scipy.sparse as sp
import json
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from benchmark.config import SPLITS_DIR

BENCHMARK_SEED = 42
TEST_RATIO = 0.10
VAL_RATIO = 0.05

DIRECTED_SUFFIX = '_directed'


def mask_test_edges_directed_lr_split(adj_train, adj_test, adj_full, rng):
    """
    从 train-LR 和 test-LR 邻接矩阵中拆分训练/验证/测试边。

    🔴 关键: 测试边必须来自 adj_test 且不在 adj_train 中。
    这确保测试边表示的 L-R 相互作用未被模型在训练中见过。

    Args:
        adj_train: 来自 train-LR 对的二值邻接矩阵 [N, N] (scipy sparse)
        adj_test:  来自 test-LR 对的二值邻接矩阵 [N, N] (scipy sparse)
        adj_full:  来自全部 L-R 对的二值邻接矩阵 [N, N] (用于负采样)
        rng:       NumPy RandomState

    Returns:
        dict with train/val/test edges
    """
    N = adj_train.shape[0]

    # 确保无对角线
    for a in [adj_train, adj_test, adj_full]:
        a.setdiag(0)
        a.eliminate_zeros()

    # ── 训练边：来自 adj_train (train-LR 对) ──
    adj_train_coo = adj_train.tocoo()
    train_edges_all = np.column_stack((adj_train_coo.row, adj_train_coo.col))
    num_train_edges = len(train_edges_all)

    # ── 测试边：来自 adj_test 但不在 adj_train 中 (test-LR unique) ──
    # adj_test_unique = adj_test - (adj_train ∩ adj_test)
    overlap = adj_test.multiply(adj_train)  # 逐元素乘法 → 重叠边
    adj_test_unique = adj_test - overlap
    adj_test_unique.eliminate_zeros()
    adj_test_coo = adj_test_unique.tocoo()
    test_edges_all = np.column_stack((adj_test_coo.row, adj_test_coo.col))
    num_test_edges = len(test_edges_all)

    # ── 验证边：从 train 边中切分 5% ──
    num_val = max(int(num_train_edges * VAL_RATIO), 1)
    num_test_from_full = max(int(num_train_edges * TEST_RATIO), 1)

    perm_train = rng.permutation(num_train_edges)
    train_edges_shuffled = train_edges_all[perm_train]
    val_edges = train_edges_shuffled[:num_val]
    train_edges = train_edges_shuffled[num_val:]

    # ── 构建 train adj (用于消息传递图) ──
    adj_train_sp = sp.csr_matrix(
        (np.ones(len(train_edges), dtype=np.float32),
         (train_edges[:, 0], train_edges[:, 1])),
        shape=(N, N))

    # ── 测试边 ──
    if num_test_edges > num_test_from_full:
        perm_test = rng.permutation(num_test_edges)
        test_edges_pos = test_edges_all[perm_test[:num_test_from_full]]
    else:
        test_edges_pos = test_edges_all  # test-LR 边不够多，全用
        print(f"    ⚠️  测试边仅有 {num_test_edges} 条（少于目标 {num_test_from_full}）")

    # ── 采样负边 ──
    def sample_directed_neg_edges(adj_shape, num, exclude_adj, rng):
        """采样有向负边：不在 exclude_adj 中且非对角线。"""
        neg_set = set()
        max_attempts = num * 200
        attempts = 0
        while len(neg_set) < num and attempts < max_attempts:
            i = rng.randint(0, adj_shape[0])
            j = rng.randint(0, adj_shape[0])
            if i != j and exclude_adj[i, j] == 0:
                neg_set.add((i, j))
            attempts += 1
        return np.array(list(neg_set)) if neg_set else np.zeros((0, 2), dtype=int)

    val_edges_false = sample_directed_neg_edges(
        (N, N), len(val_edges), adj_full, rng)
    test_edges_false = sample_directed_neg_edges(
        (N, N), len(test_edges_pos), adj_full, rng)

    # ── 统计 ──
    train_sym = sum(1 for e in train_edges if adj_full[e[1], e[0]] == 1)
    test_sym = sum(1 for e in test_edges_pos if adj_full[e[1], e[0]] == 1)
    # 数据泄露检查
    adj_train_binary = adj_train_sp.copy()
    adj_train_binary.data = np.ones_like(adj_train_binary.data)
    leakage = sum(1 for e in test_edges_pos if adj_train_binary[e[0], e[1]] == 1)

    print(f"  边统计:")
    print(f"    Train: {len(train_edges)} (来自 {adj_train.nnz} train-LR 边, "
          f"对称 {train_sym}/{len(train_edges)}={train_sym/len(train_edges)*100:.1f}%)")
    print(f"    Val:   {len(val_edges)} pos + {len(val_edges_false)} neg")
    print(f"    Test:  {len(test_edges_pos)} pos (来自 test-LR unique) + "
          f"{len(test_edges_false)} neg")
    print(f"    对称验证: test={test_sym/len(test_edges_pos)*100:.1f}% 双向")
    print(f"    🔒 泄露检查: {leakage}/{len(test_edges_pos)} "
          f"({leakage/max(len(test_edges_pos),1)*100:.2f}%)")
    print(f"    LR 重叠边排除: {overlap.nnz} 条 → 从 test 中移除")

    return {
        'train_edges_pos': train_edges,
        'val_edges_pos': val_edges,
        'test_edges_pos': test_edges_pos,
        'val_edges_neg': val_edges_false,
        'test_edges_neg': test_edges_false,
        'adj_train': adj_train_sp,
        'adj_full': adj_full,
        'is_directed': True,
        'is_lr_split': True,
        'n_train_lr_edges': adj_train.nnz,
        'n_test_lr_edges': adj_test.nnz,
        'n_lr_overlap_removed': overlap.nnz,
    }


def prepare_directed_split(split_dir, output_dir):
    """为单个样本准备有向划分（L-R 拆分版）。"""
    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载三个邻接矩阵
    adj_train_path = os.path.join(split_dir, 'adjacency_train_lr.npz')
    adj_test_path = os.path.join(split_dir, 'adjacency_test_lr.npz')
    adj_full_path = os.path.join(split_dir, 'adjacency_directed.npz')

    if not all(os.path.exists(p) for p in [adj_train_path, adj_test_path, adj_full_path]):
        missing = [p for p in [adj_train_path, adj_test_path, adj_full_path]
                   if not os.path.exists(p)]
        raise FileNotFoundError(
            f"缺少 L-R 拆分的邻接矩阵:\n  " + "\n  ".join(missing) + "\n"
            f"请先运行: python benchmark/prepare_directed_cci.py")

    adj_train_lr = sp.load_npz(adj_train_path)
    adj_test_lr = sp.load_npz(adj_test_path)
    adj_full = sp.load_npz(adj_full_path)

    N = adj_full.shape[0]
    density_full = adj_full.nnz / (N * N - N)

    print(f"  N={N}")
    print(f"  全量: {adj_full.nnz} 边 (密度 {density_full*100:.1f}%)")
    print(f"  Train-LR: {adj_train_lr.nnz} 边")
    print(f"  Test-LR:  {adj_test_lr.nnz} 边")
    overlap = int((adj_train_lr.multiply(adj_test_lr)).sum())
    print(f"  Train ∩ Test: {overlap} 边 (将被排除)")

    rng = np.random.RandomState(BENCHMARK_SEED)

    # 2. 生成有向划分
    split = mask_test_edges_directed_lr_split(
        adj_train_lr, adj_test_lr, adj_full, rng)

    # 3. 保存
    np.savez_compressed(
        os.path.join(output_dir, 'split.npz'),
        train_edges_pos=split['train_edges_pos'],
        val_edges_pos=split['val_edges_pos'],
        test_edges_pos=split['test_edges_pos'],
        val_edges_neg=split['val_edges_neg'],
        test_edges_neg=split['test_edges_neg'],
        adj_train=split['adj_train'],
        adj_full=split['adj_full'],
        is_directed=np.array([True]),
        is_lr_split=np.array([True]),
    )

    # 4. 复制特征文件
    import shutil
    src_feat = os.path.join(split_dir, 'features.npz')
    dst_feat = os.path.join(output_dir, 'features.npz')
    if not os.path.exists(dst_feat):
        shutil.copy2(src_feat, dst_feat)

    # 5. 复制 L-R pairs
    for fname in ['lr_pairs.csv', 'lr_pairs_train.csv', 'lr_pairs_test.csv']:
        src_lr = os.path.join(split_dir, fname)
        dst_lr = os.path.join(output_dir, fname)
        if os.path.exists(src_lr) and not os.path.exists(dst_lr):
            shutil.copy2(src_lr, dst_lr)

    print(f"  → {output_dir}")

    return {
        'n_cells': N,
        'n_train': len(split['train_edges_pos']),
        'n_val': len(split['val_edges_pos']),
        'n_test': len(split['test_edges_pos']),
        'density_full': density_full,
        'n_train_lr_edges': split['n_train_lr_edges'],
        'n_test_lr_edges': split['n_test_lr_edges'],
        'overlap_removed': split['n_lr_overlap_removed'],
    }


def main():
    parser = argparse.ArgumentParser(
        description='Prepare Directed CCI Benchmark Splits (L-R Split)')
    parser.add_argument('--samples', type=str, default=None,
                        help='Sample names (comma-sep)')
    args = parser.parse_args()

    samples = {}
    for ds in sorted(os.listdir(SPLITS_DIR)):
        ds_dir = os.path.join(SPLITS_DIR, ds)
        if not os.path.isdir(ds_dir) or ds.startswith('_'):
            continue
        for sample in sorted(os.listdir(ds_dir)):
            if '_few_' in sample or '_cross_' in sample or '_directed' in sample:
                continue
            sample_dir = os.path.join(ds_dir, sample)
            if not os.path.exists(os.path.join(sample_dir, 'features.npz')):
                continue
            # 检查是否有 L-R 拆分的邻接矩阵
            if (os.path.exists(os.path.join(sample_dir, 'adjacency_train_lr.npz')) and
                os.path.exists(os.path.join(sample_dir, 'adjacency_test_lr.npz'))):
                samples[sample] = (ds, sample_dir)

    target = args.samples.split(',') if args.samples else list(samples.keys())
    valid = [(s, samples[s]) for s in target if s in samples]

    if not valid:
        print("No samples with L-R split adjacency found!")
        print("Run: python benchmark/prepare_directed_cci.py first")
        print(f"Available: {list(samples.keys())}")
        return

    print(f"Preparing Directed CCI Benchmark Splits (L-R Split)")
    print(f"  Samples: {[s for s, _ in valid]}")
    print()

    stats = {}
    for sample_name, (ds_name, split_dir) in valid:
        print(f"{sample_name} ({ds_name}):")
        output_dir = os.path.join(SPLITS_DIR, ds_name, f'{sample_name}{DIRECTED_SUFFIX}')
        try:
            stat = prepare_directed_split(split_dir, output_dir)
            stats[sample_name] = stat
        except Exception as e:
            print(f"  ❌ 失败: {e}")
            import traceback
            traceback.print_exc()
        print()

    print(f"\n{'='*60}")
    print("Summary: Directed CCI Splits (L-R Split)")
    print(f"{'='*60}")
    print(f"{'Sample':<22} {'Cells':>6} {'Train':>8} {'Val':>6} {'Test':>6} "
          f"{'密度':>7} {'LR重叠排除':>10}")
    print("-" * 75)
    for s, st in sorted(stats.items()):
        print(f"{s:<22} {st['n_cells']:>6} {st['n_train']:>8} {st['n_val']:>6} "
              f"{st['n_test']:>6} {st['density_full']*100:>6.1f}% "
              f"{st['overlap_removed']:>10}")
    print(f"\nOutput: {SPLITS_DIR}/<dataset>/<sample>_directed/")


if __name__ == '__main__':
    main()
