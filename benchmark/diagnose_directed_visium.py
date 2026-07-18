"""
diagnose_directed_visium.py — Visium 有向 CCI 退化诊断 + 数据泄露检查
======================================================================
系统检查：
1. 数据质量：密度、不对称度、L-R 覆盖
2. 数据泄露：train/test 边重叠检查
3. 模型行为：val vs test gap, 过拟合检测
4. 与 MERFISH 对比：找出差异根源
"""
import os
import sys
import io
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

from benchmark.config import SPLITS_DIR, RESULTS_DIR


def analyze_sample(name, split_dir, result_dir=None):
    """全面诊断单个样本。"""
    print(f"\n{'='*70}")
    print(f"  诊断: {name}")
    print(f"{'='*70}")

    # ===== 1. 数据质量分析 =====
    print("\n--- 1. 数据质量 ---")
    feat = np.load(os.path.join(split_dir, 'features.npz'), allow_pickle=True)
    split = np.load(os.path.join(split_dir, 'split.npz'), allow_pickle=True)

    expression = feat['expression']
    gene_names = feat['gene_names']
    N = expression.shape[0]
    G = len(gene_names)

    train_edges = split['train_edges_pos']
    test_edges = split['test_edges_pos']
    val_edges = split['val_edges_pos']
    test_neg = split['test_edges_neg']
    val_neg = split['val_edges_neg']
    is_directed = bool(split.get('is_directed', np.array([False])).item())

    print(f"  细胞数: {N}, 基因数: {G}")
    print(f"  有向: {is_directed}")
    print(f"  边数: train={len(train_edges)}, val={len(val_edges)}, test={len(test_edges)}")
    density = len(train_edges) / (N * (N - 1))
    print(f"  训练密度: {density*100:.2f}%")

    # 不对称度分析
    train_set = set((int(e[0]), int(e[1])) for e in train_edges)
    sym_count = sum(1 for e in train_edges if (int(e[1]), int(e[0])) in train_set)
    asym_count = len(train_edges) - sym_count
    print(f"  训练边: 对称={sym_count}, 不对称={asym_count} ({(1-sym_count/len(train_edges))*100:.1f}%)")

    # L-R 覆盖
    lr_path = os.path.join(split_dir, 'lr_pairs.csv')
    if os.path.exists(lr_path):
        import pandas as pd
        lr_df = pd.read_csv(lr_path)
        n_lr = len(lr_df)
        gene_set = set(gene_names)
        valid_count = 0
        for _, row in lr_df.iterrows():
            pair = str(row['lr_pair'])
            if '_' in pair:
                g1, g2 = pair.split('_', 1)
                if g1 in gene_set and g2 in gene_set:
                    valid_count += 1
        print(f"  L-R 覆盖: {valid_count}/{n_lr} ({valid_count/n_lr*100:.1f}%)")

    # Expression statistics
    nonzero_genes = (expression > 0).sum(axis=0)
    print(f"  表达统计: nonzero genes median={np.median(nonzero_genes):.0f}, "
          f"mean={nonzero_genes.mean():.1f}, "
          f"<10 cells={sum(nonzero_genes < 10)}")

    # ===== 2. 数据泄露检查 =====
    print("\n--- 2. 数据泄露检查 ---")
    test_set = set((int(e[0]), int(e[1])) for e in test_edges)
    val_set = set((int(e[0]), int(e[1])) for e in val_edges)

    # Check train/test overlap
    overlap_train_test = train_set & test_set
    overlap_train_val = train_set & val_set
    overlap_val_test = val_set & test_set

    # Check reverse edges (i→j in train, j→i in test — this IS leakage for directed)
    reverse_in_test = set()
    for e in train_edges:
        rev = (int(e[1]), int(e[0]))
        if rev in test_set:
            reverse_in_test.add(rev)
    reverse_in_val = set()
    for e in train_edges:
        rev = (int(e[1]), int(e[0]))
        if rev in val_set:
            reverse_in_val.add(rev)

    print(f"  Train∩Test 直接重叠: {len(overlap_train_test)} 边 {'🔴 泄露!' if len(overlap_train_test) > 0 else '✅ 正常'}")
    print(f"  Train∩Val  直接重叠: {len(overlap_train_val)} 边 {'🔴 泄露!' if len(overlap_train_val) > 0 else '✅ 正常'}")
    print(f"  Val∩Test   直接重叠: {len(overlap_val_test)} 边 {'⚠️' if len(overlap_val_test) > 0 else '✅'}")
    print(f"  Train 反向边在 Test: {len(reverse_in_test)} ({len(reverse_in_test)/len(train_edges)*100:.2f}%)")
    print(f"  Train 反向边在 Val:  {len(reverse_in_val)} ({len(reverse_in_val)/len(train_edges)*100:.2f}%)")

    # Check if test edges form symmetric pairs (leakage through symmetry assumption)
    test_sym = sum(1 for e in test_edges if (int(e[1]), int(e[0])) in test_set)
    print(f"  Test 边对称对: {test_sym}/{len(test_edges)} = {test_sym/len(test_edges)*100:.1f}% "
          f"{'⚠️ 大部分对称=无向数据混入' if test_sym/len(test_edges) > 0.8 else '✅ 正常有向'}")

    # ===== 3. 负样本质量 =====
    print("\n--- 3. 负样本质量 ---")
    test_neg_set = set((int(e[0]), int(e[1])) for e in test_neg)
    neg_in_train = test_neg_set & train_set
    neg_reverse_in_train = set()
    for e in test_neg:
        if (int(e[1]), int(e[0])) in train_set:
            neg_reverse_in_train.add((int(e[1]), int(e[0])))

    print(f"  测试负样本在训练中(直接): {len(neg_in_train)} {'🔴 泄露!' if len(neg_in_train) > 0 else '✅'}")
    print(f"  测试负样本反向在训练中: {len(neg_reverse_in_train)} "
          f"{'⚠️ 反向边是负样本但正向是正样本' if len(neg_reverse_in_train) > 0 else '✅'}")

    # ===== 4. 连续邻接矩阵分析 =====
    print("\n--- 4. 连续值分析 ---")
    cont_path = os.path.join(split_dir, 'adjacency_directed_continuous.csv')
    if os.path.exists(cont_path):
        import pandas as pd
        adj_cont = pd.read_csv(cont_path).values
        nonzero_frac = (adj_cont > 0).mean()
        print(f"  连续值非零比例: {nonzero_frac*100:.2f}%")
        print(f"  连续值统计: min={adj_cont[adj_cont>0].min():.6f}, "
              f"median={np.median(adj_cont[adj_cont>0]):.6f}, "
              f"max={adj_cont.max():.6f}")
        print(f"  连续值 90pct={np.percentile(adj_cont[adj_cont>0], 90):.6f}")

    # ===== 5. 模型结果分析 =====
    if result_dir:
        print("\n--- 5. 模型结果 ---")
        metrics_file = os.path.join(result_dir, 'metrics.json')
        runtime_file = os.path.join(result_dir, 'runtime.json')
        if os.path.exists(metrics_file):
            with open(metrics_file) as f:
                metrics = json.load(f)
            with open(runtime_file) as f:
                runtime = json.load(f)
            print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
            print(f"  AP: {metrics['average_precision']:.4f}")
            print(f"  P@10: {metrics.get('precision_at_10', 'N/A')}")
            print(f"  最佳验证 ROC: {runtime.get('best_val_roc', 'N/A')}")
            print(f"  训练时间: {runtime.get('wall_clock_seconds', 0):.0f}s")

            # Overfitting check
            if 'best_val_roc' in runtime:
                val_roc = runtime['best_val_roc']
                test_roc = metrics['roc_auc']
                gap = val_roc - test_roc
                print(f"  Val-Test gap: {gap:+.4f} {'⚠️ 过拟合' if gap > 0.1 else '✅ 正常'}")

    return {
        'name': name, 'N': N, 'G': G,
        'density': density, 'asym_frac': 1 - sym_count/len(train_edges),
        'overlap_tt': len(overlap_train_test),
        'reverse_test': len(reverse_in_test),
    }


def main():
    # 所有有向样本
    samples = {
        'GSM4797916_A1': 'GSE158704',
        'GSM4797917_A2': 'GSE158704',
        'GSM4797918_A3': 'GSE158704',
        'GSM4797919_A4': 'GSE158704',
        'GSM9040999_square': 'GSE299573',
    }

    all_stats = {}
    for name, ds in samples.items():
        split_dir = os.path.join(SPLITS_DIR, ds, f'{name}_directed')
        result_dir = os.path.join(RESULTS_DIR, '_directed', name, 'spacomnet')
        if os.path.exists(os.path.join(split_dir, 'split.npz')):
            stats = analyze_sample(name, split_dir, result_dir)
            all_stats[name] = stats

    # ===== 6. 对比总结 =====
    print(f"\n{'='*70}")
    print("  对比总结")
    print(f"{'='*70}")
    print(f"{'Sample':<22} {'N':>6} {'G':>7} {'Density':>8} {'Asym%':>7} "
          f"{'T∩T':>5} {'RevT':>5} {'ROC':>8} {'Val':>8}")
    print("-" * 80)
    for name, s in sorted(all_stats.items()):
        roc = 0
        val = 0
        rd = os.path.join(RESULTS_DIR, '_directed', name, 'spacomnet', 'metrics.json')
        if os.path.exists(rd):
            with open(rd) as f: m = json.load(f)
            roc = m['roc_auc']
        rd2 = os.path.join(RESULTS_DIR, '_directed', name, 'spacomnet', 'runtime.json')
        if os.path.exists(rd2):
            with open(rd2) as f: r = json.load(f)
            val = r.get('best_val_roc', 0)
        print(f"{name:<22} {s['N']:>6} {s['G']:>7} {s['density']*100:>7.1f}% "
              f"{s['asym_frac']*100:>6.1f}% {s['overlap_tt']:>5} {s['reverse_test']:>5} "
              f"{roc:>8.4f} {val:>8.4f}")

    # 关键差异分析
    print(f"\n{'='*70}")
    print("  Visium vs MERFISH 关键差异")
    print(f"{'='*70}")
    vis = all_stats.get('GSM9040999_square')
    merfish = [s for n, s in all_stats.items() if n != 'GSM9040999_square']
    if vis and merfish:
        print(f"  密度: Visium={vis['density']*100:.1f}% vs "
              f"MERFISH mean={np.mean([s['density'] for s in merfish])*100:.1f}%")
        print(f"  基因数: Visium={vis['G']} vs MERFISH={merfish[0]['G']}")
        print(f"  细胞数: Visium={vis['N']} vs MERFISH mean={np.mean([s['N'] for s in merfish]):.0f}")
        print(f"  不对称度: Visium={vis['asym_frac']*100:.1f}% vs "
              f"MERFISH mean={np.mean([s['asym_frac'] for s in merfish])*100:.1f}%")

        # Hypothesis
        print(f"\n  退化假设:")
        if vis['density'] < np.mean([s['density'] for s in merfish]):
            print(f"  🔴 低密度 (4.3% vs 10%) → 训练信号弱 2.3x → 模型欠拟合")
        if vis['G'] < merfish[0]['G']:
            print(f"  🟡 基因少 (18K vs 33K) → L-R 覆盖可能不够丰富")
        roc_gap = (vis.get('roc', 0) if hasattr(vis, 'roc') else 0) - np.mean([s.get('roc', 0) if hasattr(s, 'roc') else 0 for s in merfish])


if __name__ == '__main__':
    main()
