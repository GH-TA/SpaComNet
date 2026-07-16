"""
evaluate_cross_cell_type.py — 跨细胞类型通讯评估
===================================================
读取已有模型预测，只评估不同细胞类型之间的边，生成对比表。

用法:
    python benchmark/evaluate_cross_cell_type.py
    python benchmark/evaluate_cross_cell_type.py --chart
"""
import os
import sys
import io
import json
import argparse
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from sklearn.metrics import roc_auc_score, average_precision_score
from benchmark.config import SPLITS_DIR, RESULTS_DIR
from benchmark.utils import load_split

ANNOTATIONS_DIR = os.path.join(ROOT, 'benchmark_splits', '_cell_types')
REPORTS_DIR = os.path.join(ROOT, 'benchmark_reports')


def load_cell_types(sample_name):
    """加载预计算的细胞类型标注。"""
    path = os.path.join(ANNOTATIONS_DIR, f'{sample_name}_clusters.npy')
    if os.path.exists(path):
        return np.load(path)
    return None


def filter_cross_type_edges(edges, cell_types):
    """
    过滤边：只保留不同细胞类型之间的边。

    Args:
        edges: [E, 2] 边索引数组
        cell_types: [N] 每个细胞的 cluster ID

    Returns:
        filtered: [E', 2] 过滤后的边
        mask: [E] boolean mask
        kept_ratio: float 保留比例
    """
    if edges is None or len(edges) == 0:
        return edges, np.array([], dtype=bool), 0.0

    src_types = cell_types[edges[:, 0]]
    dst_types = cell_types[edges[:, 1]]
    cross_mask = src_types != dst_types
    kept_ratio = cross_mask.mean()
    return edges[cross_mask], cross_mask, kept_ratio


def compute_metrics_filtered(edges_pos, edges_neg, pred_matrix, cell_types=None):
    """
    计算指标，可选跨类型过滤。

    Args:
        edges_pos, edges_neg: 边索引
        pred_matrix: [N, N] 预测分数矩阵
        cell_types: [N] 可选, 如果提供则只评估跨类型边

    Returns:
        metrics dict + 过滤统计
    """
    N_pos_orig = len(edges_pos)
    N_neg_orig = len(edges_neg)

    if cell_types is not None:
        pos_filtered, _, pos_ratio = filter_cross_type_edges(edges_pos, cell_types)
        neg_filtered, _, neg_ratio = filter_cross_type_edges(edges_neg, cell_types)
        filter_info = {
            'pos_kept_ratio': round(float(pos_ratio), 3),
            'neg_kept_ratio': round(float(neg_ratio), 3),
            'n_pos_orig': N_pos_orig,
            'n_neg_orig': N_neg_orig,
            'n_pos_filtered': len(pos_filtered),
            'n_neg_filtered': len(neg_filtered),
        }
    else:
        pos_filtered = edges_pos
        neg_filtered = edges_neg
        filter_info = {'n_pos_orig': N_pos_orig, 'n_neg_orig': N_neg_orig}

    if len(pos_filtered) == 0 or len(neg_filtered) == 0:
        return {'roc_auc': 0.5, 'average_precision': 0.0}, filter_info

    # Extract scores
    scores_pos = np.array([pred_matrix[e[0], e[1]] for e in pos_filtered])
    scores_neg = np.array([pred_matrix[e[0], e[1]] for e in neg_filtered])

    scores = np.concatenate([scores_pos, scores_neg])
    labels = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])

    if np.any(np.isnan(scores)) or np.any(np.isinf(scores)):
        scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)

    try:
        roc_auc = roc_auc_score(labels, scores)
    except ValueError:
        roc_auc = 0.5

    try:
        ap = average_precision_score(labels, scores)
    except ValueError:
        ap = 0.0

    metrics = {
        'roc_auc': round(float(roc_auc), 4),
        'average_precision': round(float(ap), 4),
    }

    # Precision@K
    for k in (10, 50, 100):
        if k <= len(scores):
            top_k_idx = np.argsort(scores)[-k:]
            pk = labels[top_k_idx].mean()
        else:
            pk = labels.mean()
        metrics[f'precision_at_{k}'] = round(float(pk), 4)

    return metrics, filter_info


def discover_benchmark_results(results_dir=None):
    """
    发现所有 benchmark 结果。支持两种目录结构：
      - results_dir/dataset/sample/method/  (主要格式)
      - results_dir/sample/method/          (备用格式)

    Returns:
        dict: {sample: {method: result_dir}}
    """
    if results_dir is None:
        results_dir = RESULTS_DIR

    data = defaultdict(dict)
    if not os.path.exists(results_dir):
        return data

    for item in os.listdir(results_dir):
        # Skip special dirs
        if item.startswith('_') or item.startswith('.'):
            continue

        item_dir = os.path.join(results_dir, item)
        if not os.path.isdir(item_dir):
            continue

        sub_items = os.listdir(item_dir)

        # Detect structure: check if a subdir contains a metrics.json directly
        any_method = False
        for s in sub_items:
            s_dir = os.path.join(item_dir, s)
            if os.path.isdir(s_dir) and os.path.exists(os.path.join(s_dir, 'metrics.json')):
                any_method = True
                break

        if any_method:
            # Structure: results_dir/sample/method/
            for method in sub_items:
                method_dir = os.path.join(item_dir, method)
                if os.path.isdir(method_dir) and os.path.exists(os.path.join(method_dir, 'metrics.json')):
                    data[item][method] = method_dir
        else:
            # Structure: results_dir/dataset/sample/method/
            for sample in sub_items:
                sample_dir = os.path.join(item_dir, sample)
                if not os.path.isdir(sample_dir):
                    continue
                for method in os.listdir(sample_dir):
                    method_dir = os.path.join(sample_dir, method)
                    if os.path.isdir(method_dir) and os.path.exists(os.path.join(method_dir, 'metrics.json')):
                        data[sample][method] = method_dir

    return data


def load_predictions(result_dir):
    """加载预测矩阵或边分数。支持多种 key 名称。

    Returns:
        (pred_matrix, scores_pos, scores_neg, test_edges_pos, test_edges_neg)
        其中 pred_matrix 可能为 None（当方法不保存全矩阵时）。
    """
    pred_path = os.path.join(result_dir, 'predictions.npz')
    if not os.path.exists(pred_path):
        return None, None, None, None, None

    data = np.load(pred_path, allow_pickle=True)

    # Try to load full prediction matrix
    pred_matrix = None
    for key in ['adj_pred', 'adj_predicted', 'comm_matrix', 'pred_matrix', 'adj']:
        if key in data:
            pred_matrix = data[key]
            break

    # Edge-level scores (fallback for methods without full matrix)
    scores_pos = None
    scores_neg = None
    if 'scores_pos' in data:
        scores_pos = data['scores_pos']
    if 'scores_neg' in data:
        scores_neg = data['scores_neg']

    # Edge indices
    test_edges_pos = None
    test_edges_neg = None
    if 'test_edges_pos' in data:
        test_edges_pos = data['test_edges_pos']
    if 'test_edges_neg' in data:
        test_edges_neg = data['test_edges_neg']

    return pred_matrix, scores_pos, scores_neg, test_edges_pos, test_edges_neg


def load_original_metrics(result_dir):
    """加载原始 metrics.json。"""
    metrics_path = os.path.join(result_dir, 'metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            return json.load(f)
    return {}


def main():
    parser = argparse.ArgumentParser(description='Cross-Cell-Type CCI Evaluation')
    parser.add_argument('--chart', action='store_true', help='Generate comparison chart')
    parser.add_argument('--results-dir', type=str, default=None,
                        help='Benchmark results dir (default: benchmark_results/)')
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated datasets, e.g., GSE158704,GSE299573')
    args = parser.parse_args()

    # Discover results
    print("Discovering benchmark results...")
    benchmark_data = discover_benchmark_results(args.results_dir)
    if not benchmark_data:
        print("No benchmark results found!")
        return

    # Build sample→split_dir mapping
    sample_splits = {}
    sample_datasets = {}
    for ds in os.listdir(SPLITS_DIR):
        ds_dir = os.path.join(SPLITS_DIR, ds)
        if not os.path.isdir(ds_dir) or ds.startswith('_'):
            continue
        for sample in os.listdir(ds_dir):
            sample_dir = os.path.join(ds_dir, sample)
            if '_few_' in sample:
                continue
            if os.path.exists(os.path.join(sample_dir, 'split.npz')):
                sample_splits[sample] = sample_dir
                sample_datasets[sample] = ds

    # Filter by dataset if specified
    if args.datasets:
        target_datasets = set(args.datasets.split(','))
        benchmark_data = {
            k: v for k, v in benchmark_data.items()
            if sample_datasets.get(k) in target_datasets
        }

    # Results collection
    # {method: {sample: {'original_roc': ..., 'cross_type_roc': ..., 'n_cross_pos': ...}}}
    all_results = defaultdict(dict)
    sample_stats = {}

    for sample_name, methods in sorted(benchmark_data.items()):
        # Load cell types
        cell_types = load_cell_types(sample_name)
        if cell_types is None:
            print(f"  {sample_name}: SKIP — no cell type annotations (run annotate_cell_types.py first)")
            continue

        # Load split for edge info
        split_dir = sample_splits.get(sample_name)
        if split_dir is None:
            print(f"  {sample_name}: SKIP — no split found")
            continue

        split = load_split(split_dir)
        test_pos = split['test_edges_pos']
        test_neg = split['test_edges_neg']

        # Compute cross-type ratios
        pos_cross_mask = cell_types[test_pos[:, 0]] != cell_types[test_pos[:, 1]]
        neg_cross_mask = cell_types[test_neg[:, 0]] != cell_types[test_neg[:, 1]]
        n_clusters = len(np.unique(cell_types))

        sample_stats[sample_name] = {
            'n_cells': len(cell_types),
            'n_clusters': n_clusters,
            'n_pos_total': len(test_pos),
            'n_pos_cross': int(pos_cross_mask.sum()),
            'cross_pos_ratio': round(float(pos_cross_mask.mean()), 3),
            'cross_neg_ratio': round(float(neg_cross_mask.mean()), 3),
        }

        print(f"\n{sample_name} ({sample_datasets.get(sample_name, '?')}): "
              f"{sample_stats[sample_name]['n_cells']} cells, "
              f"{n_clusters} clusters, "
              f"{sample_stats[sample_name]['cross_pos_ratio']:.1%} cross-type pos edges")

        for method, result_dir in sorted(methods.items()):
            pred_matrix, scores_pos, scores_neg, pred_edges_pos, pred_edges_neg = load_predictions(result_dir)
            if pred_matrix is None and scores_pos is None:
                continue

            # Original metrics
            orig_metrics = load_original_metrics(result_dir)

            # Cross-type metrics — two code paths
            if pred_matrix is not None:
                # Full matrix available: use standard filtering
                cross_metrics, filter_info = compute_metrics_filtered(
                    test_pos, test_neg, pred_matrix, cell_types
                )
                n_cross_pos = filter_info.get('n_pos_filtered', 0)
            else:
                # Edge scores only: filter edges + scores together
                edges_pos_src = cell_types[test_pos[:, 0]] if pred_edges_pos is None else cell_types[pred_edges_pos[:, 0]]
                edges_pos_dst = cell_types[test_pos[:, 1]] if pred_edges_pos is None else cell_types[pred_edges_pos[:, 1]]
                edges_neg_src = cell_types[test_neg[:, 0]] if pred_edges_neg is None else cell_types[pred_edges_neg[:, 0]]
                edges_neg_dst = cell_types[test_neg[:, 1]] if pred_edges_neg is None else cell_types[pred_edges_neg[:, 1]]

                pos_cross = edges_pos_src != edges_pos_dst
                neg_cross = edges_neg_src != edges_neg_dst

                scores_f = np.concatenate([scores_pos[pos_cross], scores_neg[neg_cross]])
                labels_f = np.concatenate([np.ones(pos_cross.sum()), np.zeros(neg_cross.sum())])

                if len(scores_f) == 0:
                    cross_metrics = {'roc_auc': 0.5, 'average_precision': 0.0}
                else:
                    try:
                        roc = roc_auc_score(labels_f, scores_f)
                    except ValueError:
                        roc = 0.5
                    try:
                        ap = average_precision_score(labels_f, scores_f)
                    except ValueError:
                        ap = 0.0
                    cross_metrics = {
                        'roc_auc': round(float(roc), 4),
                        'average_precision': round(float(ap), 4),
                    }
                n_cross_pos = int(pos_cross.sum())

            all_results[method][sample_name] = {
                'original_roc': orig_metrics.get('roc_auc', 0.5),
                'cross_type_roc': cross_metrics['roc_auc'],
                'original_ap': orig_metrics.get('average_precision', 0),
                'cross_type_ap': cross_metrics['average_precision'],
                'n_cross_pos': n_cross_pos,
            }

    # ═══════════════════════════════════════════════
    # Print comparison table
    # ═══════════════════════════════════════════════
    if not all_results:
        print("\nNo results to compare!")
        return

    print(f"\n{'='*80}")
    print("Cross-Cell-Type CCI Results")
    print(f"{'='*80}")

    # Compute averages
    methods_avg = {}
    for method, samples in all_results.items():
        orig_vals = [s['original_roc'] for s in samples.values()]
        cross_vals = [s['cross_type_roc'] for s in samples.values()]
        delta_vals = [c - o for c, o in zip(cross_vals, orig_vals)]
        methods_avg[method] = {
            'orig': np.mean(orig_vals),
            'cross': np.mean(cross_vals),
            'delta': np.mean(delta_vals),
        }

    # Per-sample table
    for sample_name in sorted(sample_stats.keys()):
        st = sample_stats[sample_name]
        print(f"\n--- {sample_name} ({st['n_cells']} cells, {st['n_clusters']} clusters, "
              f"{st['cross_pos_ratio']:.1%} cross-type) ---")
        print(f"{'Method':<16} {'Original':>10} {'Cross-Type':>10} {'Delta':>8}")
        print("-" * 46)

        for method in sorted(all_results.keys()):
            if sample_name in all_results[method]:
                r = all_results[method][sample_name]
                delta = r['cross_type_roc'] - r['original_roc']
                print(f"{method:<16} {r['original_roc']:>10.4f} {r['cross_type_roc']:>10.4f} {delta:>+8.4f}")

    # Summary table
    print(f"\n{'='*80}")
    print("SUMMARY — Average across all samples")
    print(f"{'='*80}")
    print(f"{'Method':<16} {'Original':>10} {'Cross-Type':>10} {'Delta':>8} {'Degradation'}")
    print("-" * 60)

    for method in sorted(methods_avg.keys(), key=lambda m: methods_avg[m]['delta']):
        avg = methods_avg[method]
        degradation = abs(avg['delta']) / avg['orig'] * 100 if avg['orig'] > 0.5 else 0
        print(f"{method:<16} {avg['orig']:>10.4f} {avg['cross']:>10.4f} "
              f"{avg['delta']:>+8.4f} {degradation:>7.1f}%")

    # Paper-ready summary
    print(f"\n{'='*80}")
    print("PAPER TABLE")
    print(f"{'='*80}")
    for method in sorted(methods_avg.keys(), key=lambda m: methods_avg[m]['cross'], reverse=True):
        avg = methods_avg[method]
        print(f"  {method:<16} & {avg['orig']:.4f} & {avg['cross']:.4f} & {avg['delta']:+.4f} \\\\")

    # Generate chart
    if args.chart:
        generate_cross_type_chart(all_results, methods_avg)


def generate_cross_type_chart(all_results, methods_avg):
    """生成原始 vs 跨类型 ROC 散点对比图。"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping chart.")
        return

    os.makedirs(REPORTS_DIR, exist_ok=True)

    colors = {
        'spacomnet': '#E74C3C',
        'spatial_gcn': '#3498DB',
        'xgboost': '#2ECC71',
        'image_gcn': '#9B59B6',
        'gcng': '#F39C12',
        'spatial_gat': '#E67E22',
        'deeplinc': '#1ABC9C',
    }

    methods = sorted(methods_avg.keys(), key=lambda m: methods_avg[m]['cross'], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Plot 1: Scatter — original vs cross-type per sample
    ax = axes[0]
    for method in methods:
        color = colors.get(method, '#95A5A6')
        label = {
            'spacomnet': 'SpaComNet',
            'spatial_gcn': 'SpatialGCN',
            'xgboost': 'XGBoost',
            'image_gcn': 'ImageGCN',
            'gcng': 'GCNG',
            'spatial_gat': 'SpatialGAT',
            'deeplinc': 'DeepLinc',
        }.get(method, method)

        xs, ys = [], []
        for sample, r in all_results[method].items():
            xs.append(r['original_roc'])
            ys.append(r['cross_type_roc'])

        if xs:
            ax.scatter(xs, ys, c=color, label=label, s=60, alpha=0.8, edgecolors='white', linewidth=0.5)

    # Diagonal line
    lims = [0.45, 1.02]
    ax.plot(lims, lims, 'k--', alpha=0.3, linewidth=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Original ROC-AUC (all edges)', fontsize=11)
    ax.set_ylabel('Cross-Type ROC-AUC (different clusters)', fontsize=11)
    ax.set_title('Cross-Cell-Type Communication\nAll Samples', fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    # Plot 2: Bar chart — degradation
    ax = axes[1]
    method_labels = []
    orig_bars = []
    cross_bars = []
    for method in methods:
        avg = methods_avg[method]
        label_name = {
            'spacomnet': 'SpaComNet',
            'spatial_gcn': 'SpatialGCN',
            'xgboost': 'XGBoost',
            'image_gcn': 'ImageGCN',
            'gcng': 'GCNG',
            'spatial_gat': 'SpatialGAT',
            'deeplinc': 'DeepLinc',
        }.get(method, method)
        method_labels.append(label_name)
        orig_bars.append(avg['orig'])
        cross_bars.append(avg['cross'])

    x = np.arange(len(methods))
    width = 0.35

    bars1 = ax.bar(x - width/2, orig_bars, width, label='Original (all edges)',
                   color='#BDC3C7', edgecolor='white')
    bars2 = ax.bar(x + width/2, cross_bars, width, label='Cross-Type only',
                   color='#3498DB', edgecolor='white')

    # Add delta annotations
    for i, method in enumerate(methods):
        delta = methods_avg[method]['delta']
        ax.annotate(f'{delta:+.3f}', (x[i], cross_bars[i]),
                    textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold',
                    color='red' if delta < -0.02 else 'green')

    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('ROC-AUC', fontsize=11)
    ax.set_title('Original vs Cross-Type ROC-AUC\nAverage Across Samples', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    chart_path = os.path.join(REPORTS_DIR, 'cross_cell_type.png')
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nChart saved: {chart_path}")


if __name__ == '__main__':
    main()
