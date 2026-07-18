"""
compare_directed_benchmark.py — 有向 CCI Benchmark 结果对比
=============================================================
对比有向 vs 无向模型在同一数据上的表现。

用法:
    python benchmark/compare_directed_benchmark.py
    python benchmark/compare_directed_benchmark.py --chart --html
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

from benchmark.config import RESULTS_DIR, REPORTS_DIR

DIRECTED_RESULTS = os.path.join(RESULTS_DIR, '_directed')
UNDIRECTED_RESULTS = RESULTS_DIR  # standard benchmark results


def collect_directed_results(base_dir=None):
    """收集有向 benchmark 结果。"""
    if base_dir is None:
        base_dir = DIRECTED_RESULTS
    if not os.path.exists(base_dir):
        return []

    rows = []
    for sample_name in sorted(os.listdir(base_dir)):
        sample_dir = os.path.join(base_dir, sample_name)
        if not os.path.isdir(sample_dir):
            continue

        for method_name in sorted(os.listdir(sample_dir)):
            method_dir = os.path.join(sample_dir, method_name)
            metrics_file = os.path.join(method_dir, 'metrics.json')

            if not os.path.exists(metrics_file):
                continue

            with open(metrics_file, 'r') as f:
                metrics = json.load(f)

            runtime_file = os.path.join(method_dir, 'runtime.json')
            runtime = {}
            if os.path.exists(runtime_file):
                with open(runtime_file, 'r') as f:
                    runtime = json.load(f)

            rows.append({
                'sample': sample_name,
                'method': method_name,
                **metrics,
                'wall_clock_s': runtime.get('wall_clock_seconds', 0),
                'version': runtime.get('method_version', ''),
            })
    return rows


def collect_undirected_results():
    """收集标准 benchmark 结果作为对比基线。"""
    rows = []
    if not os.path.exists(UNDIRECTED_RESULTS):
        return rows

    for dataset_name in sorted(os.listdir(UNDIRECTED_RESULTS)):
        dataset_dir = os.path.join(UNDIRECTED_RESULTS, dataset_name)
        if not os.path.isdir(dataset_dir) or dataset_name.startswith('_'):
            continue

        for sample_name in sorted(os.listdir(dataset_dir)):
            sample_dir = os.path.join(dataset_dir, sample_name)
            if not os.path.isdir(sample_dir):
                continue

            # Only include methods also in directed benchmark
            for method_name in ['spacomnet', 'xgboost']:
                method_dir = os.path.join(sample_dir, method_name)
                metrics_file = os.path.join(method_dir, 'metrics.json')
                if os.path.exists(metrics_file):
                    with open(metrics_file, 'r') as f:
                        metrics = json.load(f)
                    rows.append({
                        'sample': sample_name,
                        'method': f'{method_name} (undirected)',
                        **metrics,
                    })
    return rows


def print_comparison(directed_rows, undirected_rows):
    """打印有向 vs 无向对比表。"""
    if not directed_rows:
        print("No directed results found!")
        return

    # Group by method
    by_method_d = defaultdict(list)
    for r in directed_rows:
        by_method_d[r['method']].append(r)

    samples = sorted(set(r['sample'] for r in directed_rows))
    methods_d = sorted(by_method_d.keys())

    print("\n" + "=" * 80)
    print("Directed CCI Benchmark Results")
    print("Ground Truth: Ligand-Receptor based (asymmetric)")
    print("=" * 80)

    # ROC-AUC table
    print(f"\n{'Method':<22}", end="")
    for s in samples:
        short = s.replace('GSM4797916_', 'A1_').replace('GSM4797917_', 'A2_') \
                  .replace('GSM4797918_', 'A3_').replace('GSM4797919_', 'A4_') \
                  .replace('GSM9040999_', 'Vis_')
        print(f" {short:>10}", end="")
    print(f" {'Mean':>10}")
    print("-" * (22 + 11 * len(samples) + 11))

    for method in methods_d:
        method_rows = by_method_d[method]
        print(f"{method:<22}", end="")
        rocs = []
        for s in samples:
            vals = [r['roc_auc'] for r in method_rows if r['sample'] == s]
            if vals:
                val = np.mean(vals)
                print(f" {val:>10.4f}", end="")
                rocs.append(val)
            else:
                print(f" {'—':>10}", end="")
        if rocs:
            print(f" {np.mean(rocs):>10.4f}")
        else:
            print()

    # Comparison with undirected
    if undirected_rows:
        print(f"\n{'='*80}")
        print("Directed vs Undirected Comparison")
        print(f"{'='*80}")
        print(f"{'Sample':<25} {'Method':<15} {'Undirected':>12} {'→ Directed':>12} {'Δ':>10}")
        print("-" * 75)

        by_sample_u = defaultdict(lambda: defaultdict(dict))
        for r in undirected_rows:
            m = r['method'].replace(' (undirected)', '')
            by_sample_u[r['sample']][m] = r['roc_auc']

        for s in samples:
            for method in methods_d:
                d_vals = [r['roc_auc'] for r in directed_rows
                          if r['sample'] == s and r['method'] == method]
                u_val = by_sample_u.get(s, {}).get(method, None)
                if d_vals and u_val is not None:
                    d_val = np.mean(d_vals)
                    delta = d_val - u_val
                    sign = '+' if delta > 0 else ''
                    print(f"{s:<25} {method:<15} {u_val:>12.4f} {d_val:>12.4f} "
                          f"{sign}{delta:>9.4f}")

    # AP table
    print(f"\n{'='*80}")
    print("Average Precision (AP)")
    print(f"{'='*80}")
    print(f"{'Method':<22}", end="")
    for s in samples:
        short = s.replace('GSM4797916_', 'A1_').replace('GSM4797917_', 'A2_') \
                  .replace('GSM4797918_', 'A3_').replace('GSM4797919_', 'A4_') \
                  .replace('GSM9040999_', 'Vis_')
        print(f" {short:>10}", end="")
    print(f" {'Mean':>10}")
    print("-" * (22 + 11 * len(samples) + 11))

    for method in methods_d:
        method_rows = by_method_d[method]
        print(f"{method:<22}", end="")
        aps = []
        for s in samples:
            vals = [r.get('average_precision', 0) for r in method_rows if r['sample'] == s]
            if vals:
                val = np.mean(vals)
                print(f" {val:>10.4f}", end="")
                aps.append(val)
            else:
                print(f" {'—':>10}", end="")
        if aps:
            print(f" {np.mean(aps):>10.4f}")
        else:
            print()


def generate_chart(directed_rows, undirected_rows, output_dir=None):
    """生成有向 benchmark 对比柱状图。"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available.")
        return

    if output_dir is None:
        output_dir = REPORTS_DIR
    os.makedirs(output_dir, exist_ok=True)

    if not directed_rows:
        return

    samples = sorted(set(r['sample'] for r in directed_rows))
    methods_d = sorted(set(r['method'] for r in directed_rows))
    sample_labels = [s.replace('GSM4797916_', 'A1\n').replace('GSM4797917_', 'A2\n')
                      .replace('GSM4797918_', 'A3\n').replace('GSM4797919_', 'A4\n')
                      .replace('GSM9040999_', 'Visium\n') for s in samples]

    colors = {'spacomnet': '#E74C3C', 'xgboost': '#2ECC71',
              'spacomnet (undirected)': '#F1948A', 'xgboost (undirected)': '#82E0AA'}

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(samples))
    n_bars = len(methods_d) + (2 if undirected_rows else 0)
    width = 0.75 / n_bars

    for i, method in enumerate(methods_d):
        vals = []
        for s in samples:
            v = [r['roc_auc'] for r in directed_rows
                 if r['sample'] == s and r['method'] == method]
            vals.append(np.mean(v) if v else np.nan)

        color = colors.get(method, '#95A5A6')
        offset = (i - (n_bars - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=f'{method} (directed)',
                      color=color, edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=7)

    # Add undirected baseline
    offset_idx = len(methods_d)
    for method in methods_d:
        if method in ['spacomnet', 'xgboost']:
            vals = []
            for s in samples:
                v = [r['roc_auc'] for r in undirected_rows
                     if r['sample'] == s and r['method'] == f'{method} (undirected)']
                vals.append(np.mean(v) if v else np.nan)
            if any(not np.isnan(v) for v in vals):
                color = colors.get(f'{method} (undirected)', '#ccc')
                offset = (offset_idx - (n_bars - 1) / 2) * width
                bars = ax.bar(x + offset, vals, width,
                              label=f'{method} (undirected)',
                              color=color, edgecolor='white', linewidth=0.5,
                              alpha=0.6, hatch='//')
                offset_idx += 1

    ax.set_xticks(x)
    ax.set_xticklabels(sample_labels)
    ax.set_ylabel('ROC-AUC')
    ax.set_title('Directed vs Undirected CCI Benchmark\n(Ground Truth: L-R Pairs → Asymmetric)',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
    ax.axhline(y=0.50, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    chart_path = os.path.join(output_dir, 'directed_benchmark_chart.png')
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Chart saved: {chart_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Directed CCI Benchmark Results Comparison')
    parser.add_argument('--chart', action='store_true')
    parser.add_argument('--html', action='store_true')
    parser.add_argument('--csv', type=str, default=None)
    args = parser.parse_args()

    print("Collecting directed benchmark results...")
    directed_rows = collect_directed_results()
    undirected_rows = collect_undirected_results()

    if not directed_rows:
        print("No directed results found!")
        print(f"Expected: {DIRECTED_RESULTS}")
        print("Run: python benchmark/run_directed_benchmark.py --device cuda:0")
        return

    n_methods = len(set(r['method'] for r in directed_rows))
    n_samples = len(set(r['sample'] for r in directed_rows))
    print(f"Directed: {len(directed_rows)} results ({n_methods} methods × {n_samples} samples)")
    if undirected_rows:
        print(f"Undirected baseline: {len(undirected_rows)} results")

    print_comparison(directed_rows, undirected_rows)

    if args.chart or args.html:
        os.makedirs(REPORTS_DIR, exist_ok=True)

    if args.chart:
        print("\nGenerating charts...")
        generate_chart(directed_rows, undirected_rows, REPORTS_DIR)

    # Save CSV
    if directed_rows:
        csv_path = args.csv or os.path.join(REPORTS_DIR, 'directed_benchmark_summary.csv')
        import pandas as pd
        df = pd.DataFrame(directed_rows)
        df.to_csv(csv_path, index=False)
        print(f"CSV saved: {csv_path}")


if __name__ == '__main__':
    main()
