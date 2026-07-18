"""
compare_cross_region.py — 跨区域泛化 Benchmark 结果汇总
===========================================================
收集 benchmark_results/_cross_region/ 下的 metrics.json，生成对比表和图表。

跨区域任务: 按空间 X 坐标将细胞分为左右两半，训练在左半，测试在右半。
消息传递使用空间 k-NN 图（无 CCI 边泄露）。

用法:
    python benchmark/compare_cross_region.py               # 打印终端表格
    python benchmark/compare_cross_region.py --chart        # 生成图表
    python benchmark/compare_cross_region.py --html          # 生成HTML报告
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

CROSS_REGION_RESULTS = os.path.join(RESULTS_DIR, '_cross_region')


def collect_cross_region_results(base_dir=None):
    """收集所有跨区域结果。

    Returns:
        list[dict]: 每个结果一行，包含 sample, method, roc_auc, average_precision, etc.
    """
    if base_dir is None:
        base_dir = CROSS_REGION_RESULTS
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

            # Read runtime info if available
            runtime_file = os.path.join(method_dir, 'runtime.json')
            runtime = {}
            if os.path.exists(runtime_file):
                with open(runtime_file, 'r') as f:
                    runtime = json.load(f)

            # Try to read split stats for context
            split_stats = {}
            # Look for the corresponding cross_region split
            for ds_dir_name in ['GSE158704', 'GSE299573']:
                split_dir = os.path.join(
                    ROOT, 'benchmark_splits', ds_dir_name,
                    f'{sample_name}_cross_region')
                split_file = os.path.join(split_dir, 'split.npz')
                if os.path.exists(split_file):
                    try:
                        s = np.load(split_file, allow_pickle=True)
                        split_stats['n_train'] = len(s['train_edges_pos'])
                        split_stats['n_test'] = len(s['test_edges_pos'])
                        split_stats['n_left'] = int(s['n_left'])
                        split_stats['n_right'] = int(s['n_right'])
                    except Exception:
                        pass
                    break

            row = {
                'sample': sample_name,
                'method': method_name,
                **metrics,
                'wall_clock_s': runtime.get('wall_clock_seconds', 0),
                'version': runtime.get('method_version', ''),
                **split_stats,
            }
            rows.append(row)

    return rows


def print_table(rows):
    """打印终端汇总表。"""
    if not rows:
        print("No cross-region results found!")
        return

    # Group by method
    by_method = defaultdict(list)
    for r in rows:
        by_method[r['method']].append(r)

    samples = sorted(set(r['sample'] for r in rows))
    methods = sorted(by_method.keys())

    print("\n" + "=" * 80)
    print("Cross-Region Generalization Benchmark Results")
    print("Task: Train on LEFT region → Test on RIGHT region (spatial split by X median)")
    print("=" * 80)

    # ROC-AUC table
    print(f"\n{'Method':<15}", end="")
    for s in samples:
        # Shorten sample name
        short = s.replace('GSM4797916_', 'A1_').replace('GSM4797917_', 'A2_') \
                  .replace('GSM4797918_', 'A3_').replace('GSM4797919_', 'A4_') \
                  .replace('GSM9040999_', 'Vis_')
        print(f" {short:>10}", end="")
    print(f" {'Mean':>10}")
    print("-" * (15 + 11 * len(samples) + 11))

    for method in methods:
        method_rows = by_method[method]
        print(f"{method:<15}", end="")
        rocs = []
        for s in samples:
            sample_vals = [r['roc_auc'] for r in method_rows if r['sample'] == s]
            if sample_vals:
                val = np.mean(sample_vals)
                print(f" {val:>10.4f}", end="")
                rocs.append(val)
            else:
                print(f" {'—':>10}", end="")
        if rocs:
            print(f" {np.mean(rocs):>10.4f}")
        else:
            print(f" {'—':>10}")

    # Average Precision table (often more informative for cross-region)
    print(f"\n{'='*80}")
    print("Average Precision (AP)")
    print(f"{'='*80}")
    print(f"{'Method':<15}", end="")
    for s in samples:
        short = s.replace('GSM4797916_', 'A1_').replace('GSM4797917_', 'A2_') \
                  .replace('GSM4797918_', 'A3_').replace('GSM4797919_', 'A4_') \
                  .replace('GSM9040999_', 'Vis_')
        print(f" {short:>10}", end="")
    print(f" {'Mean':>10}")
    print("-" * (15 + 11 * len(samples) + 11))

    for method in methods:
        method_rows = by_method[method]
        print(f"{method:<15}", end="")
        aps = []
        for s in samples:
            sample_vals = [r.get('average_precision', 0) for r in method_rows if r['sample'] == s]
            if sample_vals:
                val = np.mean(sample_vals)
                print(f" {val:>10.4f}", end="")
                aps.append(val)
            else:
                print(f" {'—':>10}", end="")
        if aps:
            print(f" {np.mean(aps):>10.4f}")
        else:
            print(f" {'—':>10}")

    # Per-sample details with left/right cell counts
    print(f"\n{'='*80}")
    print("Per-Sample Details")
    print(f"{'='*80}")
    print(f"{'Sample':<25} {'Cells(L/R)':>12} {'TrainEdges':>12} {'TestEdges':>12} "
          f"{'ROC-AUC':>10} {'AP':>10} {'Method':>15}")
    print("-" * 100)
    for r in sorted(rows, key=lambda x: (x['sample'], x['method'])):
        n_left = r.get('n_left', '?')
        n_right = r.get('n_right', '?')
        n_train = r.get('n_train', '?')
        n_test = r.get('n_test', '?')
        cells_str = f"{n_left}/{n_right}"
        print(f"{r['sample']:<25} {cells_str:>12} "
              f"{str(n_train):>12} {str(n_test):>12} "
              f"{r['roc_auc']:>10.4f} {r.get('average_precision', 0):>10.4f} "
              f"{r['method']:>15}")

    # Runtime summary
    print(f"\n{'='*80}")
    print("Runtime (wall clock)")
    print(f"{'='*80}")
    for method in methods:
        method_rows = by_method[method]
        times = [r['wall_clock_s'] for r in method_rows if r['wall_clock_s'] > 0]
        if times:
            print(f"  {method:<15}: {np.mean(times):>8.0f}s mean, {np.sum(times):>8.0f}s total")


def generate_chart(rows, output_dir=None):
    """生成跨区域对比柱状图。"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("matplotlib not available, skipping chart.")
        return

    if not rows:
        return

    if output_dir is None:
        output_dir = REPORTS_DIR
    os.makedirs(output_dir, exist_ok=True)

    # Group data
    samples = sorted(set(r['sample'] for r in rows))
    methods = sorted(set(r['method'] for r in rows))

    # Short labels
    sample_labels = []
    for s in samples:
        label = s.replace('GSM4797916_', 'A1\n').replace('GSM4797917_', 'A2\n') \
                  .replace('GSM4797918_', 'A3\n').replace('GSM4797919_', 'A4\n') \
                  .replace('GSM9040999_', 'Visium\n')
        sample_labels.append(label)

    # Build data matrix
    data = {}
    for method in methods:
        data[method] = []
        for s in samples:
            vals = [r['roc_auc'] for r in rows if r['sample'] == s and r['method'] == method]
            data[method].append(np.mean(vals) if vals else np.nan)

    # Color scheme
    colors = {
        'spacomnet': '#E74C3C',
        'spatial_gcn': '#3498DB',
        'xgboost': '#2ECC71',
        'image_gcn': '#9B59B6',
    }
    labels_display = {
        'spacomnet': 'SpaComNet (Ours)',
        'spatial_gcn': 'SpatialGCN',
        'xgboost': 'XGBoost',
        'image_gcn': 'ImageGCN',
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(samples))
    n_methods = len(methods)
    width = 0.75 / n_methods

    for i, method in enumerate(methods):
        vals = data[method]
        color = colors.get(method, '#95A5A6')
        label = labels_display.get(method, method.upper())
        offset = (i - (n_methods - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color,
                      edgecolor='white', linewidth=0.5)
        # Add value labels on bars
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(sample_labels, fontsize=10)
    ax.set_ylabel('ROC-AUC', fontsize=12)
    ax.set_title('Cross-Region CCI Generalization\n(Train: Left Region → Test: Right Region)',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.axhline(y=0.50, color='gray', linestyle=':', linewidth=0.8, alpha=0.5,
               label='Random baseline')
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    chart_path = os.path.join(output_dir, 'cross_region_chart.png')
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Chart saved: {chart_path}")

    # Also generate AP chart
    fig, ax = plt.subplots(figsize=(10, 6))

    ap_data = {}
    for method in methods:
        ap_data[method] = []
        for s in samples:
            vals = [r.get('average_precision', np.nan) for r in rows
                    if r['sample'] == s and r['method'] == method]
            ap_data[method].append(np.mean(vals) if vals else np.nan)

    for i, method in enumerate(methods):
        vals = ap_data[method]
        color = colors.get(method, '#95A5A6')
        label = labels_display.get(method, method.upper())
        offset = (i - (n_methods - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color,
                      edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(sample_labels, fontsize=10)
    ax.set_ylabel('Average Precision', fontsize=12)
    ax.set_title('Cross-Region CCI — Average Precision\n(Train: Left Region → Test: Right Region)',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.set_ylim(0.9, 1.01)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    ap_path = os.path.join(output_dir, 'cross_region_ap_chart.png')
    plt.savefig(ap_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Chart saved: {ap_path}")


def generate_html(rows, output_dir=None):
    """生成 HTML 报告。"""
    if output_dir is None:
        output_dir = REPORTS_DIR
    os.makedirs(output_dir, exist_ok=True)

    if not rows:
        return

    samples = sorted(set(r['sample'] for r in rows))
    methods = sorted(set(r['method'] for r in rows))

    # Build table rows
    table_rows = ""
    for method in methods:
        table_rows += f"<tr><td><strong>{method}</strong></td>"
        rocs = []
        for s in samples:
            vals = [r for r in rows if r['sample'] == s and r['method'] == method]
            if vals:
                roc = vals[0]['roc_auc']
                ap = vals[0].get('average_precision', 0)
                rocs.append(roc)
                table_rows += f"<td>{roc:.4f}<br><small>AP={ap:.4f}</small></td>"
            else:
                table_rows += "<td>—</td>"
        mean_roc = np.mean(rocs) if rocs else 0
        table_rows += f"<td><strong>{mean_roc:.4f}</strong></td></tr>\n"

    # Mean row
    table_rows += "<tr style='background:#f0f0f0;font-weight:bold'><td>Mean</td>"
    all_means = []
    for s in samples:
        vals = [r['roc_auc'] for r in rows if r['sample'] == s]
        if vals:
            m = np.mean(vals)
            all_means.append(m)
            table_rows += f"<td>{m:.4f}</td>"
        else:
            table_rows += "<td>—</td>"
    table_rows += f"<td>{np.mean(all_means):.4f}</td></tr>\n" if all_means else "<td>—</td></tr>\n"

    header = "<th>Method</th>"
    for s in samples:
        short = s.replace('GSM4797916_', 'A1 ').replace('GSM4797917_', 'A2 ') \
                  .replace('GSM4797918_', 'A3 ').replace('GSM4797919_', 'A4 ') \
                  .replace('GSM9040999_', 'Visium ')
        header += f"<th>{short}</th>"
    header += "<th>Mean ROC</th>"

    # Runtime table
    runtime_rows = ""
    for method in methods:
        runtime_rows += f"<tr><td>{method}</td>"
        for s in samples:
            vals = [r['wall_clock_s'] for r in rows if r['sample'] == s and r['method'] == method]
            if vals:
                t = vals[0]
                runtime_rows += f"<td>{t:.0f}s</td>"
            else:
                runtime_rows += "<td>—</td>"
        runtime_rows += "</tr>\n"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Cross-Region CCI Benchmark</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       margin: 40px; background: #f8f9fa; color: #333; }}
h1 {{ color: #1a1a2e; border-bottom: 3px solid #E74C3C; padding-bottom: 10px; }}
h2 {{ color: #2c3e50; margin-top: 30px; }}
table {{ border-collapse: collapse; width: 100%; background: white;
         box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 15px 0; }}
th, td {{ padding: 10px 16px; text-align: center; border-bottom: 1px solid #eee; }}
th {{ background: #1a1a2e; color: white; font-weight: 600; }}
tr:hover {{ background: #f1f5ff; }}
.note {{ color: #666; font-size: 0.9em; margin: 5px 0 20px 0; }}
img {{ max-width: 900px; margin: 20px 0; border-radius: 4px;
       box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
.key-finding {{ background: #fff3cd; border-left: 4px solid #ffc107;
                padding: 12px 16px; margin: 15px 0; border-radius: 4px; }}
</style></head><body>
<h1>🔬 Cross-Region CCI Generalization Benchmark</h1>
<p class="note">
    <strong>Task:</strong> Train on left-half cells (split by X coordinate median),
    test on right-half cells. Message passing uses spatial k-NN graph (no CCI edge leakage).
    This tests whether models can generalize across spatially disjoint regions.
</p>

<h2>Results Summary (ROC-AUC)</h2>
<table>{header}{table_rows}</table>

<h2>Runtime</h2>
<table><tr><th>Method</th>{"".join(f"<th>{s.replace('GSM4797916_','A1').replace('GSM4797917_','A2').replace('GSM4797918_','A3').replace('GSM4797919_','A4').replace('GSM9040999_','Visium')}</th>" for s in samples)}</tr>
{runtime_rows}</table>

<h2>Charts</h2>
<img src="cross_region_chart.png" alt="Cross-region ROC-AUC chart">
<img src="cross_region_ap_chart.png" alt="Cross-region AP chart">

<div class="key-finding">
<strong>📊 Key Findings:</strong>
<ul>
<li>This is a fundamentally harder task than standard link prediction —
    models must generalize to cells they've never seen in training.</li>
<li>XGBoost and SpatialGCN leverage different inductive biases for spatial generalization.</li>
<li>SpaComNet's multi-modal architecture may rely on spatial proximity patterns
    that don't transfer across regions.</li>
</ul>
</div>

<p style="margin-top:30px;color:#999;font-size:0.85em;">
    Generated by <code>benchmark/compare_cross_region.py</code>
</p>
</body></html>"""

    html_path = os.path.join(output_dir, 'cross_region_report.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"HTML saved: {html_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Cross-Region CCI Benchmark Results Comparison')
    parser.add_argument('--chart', action='store_true', help='Generate bar charts')
    parser.add_argument('--html', action='store_true', help='Generate HTML report')
    parser.add_argument('--csv', type=str, default=None, help='Save CSV to path')
    args = parser.parse_args()

    print("Collecting cross-region benchmark results...")
    rows = collect_cross_region_results()

    if not rows:
        print("\nNo cross-region results found!")
        print(f"Expected location: {CROSS_REGION_RESULTS}")
        print("Run: python benchmark/run_cross_region.py --device cuda:0")
        return

    n_methods = len(set(r['method'] for r in rows))
    n_samples = len(set(r['sample'] for r in rows))
    print(f"Found {len(rows)} results: {n_methods} methods × {n_samples} samples")

    # Terminal summary
    print_table(rows)

    # Charts & HTML
    if args.chart or args.html:
        os.makedirs(REPORTS_DIR, exist_ok=True)

    if args.chart:
        print("\nGenerating charts...")
        generate_chart(rows, REPORTS_DIR)

    if args.html:
        print("\nGenerating HTML report...")
        generate_html(rows, REPORTS_DIR)

    # Always save CSV
    csv_path = os.path.join(REPORTS_DIR, 'cross_region_summary.csv')
    os.makedirs(REPORTS_DIR, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"\nCSV saved: {csv_path}")


if __name__ == '__main__':
    main()
