"""
compare_few_shot.py — 少样本通讯预测结果汇总与可视化
=========================================================
汇总 run_few_shot.py 的输出，生成性能 vs 数据可用性曲线。

用法:
    python benchmark/compare_few_shot.py
    python benchmark/compare_few_shot.py --chart --html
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

from benchmark.config import RESULTS_DIR

FEW_SHOT_RESULTS = os.path.join(RESULTS_DIR, '_few_shot')
REPORTS_DIR = os.path.join(ROOT, 'benchmark_reports')


def collect_few_shot_results(base_dir=None):
    """收集所有少样本结果。

    Returns:
        dict: {method: {ratio: [roc_values]}}
        其中 ratio 是 float (0.05, 0.10, ...)
    """
    if base_dir is None:
        base_dir = FEW_SHOT_RESULTS
    if not os.path.exists(base_dir):
        return {}

    data = defaultdict(lambda: defaultdict(list))

    for sample in os.listdir(base_dir):
        sample_dir = os.path.join(base_dir, sample)
        if not os.path.isdir(sample_dir):
            continue

        for split_name in os.listdir(sample_dir):
            # 解析 ratio 从 split_name (如 "5pct_seed42")
            try:
                ratio_str = split_name.split('_')[0].replace('pct', '')
                ratio = int(ratio_str) / 100.0
            except (ValueError, IndexError):
                continue

            split_dir = os.path.join(sample_dir, split_name)
            if not os.path.isdir(split_dir):
                continue

            for method in os.listdir(split_dir):
                metrics_file = os.path.join(split_dir, method, 'metrics.json')
                if os.path.exists(metrics_file):
                    with open(metrics_file) as f:
                        m = json.load(f)
                    data[method][ratio].append(m['roc_auc'])

    return data


def print_table(data):
    """打印汇总表。"""
    if not data:
        print("No results found.")
        return

    ratios = sorted(set(r for d in data.values() for r in d.keys()))
    methods = sorted(data.keys(),
                     key=lambda m: -np.mean([np.mean(data[m].get(r, [0.5])) for r in ratios]))

    # 表头
    header = f"{'Method':<15}"
    for r in ratios:
        header += f" {f'{int(r*100)}%':>12}"
    header += f" {'Mean':>10}"
    print(header)
    print("-" * len(header))

    for method in methods:
        row = f"{method:<15}"
        method_vals = []
        for r in ratios:
            if r in data[method] and data[method][r]:
                mean = np.mean(data[method][r])
                std = np.std(data[method][r])
                row += f" {f'{mean:.4f}±{std:.3f}':>12}"
                method_vals.extend(data[method][r])
            else:
                row += f" {'--':>12}"
        overall = np.mean(method_vals) if method_vals else 0
        row += f" {overall:>10.4f}"
        print(row)

    print(f"\nRatios: {[f'{int(r*100)}%' for r in ratios]}")
    print(f"Methods evaluated: {methods}")


def generate_chart(data, output_path=None):
    """生成少样本性能曲线图。"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("matplotlib not available, skipping chart.")
        return

    if not data:
        print("No data for chart.")
        return

    ratios = sorted(set(r for d in data.values() for r in d.keys()))
    if not ratios:
        return

    methods = sorted(data.keys(),
                     key=lambda m: -np.mean([np.mean(data[m].get(r, [0.5])) for r in ratios]))
    ratios_pct = [r * 100 for r in ratios]

    # 配色
    colors = {
        'spacomnet': '#E74C3C',      # 红色 — 我们的方法
        'spatial_gcn': '#3498DB',    # 蓝色 — 最强基线
        'xgboost': '#2ECC71',        # 绿色 — ML 基线
        'image_gcn': '#9B59B6',      # 紫色
        'gcng': '#F39C12',           # 橙色
    }

    fig, ax = plt.subplots(figsize=(8, 5.5))

    for method in methods:
        means, stds = [], []
        for r in ratios:
            vals = data[method].get(r, [])
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals))
            else:
                means.append(np.nan)
                stds.append(0)

        color = colors.get(method, '#95A5A6')
        label = {
            'spacomnet': 'SpaComNet (Ours)',
            'spatial_gcn': 'SpatialGCN',
            'xgboost': 'XGBoost',
            'image_gcn': 'ImageGCN',
            'gcng': 'GCNG',
        }.get(method, method.upper())

        linewidth = 2.5 if method == 'spacomnet' else 1.5
        linestyle = '-' if method == 'spacomnet' else '--'
        marker = 'o'
        markersize = 8 if method == 'spacomnet' else 5

        ax.errorbar(ratios_pct, means, yerr=stds,
                    label=label, color=color,
                    linewidth=linewidth, linestyle=linestyle,
                    marker=marker, markersize=markersize,
                    capsize=3, capthick=1.5, elinewidth=1)

    ax.set_xlabel('Training Edges Available (%)', fontsize=12)
    ax.set_ylabel('ROC-AUC', fontsize=12)
    ax.set_title('Few-Shot Cell Communication Prediction\nPerformance vs Data Availability',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.set_xscale('log')
    ax.set_xticks(ratios_pct)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x)}%'))
    ax.set_ylim(0.45, 1.02)
    ax.axhline(y=0.50, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()

    if output_path is None:
        os.makedirs(REPORTS_DIR, exist_ok=True)
        output_path = os.path.join(REPORTS_DIR, 'few_shot_curve.png')

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Chart saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Few-Shot CCI Results Summary')
    parser.add_argument('--chart', action='store_true', help='生成图表')
    parser.add_argument('--html', action='store_true', help='生成 HTML 报告')
    parser.add_argument('--results-dir', type=str, default=None,
                        help='结果目录 (默认 benchmark_results/_few_shot)')
    args = parser.parse_args()

    base_dir = args.results_dir or FEW_SHOT_RESULTS
    print(f"Collecting few-shot results from: {base_dir}")
    data = collect_few_shot_results(base_dir)

    if not data:
        print("No results found! Run benchmark/run_few_shot.py first.")
        return

    print_table(data)

    if args.chart:
        generate_chart(data)

    if args.html:
        generate_html(data)


def generate_html(data):
    """生成 HTML 报告。"""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    html_path = os.path.join(REPORTS_DIR, 'few_shot_report.html')

    ratios = sorted(set(r for d in data.values() for r in d.keys()))
    methods = sorted(data.keys(),
                     key=lambda m: -np.mean([np.mean(data[m].get(r, [0.5])) for r in ratios]))

    rows = ""
    for method in methods:
        row = f"<tr><td><strong>{method}</strong></td>"
        for r in ratios:
            vals = data[method].get(r, [])
            if vals:
                m = np.mean(vals)
                s = np.std(vals)
                row += f"<td>{m:.4f} ±{s:.3f}</td>"
            else:
                row += "<td>—</td>"
        row += "</tr>\n"
        rows += row

    header = "<th>Method</th>" + "".join(f"<th>{int(r*100)}%</th>" for r in ratios)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Few-Shot CCI Results</title>
<style>
body {{ font-family: -apple-system, sans-serif; margin: 40px; background: #f8f9fa; }}
h1 {{ color: #2c3e50; }}
table {{ border-collapse: collapse; width: 100%; background: white; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
th, td {{ padding: 10px 16px; text-align: center; border-bottom: 1px solid #eee; }}
th {{ background: #2c3e50; color: white; }}
tr:hover {{ background: #f1f1f1; }}
img {{ max-width: 800px; margin-top: 20px; }}
</style></head><body>
<h1>Few-Shot Cell Communication Prediction</h1>
<h2>Performance vs Training Data Availability</h2>
<table>{header}{rows}</table>
<img src="few_shot_curve.png" alt="Few-shot curve">
</body></html>"""

    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"HTML saved: {html_path}")


if __name__ == '__main__':
    main()
