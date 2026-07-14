"""
compare_results.py — 对比实验结果汇总
========================================
收集所有 benchmark_results/ 下的 metrics.json，生成对比表。

用法:
    python benchmark/compare_results.py               # 打印终端表格
    python benchmark/compare_results.py --chart        # 生成图表
    python benchmark/compare_results.py --html          # 生成HTML报告
"""
import os
import sys
import io
import json
import argparse
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from benchmark.config import RESULTS_DIR, REPORTS_DIR


def collect_results():
    """收集所有方法的 metrics.json"""
    rows = []
    if not os.path.exists(RESULTS_DIR):
        return pd.DataFrame()

    for dataset_name in sorted(os.listdir(RESULTS_DIR)):
        dataset_dir = os.path.join(RESULTS_DIR, dataset_name)
        if not os.path.isdir(dataset_dir):
            continue

        for sample_name in sorted(os.listdir(dataset_dir)):
            sample_dir = os.path.join(dataset_dir, sample_name)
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

                row = {
                    'dataset': dataset_name,
                    'sample': sample_name,
                    'method': method_name,
                    **metrics,
                    'wall_clock_s': runtime.get('wall_clock_seconds', 0),
                    'version': runtime.get('method_version', ''),
                }
                rows.append(row)

    return pd.DataFrame(rows)


def print_summary(df):
    """打印终端汇总表"""
    if df.empty:
        print("No results found!")
        return

    print("\n" + "=" * 80)
    print("SpaComNet Benchmark Results Summary")
    print("=" * 80)

    # 按方法聚合
    methods = df['method'].unique()
    datasets = df['dataset'].unique()

    # 主表：ROC-AUC
    print(f"\n{'Method':<20}", end="")
    for ds in sorted(datasets):
        print(f"{ds:<25}", end="")
    print("Mean")
    print("-" * (20 + 25 * len(datasets) + 10))

    for method in sorted(methods):
        method_df = df[df['method'] == method]
        print(f"{method:<20}", end="")
        rocs = []
        for ds in sorted(datasets):
            ds_df = method_df[method_df['dataset'] == ds]
            if len(ds_df) > 0:
                roc_mean = ds_df['roc_auc'].mean()
                roc_std = ds_df['roc_auc'].std()
                print(f"{roc_mean:.4f}±{roc_std:.3f}   ", end="")
                rocs.extend(ds_df['roc_auc'].tolist())
            else:
                print(f"{'N/A':<15}", end="")
        if rocs:
            print(f"{np.mean(rocs):.4f}")
        else:
            print("N/A")

    # 详细表
    print(f"\n{'='*80}")
    print(f"Detailed Results (per sample)")
    print(f"{'='*80}")
    pivot = df.pivot_table(
        index=['dataset', 'sample'],
        columns='method',
        values='roc_auc',
        aggfunc='mean'
    )
    print(pivot.to_string(float_format=lambda x: f'{x:.4f}'))

    # AP 表
    print(f"\n{'='*80}")
    print(f"Average Precision (per sample)")
    print(f"{'='*80}")
    pivot_ap = df.pivot_table(
        index=['dataset', 'sample'],
        columns='method',
        values='average_precision',
        aggfunc='mean'
    )
    print(pivot_ap.to_string(float_format=lambda x: f'{x:.4f}'))


def generate_chart(df, output_dir):
    """生成对比柱状图"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    os.makedirs(output_dir, exist_ok=True)

    if df.empty:
        return

    # 按方法+数据集聚合
    agg = df.groupby(['method', 'dataset'])['roc_auc'].mean().reset_index()

    # 柱状图
    plt.figure(figsize=(12, 6))
    methods = sorted(df['method'].unique())
    datasets = sorted(df['dataset'].unique())

    x = np.arange(len(datasets))
    width = 0.8 / len(methods)

    colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))

    for i, method in enumerate(methods):
        method_data = agg[agg['method'] == method]
        values = []
        for ds in datasets:
            ds_data = method_data[method_data['dataset'] == ds]
            values.append(ds_data['roc_auc'].values[0] if len(ds_data) > 0 else 0)
        plt.bar(x + i * width, values, width, label=method, color=colors[i])

    plt.xlabel('Dataset')
    plt.ylabel('ROC-AUC')
    plt.title('SpaComNet Benchmark: Method Comparison')
    plt.xticks(x + width * (len(methods) - 1) / 2, datasets)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'summary_chart.png'), dpi=150)
    plt.close()
    print(f"  Chart saved: {output_dir}/summary_chart.png")


def generate_html(df, output_dir):
    """生成HTML报告"""
    os.makedirs(output_dir, exist_ok=True)

    if df.empty:
        return

    # 构建HTML表格
    pivot = df.pivot_table(
        index='method',
        columns=['dataset', 'sample'],
        values='roc_auc',
        aggfunc='mean'
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SpaComNet Benchmark Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 40px; background: #f5f5f5; }}
h1 {{ color: #1a1a2e; }}
table {{ border-collapse: collapse; width: 100%; background: white; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
th, td {{ padding: 10px 14px; text-align: center; border: 1px solid #ddd; }}
th {{ background: #1a1a2e; color: white; }}
tr:nth-child(even) {{ background: #f9f9f9; }}
.best {{ background: #c8e6c9; font-weight: bold; }}
</style></head>
<body>
<h1>SpaComNet Benchmark Results</h1>
<p>Generated: {pd.Timestamp.now()}</p>
{pivot.to_html(classes='results', float_format=lambda x: f'{x:.4f}')}
</body></html>"""

    html_path = os.path.join(output_dir, 'report.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"  HTML saved: {html_path}")


def main():
    parser = argparse.ArgumentParser(description='SpaComNet Benchmark Results Comparison')
    parser.add_argument('--chart', action='store_true', help='Generate bar chart')
    parser.add_argument('--html', action='store_true', help='Generate HTML report')
    parser.add_argument('--csv', type=str, default=None, help='Save CSV to path')
    args = parser.parse_args()

    print("Collecting benchmark results...")
    df = collect_results()

    if df.empty:
        print("\nNo benchmark results found!")
        print(f"Expected location: {RESULTS_DIR}")
        print("Run baselines first, e.g.:")
        print("  python benchmark/run_benchmark.py --only xgboost,gcng")
        return

    print(f"Found {len(df)} results from {df['method'].nunique()} methods, "
          f"{df['dataset'].nunique()} datasets, {df['sample'].nunique()} samples")

    # 终端摘要
    print_summary(df)

    # 图表
    if args.chart or args.html:
        os.makedirs(REPORTS_DIR, exist_ok=True)

    if args.chart:
        print("\nGenerating charts...")
        generate_chart(df, REPORTS_DIR)

    if args.html:
        print("\nGenerating HTML report...")
        generate_html(df, REPORTS_DIR)

    # CSV导出
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nCSV saved: {args.csv}")

    # 默认保存CSV
    csv_path = os.path.join(REPORTS_DIR, 'summary_table.csv')
    os.makedirs(REPORTS_DIR, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"\nSummary saved: {csv_path}")


if __name__ == '__main__':
    main()
