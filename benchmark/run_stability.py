"""
run_stability.py — 一键运行 SpaComNet 稳定性分析
================================================
对所有样本 × 多 seed 重复训练，输出 mean ± std 汇总。

用法:
    python benchmark/run_stability.py                    # 全部样本 × 3 seeds
    python benchmark/run_stability.py --seeds 42,123,456,789  # 自定义 seeds
    python benchmark/run_stability.py --samples A1,A4    # 只跑指定样本
    python benchmark/run_stability.py --device cuda:1    # 指定 GPU
    python benchmark/run_stability.py --dry-run          # 只打印计划，不执行
"""
import os
import sys
import json
import subprocess
import argparse
import time
import numpy as np
import pandas as pd
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)

TRAIN_SCRIPT = os.path.join(ROOT, 'train.py')
STABILITY_DIR = os.path.join(ROOT, 'benchmark_results_stability')

# 所有样本配置: (split_path, label)
ALL_SAMPLES = [
    ('benchmark_splits/GSE158704/GSM4797916_A1', 'A1'),
    ('benchmark_splits/GSE158704/GSM4797917_A2', 'A2'),
    ('benchmark_splits/GSE158704/GSM4797918_A3', 'A3'),
    ('benchmark_splits/GSE158704/GSM4797919_A4', 'A4'),
    ('benchmark_splits/GSE299573/GSM9040999_square', 'Visium'),
]

DEFAULT_SEEDS = [42, 123, 456]


def run_one(split_dir, result_dir, seed, device, extra_args=None):
    """运行单次训练，返回 (success, metrics_dict_or_error)"""
    cmd = [
        sys.executable, '-u', TRAIN_SCRIPT,
        '--benchmark_split', split_dir,
        '--result_dir', result_dir,
        '--device', device,
        '--seed', str(seed),
    ]
    if extra_args:
        cmd.extend(extra_args)

    label = f"{os.path.basename(result_dir)}"
    print(f"\n{'─' * 55}")
    print(f"▶ {label}  (seed={seed})")
    print(f"  {' '.join(cmd)}")
    print(f"{'─' * 55}\n")

    t0 = time.time()
    result = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.time() - t0

    metrics_path = os.path.join(result_dir, 'metrics.json')
    if result.returncode == 0 and os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        print(f"  ✅ 完成 ({elapsed:.0f}s)  ROC={metrics.get('roc_auc', 'N/A'):.4f}" if isinstance(metrics.get('roc_auc'), float) else f"  ✅ 完成 ({elapsed:.0f}s)")
        return True, metrics
    else:
        print(f"  ❌ 失败 (exit={result.returncode}, {elapsed:.0f}s)")
        return False, {'_error': f'exit_code={result.returncode}', '_elapsed': elapsed}


def summarize(all_runs):
    """汇总所有结果，计算 mean ± std"""
    metrics_keys = ['roc_auc', 'average_precision', 'precision_at_10', 'precision_at_50', 'precision_at_100']

    print(f"\n{'=' * 70}")
    print("📊 稳定性分析汇总  (mean ± std)")
    print(f"{'=' * 70}")

    for sample_label in sorted(all_runs.keys()):
        runs = all_runs[sample_label]
        successful = [r for r in runs if r['success']]
        if not successful:
            print(f"\n  {sample_label}: ❌ 无成功运行")
            continue

        print(f"\n  {sample_label}  ({len(successful)}/{len(runs)} 成功):")
        print(f"    {'Metric':<22} {'Mean':>8} {'Std':>8}  {'Min':>8}  {'Max':>8}")
        print(f"    {'─'*22} {'─'*8} {'─'*8}  {'─'*8}  {'─'*8}")

        for key in metrics_keys:
            vals = [m.get(key) for m in successful if key in m]
            if not vals:
                continue
            vals = [float(v) for v in vals]
            mean_v = np.mean(vals)
            std_v = np.std(vals)
            min_v = np.min(vals)
            max_v = np.max(vals)
            print(f"    {key:<22} {mean_v:>8.4f} {std_v:>8.4f}  {min_v:>8.4f}  {max_v:>8.4f}")

    # 汇总 CSV
    csv_path = os.path.join(STABILITY_DIR, 'stability_summary.csv')
    os.makedirs(STABILITY_DIR, exist_ok=True)
    rows = []
    for sample_label in sorted(all_runs.keys()):
        runs = all_runs[sample_label]
        successful = [r for r in runs if r['success']]
        for key in metrics_keys:
            vals = [float(m[key]) for m in successful if key in m]
            if vals:
                rows.append({
                    'sample': sample_label,
                    'metric': key,
                    'mean': np.mean(vals),
                    'std': np.std(vals),
                    'min': np.min(vals),
                    'max': np.max(vals),
                    'n': len(vals),
                })
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\n📋 汇总已保存: {csv_path}")

    return csv_path


def main():
    parser = argparse.ArgumentParser(description='SpaComNet 稳定性分析 — 多样本多 seed 训练')
    parser.add_argument('--seeds', type=str, default='42,123,456',
                        help='逗号分隔的随机种子列表 (默认: 42,123,456)')
    parser.add_argument('--samples', type=str, default=None,
                        help='逗号分隔的样本名 (如 A1,A4,Visium)，默认全部')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--dry-run', action='store_true', help='只打印计划，不执行')
    parser.add_argument('--summarize-only', action='store_true',
                        help='跳过训练，只从已有结果重新汇总')
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(',')]
    target_labels = set(args.samples.split(',')) if args.samples else None

    # 构建任务列表
    tasks = []
    for split_dir, label in ALL_SAMPLES:
        if target_labels and label not in target_labels:
            continue
        for seed in seeds:
            result_dir = os.path.join(STABILITY_DIR, label, f'seed{seed}', 'spacomnet')
            tasks.append((split_dir, result_dir, label, seed))

    print("=" * 60)
    print("SpaComNet 稳定性分析")
    print(f"样本: {len(set(t[2] for t in tasks))}  |  Seeds: {seeds}  |  总任务: {len(tasks)}")
    print(f"设备: {args.device}")
    print(f"输出: {STABILITY_DIR}")
    print("=" * 60)

    for split_dir, result_dir, label, seed in tasks:
        print(f"  {label:>6}  seed={seed}  →  {result_dir}")

    if args.dry_run:
        print("\n[--dry-run] 仅打印，不执行。")
        return

    # --- summarize-only: 跳过训练，直接从已有结果汇总 ---
    if args.summarize_only:
        print("\n📋 从已有结果重新汇总...")
        all_runs = defaultdict(list)
        for split_dir, result_dir, label, seed in tasks:
            metrics_path = os.path.join(result_dir, 'metrics.json')
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)
                all_runs[label].append({
                    'seed': seed,
                    'success': True,
                    'metrics': metrics,
                })
                print(f"  ✅ {label}  seed={seed}")
            else:
                print(f"  ❌ {label}  seed={seed} — 缺少 metrics.json: {result_dir}")
                all_runs[label].append({
                    'seed': seed,
                    'success': False,
                    'metrics': {'_error': 'metrics.json not found'},
                })
        summarize(all_runs)
        return

    input(f"\n按 Enter 开始执行 {len(tasks)} 个任务...")

    # 按样本分组运行
    all_runs = defaultdict(list)
    total = len(tasks)
    for i, (split_dir, result_dir, label, seed) in enumerate(tasks):
        print(f"\n[{i+1}/{total}] {label}  seed={seed}")
        success, metrics = run_one(split_dir, result_dir, seed, args.device)
        all_runs[label].append({
            'seed': seed,
            'success': success,
            'metrics': metrics,
        })

    # 汇总
    summarize(all_runs)


if __name__ == '__main__':
    main()
