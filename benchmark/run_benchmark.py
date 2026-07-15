"""
run_benchmark.py — 对比实验批量编排器
=======================================
参考 ablation_runner.py 的模式：
- 遍历 (dataset, sample, method) 组合
- subprocess 调用各 baseline 脚本
- JSON 进度追踪，支持断点续跑

用法:
    python benchmark/run_benchmark.py                          # 全部跑
    python benchmark/run_benchmark.py --only xgboost           # 只跑指定方法
    python benchmark/run_benchmark.py --dataset GSE299573      # 只跑指定数据集
    python benchmark/run_benchmark.py --force                  # 忽略进度重跑
    python benchmark/run_benchmark.py --dry-run                # 预览所有命令
"""
import os
import sys
import io
import json
import argparse
import subprocess
import time
import glob
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from benchmark.config import (
    BENCHMARK_METHODS, SPLITS_DIR, RESULTS_DIR, PROGRESS_DIR,
)

# 方法 → 脚本路径映射
METHOD_SCRIPT = {
    'xgboost': 'benchmark/baselines/xgboost_baseline.py',
    'gcng': 'benchmark/baselines/gcng_baseline.py',
    'image_gcn': 'benchmark/baselines/image_gcn_baseline.py',
    'spatial_gcn': 'benchmark/baselines/spatial_gcn_baseline.py',
    'spatial_gat': 'benchmark/baselines/spatial_gat_baseline.py',
    'commot': 'benchmark/external/commot_wrapper.py',
    'stlearn': 'benchmark/external/stlearn_wrapper.py',
    'cellphonedb': 'benchmark/external/cellphonedb_wrapper.py',
    'cellchat': 'benchmark/external/cellchat_wrapper.py',
    'deepcci': 'benchmark/external/deepcci_wrapper.py',
    'deeplinc': 'benchmark/external/deeplinc_wrapper.py',
    'spacomnet': 'train_v4.py',
}

PYTHON_EXE = os.path.join(os.path.dirname(sys.executable), 'python.exe')
if not os.path.exists(PYTHON_EXE):
    PYTHON_EXE = sys.executable


def discover_splits():
    """发现所有已准备的 benchmark splits"""
    splits = []
    if not os.path.exists(SPLITS_DIR):
        return splits

    for dataset_name in sorted(os.listdir(SPLITS_DIR)):
        dataset_dir = os.path.join(SPLITS_DIR, dataset_name)
        if not os.path.isdir(dataset_dir):
            continue
        for sample_name in sorted(os.listdir(dataset_dir)):
            sample_dir = os.path.join(dataset_dir, sample_name)
            split_file = os.path.join(sample_dir, 'split.npz')
            if os.path.exists(split_file):
                splits.append((dataset_name, sample_name, sample_dir))
    return splits


def load_progress():
    """加载全局进度"""
    progress_file = os.path.join(PROGRESS_DIR, 'progress.json')
    if os.path.exists(progress_file):
        with open(progress_file, 'r') as f:
            return json.load(f)
    return {}


def save_progress(progress):
    """保存全局进度"""
    os.makedirs(PROGRESS_DIR, exist_ok=True)
    with open(os.path.join(PROGRESS_DIR, 'progress.json'), 'w') as f:
        json.dump(progress, f, indent=2)


def run_method(method, split_dir, result_dir, device='cuda:0', seed=42, log_file=None):
    """运行单个方法"""
    script = METHOD_SCRIPT.get(method)
    if script is None:
        print(f"  [SKIP] No script defined for {method}")
        return False

    script_path = os.path.join(ROOT, script)
    if not os.path.exists(script_path):
        print(f"  [SKIP] Script not found: {script_path}")
        return False

    # SpaComNet 使用 --benchmark_split 标志（与 baseline --split_dir 区分）
    if method == 'spacomnet':
        cmd = [
            PYTHON_EXE, script_path,
            '--benchmark_split', split_dir,
            '--result_dir', result_dir,
            '--device', device,
        ]
    else:
        cmd = [
            PYTHON_EXE, script_path,
            '--split_dir', split_dir,
            '--result_dir', result_dir,
            '--device', device,
            '--seed', str(seed),
        ]

    print(f"  Running: {' '.join(cmd[-6:])}")  # 只打印关键参数

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=7200,  # 2小时超时
            cwd=ROOT,
        )

        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write(result.stdout or "(no stdout)")
                if result.stderr:
                    f.write("\n\n=== STDERR ===\n")
                    f.write(result.stderr)

        if result.returncode == 0:
            # 验证输出
            metrics_file = os.path.join(result_dir, 'metrics.json')
            if os.path.exists(metrics_file):
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                print(f"  OK: ROC={metrics.get('roc_auc', '?')}")
                return True
            else:
                print(f"  WARNING: script ran but no metrics.json found")
                return False
        else:
            print(f"  FAILED (exit code {result.returncode})")
            if result.stderr:
                print(f"  Error: {result.stderr[:200]}")
            return False

    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT (>2h)")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='SpaComNet Benchmark Runner')
    parser.add_argument('--methods', type=str, default=None,
                        help='逗号分隔的方法列表 (默认全部)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='只跑指定数据集')
    parser.add_argument('--only', type=str, default=None,
                        help='只跑指定方法 (同 --methods)')
    parser.add_argument('--force', action='store_true',
                        help='忽略已有结果重跑')
    parser.add_argument('--dry-run', action='store_true',
                        help='预览而不执行')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    # 解析方法
    if args.only:
        methods = [m.strip() for m in args.only.split(',') if m.strip() in BENCHMARK_METHODS]
    elif args.methods:
        methods = [m.strip() for m in args.methods.split(',') if m.strip() in BENCHMARK_METHODS]
    else:
        methods = BENCHMARK_METHODS

    if not methods:
        print("No valid methods specified!")
        return

    # 发现 splits
    all_splits = discover_splits()
    if args.dataset:
        all_splits = [(d, s, p) for d, s, p in all_splits if d == args.dataset]

    print(f"Benchmark Runner")
    print(f"  Methods: {methods}")
    print(f"  Datasets/Samples: {len(all_splits)}")
    for ds, s, p in all_splits:
        print(f"    - {ds}/{s}")
    print(f"  Device: {args.device}")
    if args.dry_run:
        print(f"  [DRY RUN - 只预览]")
    print()

    if args.dry_run:
        for ds, sample, split_dir in all_splits:
            for method in methods:
                result_dir = os.path.join(RESULTS_DIR, ds, sample, method)
                script = METHOD_SCRIPT.get(method, '?')
                if method == 'spacomnet':
                    print(f"  {ds}/{sample}/{method}: {PYTHON_EXE} {script} --benchmark_split {split_dir} --result_dir {result_dir}")
                else:
                    print(f"  {ds}/{sample}/{method}: {PYTHON_EXE} {script} --split_dir {split_dir} --result_dir {result_dir}")
        return

    # 加载进度
    progress = load_progress()

    total = len(all_splits) * len(methods)
    completed = 0
    failed = 0

    for ds, sample, split_dir in all_splits:
        key = f"{ds}/{sample}"
        if key not in progress:
            progress[key] = {}

        for method in methods:
            result_dir = os.path.join(RESULTS_DIR, ds, sample, method)
            log_file = os.path.join(result_dir, 'log.txt')

            # 检查是否已完成
            if method in progress[key] and progress[key][method] == 'ok' and not args.force:
                print(f"[SKIP] {key}/{method} — already done")
                completed += 1
                continue

            print(f"\n[{completed + failed + 1}/{total}] {key}/{method}")
            success = run_method(method, split_dir, result_dir, device=args.device, log_file=log_file)

            progress[key][method] = 'ok' if success else 'failed'
            save_progress(progress)

            if success:
                completed += 1
            else:
                failed += 1

    print(f"\n{'='*60}")
    print(f"Done: {completed} ok, {failed} failed, {total} total")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
