"""
run_cross_region.py — 跨区域泛化 Benchmark 编排器
=====================================================
对每个样本按空间坐标分割为左右两半，训练在左半，测试在右半。
消息传递使用空间 k-NN 图（无 CCI 边泄露）。

用法:
    python benchmark/run_cross_region.py --device cuda:0
    python benchmark/run_cross_region.py --methods spacomnet,spatial_gcn,xgboost --device cuda:0
"""
import os
import sys
import io
import json
import argparse
import subprocess
import numpy as np
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from benchmark.config import SPLITS_DIR, RESULTS_DIR

METHOD_SCRIPT = {
    'xgboost': 'benchmark/baselines/xgboost_baseline.py',
    'spatial_gcn': 'benchmark/baselines/spatial_gcn_baseline.py',
    'image_gcn': 'benchmark/baselines/image_gcn_baseline.py',
    'spacomnet': 'train_v4.py',
}

PYTHON_EXE = os.path.join(os.path.dirname(sys.executable), 'python.exe')
if not os.path.exists(PYTHON_EXE):
    PYTHON_EXE = sys.executable

CROSS_REGION_RESULTS = os.path.join(RESULTS_DIR, '_cross_region')


def discover_splits():
    """发现所有 cross_region split 目录。"""
    splits = {}
    if not os.path.exists(SPLITS_DIR):
        return splits
    for ds in os.listdir(SPLITS_DIR):
        ds_dir = os.path.join(SPLITS_DIR, ds)
        if not os.path.isdir(ds_dir) or ds.startswith('_'):
            continue
        for sample in os.listdir(ds_dir):
            if '_cross_region' not in sample:
                continue
            sample_dir = os.path.join(ds_dir, sample)
            if os.path.exists(os.path.join(sample_dir, 'split.npz')):
                # Strip _cross_region suffix for display name
                display_name = sample.replace('_cross_region', '')
                splits[display_name] = sample_dir
    return splits


def run_method(method, split_dir, result_dir, device='cuda:0'):
    """运行单个方法。"""
    script = METHOD_SCRIPT.get(method)
    if script is None:
        return False, f"No script for {method}"
    script_path = os.path.join(ROOT, script)
    if not os.path.exists(script_path):
        return False, f"Script not found: {script_path}"

    if method == 'spacomnet':
        cmd = [PYTHON_EXE, script_path,
               '--benchmark_split', split_dir,
               '--result_dir', result_dir,
               '--device', device,
               '--cross_region']  # Tells SpaComNet to use spatial_graph
    else:
        cmd = [PYTHON_EXE, script_path,
               '--split_dir', split_dir,
               '--result_dir', result_dir,
               '--device', device,
               '--cross_region',
               '--seed', '42']

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding='utf-8',
            errors='replace', timeout=7200, cwd=ROOT)
        if result.returncode == 0:
            metrics_file = os.path.join(result_dir, 'metrics.json')
            if os.path.exists(metrics_file):
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                return True, metrics.get('roc_auc', 0.5)
            return False, "No metrics.json"
        else:
            err = result.stderr[-300:] if result.stderr else '(no stderr)'
            return False, f"Exit {result.returncode}: {err}"
    except subprocess.TimeoutExpired:
        return False, "Timeout (>2h)"
    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description='Cross-Region CCI Benchmark')
    parser.add_argument('--methods', type=str, default='spacomnet,spatial_gcn,xgboost')
    parser.add_argument('--samples', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    splits = discover_splits()
    methods = [m.strip() for m in args.methods.split(',')]

    target_samples = args.samples.split(',') if args.samples else list(splits.keys())
    valid_samples = {k: v for k, v in splits.items() if k in target_samples}

    if not valid_samples:
        print(f"No valid cross-region splits found! Available: {list(splits.keys())}")
        print("Run: python benchmark/prepare_cross_region.py first")
        return

    total_runs = len(valid_samples) * len(methods)
    print(f"Cross-Region CCI Benchmark")
    print(f"  Samples: {list(valid_samples.keys())}")
    print(f"  Methods: {methods}")
    print(f"  Device: {args.device}")
    print(f"  Total runs: {total_runs}")
    if args.dry_run:
        print(f"  [DRY RUN]")
    print()

    progress_file = os.path.join(CROSS_REGION_RESULTS, 'progress.json')
    progress = {}
    os.makedirs(CROSS_REGION_RESULTS, exist_ok=True)
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            progress = json.load(f)

    completed, failed, skipped = 0, 0, 0

    for sample_name, split_dir in sorted(valid_samples.items()):
        sample_short = os.path.basename(split_dir)
        # Load split for stats
        split_data = np.load(os.path.join(split_dir, 'split.npz'), allow_pickle=True)
        n_train = len(split_data['train_edges_pos'])
        n_test = len(split_data['test_edges_pos'])

        print(f"\n{'='*60}")
        print(f"Sample: {sample_name}")
        print(f"  Train edges: {n_train} (left region)")
        print(f"  Test edges:  {n_test} (right region)")
        if 'n_cross_edges' in split_data:
            print(f"  Cross edges: {int(split_data['n_cross_edges'])} (ignored)")
        print(f"{'='*60}")

        for method in methods:
            key = f"{sample_name}/{method}"
            result_dir = os.path.join(CROSS_REGION_RESULTS, sample_name, method)

            if key in progress and progress[key] == 'ok' and not args.force:
                skipped += 1
                continue

            print(f"\n[{completed + failed + skipped + 1}/{total_runs}] {key}")

            if args.dry_run:
                script = METHOD_SCRIPT[method]
                flag = '--cross_region' if method == 'spacomnet' else '--cross_region'
                if method == 'spacomnet':
                    print(f"  CMD: {PYTHON_EXE} {script} --benchmark_split {split_dir} --result_dir {result_dir} {flag}")
                else:
                    print(f"  CMD: {PYTHON_EXE} {script} --split_dir {split_dir} --result_dir {result_dir} {flag}")
                continue

            ok, result = run_method(method, split_dir, result_dir, args.device)
            if ok:
                print(f"  ✅ ROC-AUC = {result:.4f}")
                progress[key] = 'ok'
                completed += 1
            else:
                print(f"  ❌ {result}")
                progress[key] = 'failed'
                failed += 1

            with open(progress_file, 'w') as f:
                json.dump(progress, f, indent=2)

    if args.dry_run:
        print(f"\n[Dry run — {total_runs} jobs]")
        return

    print(f"\n{'='*60}")
    print(f"Done: {completed} ok, {failed} failed, {skipped} skipped")
    print(f"Results: {CROSS_REGION_RESULTS}")


if __name__ == '__main__':
    main()
