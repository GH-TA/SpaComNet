"""
run_directed_benchmark.py — 有向 CCI Benchmark 编排器
========================================================
使用基于 Ligand-Receptor 配对的有向 ground truth，评估方法的
有向通讯预测能力。

与 run_benchmark.py 的区别：
- 使用 _directed 数据划分（不对称邻接矩阵）
- SpaComNet 使用 send/recv 双嵌入解码器（--directed flag）
- 评估区分 i→j 和 j→i（有向 ROC-AUC）

用法:
    python benchmark/run_directed_benchmark.py --device cuda:0
    python benchmark/run_directed_benchmark.py --methods spacomnet,xgboost --device cuda:0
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

DIRECTED_RESULTS = os.path.join(RESULTS_DIR, '_directed')

PYTHON_EXE = os.path.join(os.path.dirname(sys.executable), 'python.exe')
if not os.path.exists(PYTHON_EXE):
    PYTHON_EXE = sys.executable


def discover_directed_splits():
    """发现所有 _directed split 目录。"""
    splits = {}
    if not os.path.exists(SPLITS_DIR):
        return splits
    for ds in os.listdir(SPLITS_DIR):
        ds_dir = os.path.join(SPLITS_DIR, ds)
        if not os.path.isdir(ds_dir) or ds.startswith('_'):
            continue
        for sample in os.listdir(ds_dir):
            if '_directed' not in sample:
                continue
            sample_dir = os.path.join(ds_dir, sample)
            if os.path.exists(os.path.join(sample_dir, 'split.npz')):
                display_name = sample.replace('_directed', '')
                splits[display_name] = sample_dir
    return splits


def run_spacomnet(split_dir, result_dir, device='cuda:0'):
    """运行 SpaComNet 有向模式。"""
    script_path = os.path.join(ROOT, 'train.py')
    cmd = [PYTHON_EXE, script_path,
           '--benchmark_split', split_dir,
           '--result_dir', result_dir,
           '--device', device,
           '--directed']  # 启用 send/recv 双嵌入解码器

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


def run_spatial_gcn(split_dir, result_dir, device='cuda:0'):
    """运行 SpatialGCN 有向模式。"""
    script_path = os.path.join(ROOT, 'benchmark', 'baselines', 'spatial_baselines.py')
    cmd = [PYTHON_EXE, script_path,
           '--split_dir', split_dir,
           '--result_dir', result_dir,
           '--device', device,
           '--seed', '42',
           '--method', 'spatial_gcn',
           '--directed']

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


def run_xgboost(split_dir, result_dir, device='cuda:0'):
    """运行 XGBoost（有向数据兼容）。"""
    script_path = os.path.join(ROOT, 'benchmark', 'baselines', 'xgboost_baseline.py')
    cmd = [PYTHON_EXE, script_path,
           '--split_dir', split_dir,
           '--result_dir', result_dir,
           '--device', device,
           '--seed', '42',
           '--directed']  # XGBoost 也需要知道数据是有向的

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding='utf-8',
            errors='replace', timeout=3600, cwd=ROOT)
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
        return False, "Timeout (>1h)"
    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description='Directed CCI Benchmark')
    parser.add_argument('--methods', type=str, default='spacomnet,xgboost',
                        help='Methods to run (comma-sep): spacomnet,xgboost,spatial_gcn')
    parser.add_argument('--samples', type=str, default=None,
                        help='Sample names (comma-sep)')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    splits = discover_directed_splits()
    methods = [m.strip() for m in args.methods.split(',')]

    target_samples = args.samples.split(',') if args.samples else list(splits.keys())
    valid_samples = {k: v for k, v in splits.items() if k in target_samples}

    if not valid_samples:
        print("No valid directed splits found!")
        print("Available:", list(splits.keys()))
        print("Run: python benchmark/prepare_directed_cci.py first")
        print("Then: python benchmark/prepare_benchmark_directed.py")
        return

    total_runs = len(valid_samples) * len(methods)
    print(f"Directed CCI Benchmark")
    print(f"  Samples: {list(valid_samples.keys())}")
    print(f"  Methods: {methods}")
    print(f"  Device: {args.device}")
    print(f"  Total runs: {total_runs}")
    if args.dry_run:
        print(f"  [DRY RUN]")
    print()

    progress_file = os.path.join(DIRECTED_RESULTS, 'progress.json')
    progress = {}
    os.makedirs(DIRECTED_RESULTS, exist_ok=True)
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            progress = json.load(f)

    completed, failed, skipped = 0, 0, 0

    for sample_name, split_dir in sorted(valid_samples.items()):
        split_data = np.load(os.path.join(split_dir, 'split.npz'), allow_pickle=True)
        n_train = len(split_data['train_edges_pos'])
        n_test = len(split_data['test_edges_pos'])
        is_directed = bool(split_data.get('is_directed', np.array([False])).item())

        print(f"\n{'='*60}")
        print(f"Sample: {sample_name} (有向={'✅' if is_directed else '⚠️'})")
        print(f"  Train edges: {n_train}")
        print(f"  Test edges:  {n_test}")
        print(f"{'='*60}")

        for method in methods:
            key = f"{sample_name}/{method}"
            result_dir = os.path.join(DIRECTED_RESULTS, sample_name, method)

            if key in progress and progress[key] == 'ok' and not args.force:
                skipped += 1
                continue

            print(f"\n[{completed + failed + skipped + 1}/{total_runs}] {key}")

            if args.dry_run:
                if method == 'spacomnet':
                    print(f"  CMD: {PYTHON_EXE} train.py --benchmark_split {split_dir} "
                          f"--result_dir {result_dir} --directed")
                elif method == 'spatial_gcn':
                    print(f"  CMD: {PYTHON_EXE} benchmark/baselines/spatial_baselines.py "
                          f"--split_dir {split_dir} --result_dir {result_dir} "
                          f"--method spatial_gcn --directed")
                else:
                    print(f"  CMD: {PYTHON_EXE} benchmark/baselines/{method}_baseline.py "
                          f"--split_dir {split_dir} --result_dir {result_dir} --directed")
                continue

            if method == 'spacomnet':
                ok, result = run_spacomnet(split_dir, result_dir, args.device)
            elif method == 'xgboost':
                ok, result = run_xgboost(split_dir, result_dir, args.device)
            elif method == 'spatial_gcn':
                ok, result = run_spatial_gcn(split_dir, result_dir, args.device)
            else:
                print(f"  ⚠️  Unknown method: {method}")
                continue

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
    print(f"Results: {DIRECTED_RESULTS}")


if __name__ == '__main__':
    main()
