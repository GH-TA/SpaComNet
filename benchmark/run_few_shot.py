"""
run_few_shot.py — 少样本通讯预测实验编排器
=============================================
对 train edges 做 subsample (5%/10%/20%/50%/100%)，测试各方法在数据
极度稀疏时的表现。核心假设: SpatialGCN 在少样本下崩溃（纯数据驱动），
SpaComNet 靠 GRN 先验保持稳健。

设计要点:
- 临时 split 放在 benchmark_splits/<dataset>/<sample>_few_<ratio>_seed<seed>/
  确保 train_v4.py 的 relpath → Dataset 路径推断正确
- 创建空 spatial/ 影子目录供 SpaComNet 的路径检查通过

用法:
    python benchmark/run_few_shot.py \
        --samples GSM4797916_A1,GSM4797918_A3,GSM9040999_square \
        --methods spacomnet,spatial_gcn,xgboost \
        --ratios 0.05,0.10,0.20,0.50,1.00 \
        --seeds 42,123,456 \
        --device cuda:0
"""
import os
import sys
import io
import json
import argparse
import subprocess
import shutil
import numpy as np
import scipy.sparse as sp
import warnings
warnings.filterwarnings("ignore")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)

from benchmark.config import SPLITS_DIR, RESULTS_DIR
from benchmark.utils import load_split

# ── 方法 → 脚本映射 ──
METHOD_SCRIPT = {
    'xgboost': 'benchmark/baselines/xgboost_baseline.py',
    'gcng': 'benchmark/baselines/gcng_baseline.py',
    'image_gcn': 'benchmark/baselines/image_gcn_baseline.py',
    'spatial_gcn': 'benchmark/baselines/spatial_gcn_baseline.py',
    'spatial_gat': 'benchmark/baselines/spatial_gat_baseline.py',
    'spacomnet': 'train_v4.py',
}

PYTHON_EXE = os.path.join(os.path.dirname(sys.executable), 'python.exe')
if not os.path.exists(PYTHON_EXE):
    PYTHON_EXE = sys.executable

FEW_SHOT_RESULTS = os.path.join(RESULTS_DIR, '_few_shot')


# ═══════════════════════════════════════════════════════════
# Split 操作
# ═══════════════════════════════════════════════════════════

def subsample_train_edges(train_edges, ratio, seed):
    rng = np.random.RandomState(seed)
    n = len(train_edges)
    n_sample = max(int(n * ratio), 10)
    idx = rng.choice(n, n_sample, replace=False)
    return train_edges[idx]


def rebuild_adj_train(edges, N):
    adj = sp.csr_matrix(
        (np.ones(len(edges), dtype=np.float32),
         (edges[:, 0], edges[:, 1])),
        shape=(N, N))
    adj = adj + adj.T
    adj.eliminate_zeros()
    return adj


def prepare_few_shot_split(split_dir, output_dir, ratio, seed):
    """创建少样本 split 目录。"""
    os.makedirs(output_dir, exist_ok=True)

    split = load_split(split_dir)
    train_edges = split['train_edges_pos']
    N = split['adj_train'].shape[0]

    train_small = subsample_train_edges(train_edges, ratio, seed)
    adj_train_small = rebuild_adj_train(train_small, N)

    np.savez_compressed(
        os.path.join(output_dir, 'split.npz'),
        train_edges_pos=train_small,
        val_edges_pos=split['val_edges_pos'],
        test_edges_pos=split['test_edges_pos'],
        val_edges_neg=split['val_edges_neg'],
        test_edges_neg=split['test_edges_neg'],
        adj_train=adj_train_small,
        adj_full=split['adj_full'],
    )

    # 复制 features.npz
    src_feat = os.path.join(split_dir, 'features.npz')
    dst_feat = os.path.join(output_dir, 'features.npz')
    if not os.path.exists(dst_feat):
        shutil.copy2(src_feat, dst_feat)

    return N, (len(train_edges), len(train_small))


def create_shadow_spatial(split_dir, ratio, seed):
    """创建 Dataset 影子目录，让 SpaComNet 的路径检查通过。

    train_v4.py 做: relpath(split_dir, benchmark_splits) → 拼到 Dataset/
    例如: benchmark_splits/GSE158704/A1_few_20pct_seed42
      → Dataset/GSE158704/A1_few_20pct_seed42/spatial/

    只需创建空 spatial/ 目录 — GRN 文件缺失时 SpaComNet 自动用 eye 矩阵。
    """
    rel = os.path.relpath(split_dir, SPLITS_DIR)
    shadow_dir = os.path.join(ROOT, 'Dataset', rel, 'spatial')
    os.makedirs(shadow_dir, exist_ok=True)
    marker = os.path.join(shadow_dir, '_few_shot_shadow.txt')
    if not os.path.exists(marker):
        with open(marker, 'w') as f:
            f.write(f"Few-shot shadow directory (ratio={ratio}, seed={seed})\n")


# ═══════════════════════════════════════════════════════════
# 运行方法
# ═══════════════════════════════════════════════════════════

def run_method(method, split_dir, result_dir, device='cuda:0', seed=42, ratio=1.0):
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
               '--device', device]
        # 只在低比例 (< 0.5) 时启用边级损失；高比例时全矩阵 BCE 更优
        if ratio < 0.5:
            cmd.append('--few_shot')
    else:
        cmd = [PYTHON_EXE, script_path,
               '--split_dir', split_dir,
               '--result_dir', result_dir,
               '--device', device,
               '--seed', str(seed)]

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


# ═══════════════════════════════════════════════════════════
# 主编排
# ═══════════════════════════════════════════════════════════

def discover_samples():
    samples = {}
    if not os.path.exists(SPLITS_DIR):
        return samples
    for ds in os.listdir(SPLITS_DIR):
        ds_dir = os.path.join(SPLITS_DIR, ds)
        if not os.path.isdir(ds_dir) or ds.startswith('_'):
            continue
        for sample in os.listdir(ds_dir):
            # 跳过 few-shot 临时目录
            if '_few_' in sample:
                continue
            sample_dir = os.path.join(ds_dir, sample)
            if os.path.exists(os.path.join(sample_dir, 'split.npz')):
                samples[sample] = sample_dir
    return samples


def main():
    parser = argparse.ArgumentParser(description='Few-Shot CCI Benchmark')
    parser.add_argument('--samples', type=str, default='GSM4797916_A1')
    parser.add_argument('--methods', type=str, default='spacomnet,spatial_gcn,xgboost')
    parser.add_argument('--ratios', type=str, default='0.05,0.10,0.20,0.50,1.00')
    parser.add_argument('--seeds', type=str, default='42,123,456')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    samples_map = discover_samples()
    methods = [m.strip() for m in args.methods.split(',')]
    ratios = [float(r) for r in args.ratios.split(',')]
    seeds = [int(s) for s in args.seeds.split(',')]
    sample_names = [s.strip() for s in args.samples.split(',')]

    valid_samples = {k: v for k, v in samples_map.items() if k in sample_names}
    if not valid_samples:
        print(f"No valid samples found! Available: {list(samples_map.keys())}")
        return

    total_runs = len(valid_samples) * len(ratios) * len(seeds) * len(methods)
    print(f"Few-Shot CCI Benchmark")
    print(f"  Samples: {list(valid_samples.keys())}")
    print(f"  Methods: {methods}")
    print(f"  Ratios: {ratios}")
    print(f"  Seeds: {seeds}")
    print(f"  Device: {args.device}")
    print(f"  Total runs: {total_runs}")
    if args.dry_run:
        print(f"  [DRY RUN]")
    print()

    progress_file = os.path.join(FEW_SHOT_RESULTS, 'progress.json')
    progress = {}
    os.makedirs(FEW_SHOT_RESULTS, exist_ok=True)
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            progress = json.load(f)

    completed, failed, skipped = 0, 0, 0
    run_id = 0

    for sample_name, split_dir in sorted(valid_samples.items()):
        # 从 split_dir 获取 dataset 名
        dataset_name = os.path.basename(os.path.dirname(split_dir))

        print(f"\n{'='*60}")
        print(f"Sample: {sample_name} ({dataset_name})")
        orig_split = load_split(split_dir)
        n_train_full = len(orig_split['train_edges_pos'])
        print(f"  Full train edges: {n_train_full}")
        print(f"{'='*60}")

        for ratio in ratios:
            for seed in seeds:
                run_id += 1

                ratio_str = f"{int(ratio*100):d}pct"
                split_name = f"{sample_name}_few_{ratio_str}_seed{seed}"

                # 关键：放在 benchmark_splits/<dataset>/ 下
                temp_split_dir = os.path.join(SPLITS_DIR, dataset_name, split_name)

                for method in methods:
                    key = f"{sample_name}/{ratio_str}_seed{seed}/{method}"
                    result_dir = os.path.join(FEW_SHOT_RESULTS, sample_name,
                                              f"{ratio_str}_seed{seed}", method)

                    if key in progress and progress[key] == 'ok' and not args.force:
                        skipped += 1
                        continue

                    print(f"\n[{run_id}/{total_runs}] {key} (ratio={ratio}, seed={seed})")

                    # 准备 split + 影子目录（只需做一次）
                    if not os.path.exists(os.path.join(temp_split_dir, 'split.npz')):
                        N, (orig, small) = prepare_few_shot_split(
                            split_dir, temp_split_dir, ratio, seed)
                        create_shadow_spatial(temp_split_dir, ratio, seed)
                        print(f"  Prepared: {small}/{orig} train edges ({ratio:.0%})")

                    if args.dry_run:
                        script = METHOD_SCRIPT[method]
                        if method == 'spacomnet':
                            print(f"  CMD: {PYTHON_EXE} {script} --benchmark_split {temp_split_dir} --result_dir {result_dir}")
                        else:
                            print(f"  CMD: {PYTHON_EXE} {script} --split_dir {temp_split_dir} --result_dir {result_dir}")
                        continue

                    ok, result = run_method(method, temp_split_dir, result_dir, args.device, seed=42, ratio=ratio)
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
    print(f"Results: {FEW_SHOT_RESULTS}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
