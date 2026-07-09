#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SpaComNet 多数据集消融实验自动运行脚本
外层: 遍历数据集 | 内层: 遍历20组消融 | 调用 train_v4.py
"""
import os
import re
import sys
import time
import json
import argparse
import subprocess
from datetime import datetime

# ==================== 配置区（从 model/args.py 读取，只需改 args.py 一个文件）====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARGS_PATH = os.path.join(SCRIPT_DIR, 'model', 'args.py')
TRAIN_SCRIPT = os.path.join(SCRIPT_DIR, 'train_v4.py')

# 从 args.py 读取配置（args.py 是唯一配置入口）
try:
    sys.path.insert(0, SCRIPT_DIR)
    from model import args as args_config
    DATASETS = getattr(args_config, 'data_root', ['Dataset/GSE175540'])
    if isinstance(DATASETS, str):
        DATASETS = [DATASETS]
    ABLATION_LIST = getattr(args_config, 'ABLATION_LIST', [None, 'no_swa', 'img_only', 'expr_only', 'concat'])
    print(f"✅ 已从 model/args.py 加载配置")
    print(f"   数据集: {len(DATASETS)} 个")
    print(f"   消融实验: {len(ABLATION_LIST)} 组")
except ImportError as e:
    print(f"⚠️ 无法导入 model/args.py: {e}，使用默认配置")
    DATASETS = ["Dataset/GSE175540"]
    ABLATION_LIST = [None, 'no_swa', 'img_only', 'expr_only', 'concat', 'no_hard_neg']

# ==================== 工具函数 ====================

def get_progress_file(dataset_name):
    safe_name = dataset_name.replace('/', '_').replace('\\', '_')
    return os.path.join(SCRIPT_DIR, f'ablation_progress_{safe_name}.json')

def load_progress(dataset_name):
    path = get_progress_file(dataset_name)
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_progress(dataset_name, progress):
    path = get_progress_file(dataset_name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)

def set_config(key, value):
    """修改 args.py 中的指定配置项"""
    if not os.path.exists(ARGS_PATH):
        raise FileNotFoundError("找不到 args.py: " + ARGS_PATH)

    with open(ARGS_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    new_lines = []
    found = False
    val_str = repr(value) if isinstance(value, str) else (str(value) if value is not None else 'None')

    # 匹配 key = value 或 # key = value
    pattern = re.compile(r'^(#?\s*)(' + re.escape(key) + r'\s*=\s*)(.+)$')

    for line in lines:
        stripped = line.strip()
        match = pattern.match(stripped)
        if match:
            indent = line[:len(line) - len(line.lstrip())]
            new_lines.append(indent + key + ' = ' + val_str + '\n')
            found = True
        else:
            new_lines.append(line)

    if not found:
        new_lines.append(f'\n# === 自动注入 {key} ===\n')
        new_lines.append(f'{key} = {val_str}\n')

    with open(ARGS_PATH, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)

    print(f"   已修改 args.py: {key} = {val_str}")

def run_training():
    print("   启动训练: " + datetime.now().strftime('%H:%M:%S'))
    start = time.time()
    process = subprocess.Popen(
        [sys.executable, TRAIN_SCRIPT],
        cwd=SCRIPT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
    except KeyboardInterrupt:
        print("\n用户中断，终止当前训练...")
        process.terminate()
        process.wait()
        return False, time.time() - start

    process.wait()
    elapsed = time.time() - start
    return (process.returncode == 0), elapsed

def print_report(dataset_name, progress):
    print("\n" + "=" * 70)
    print(f"数据集 {dataset_name} 消融实验完成报告")
    print("=" * 70)
    print("{:<4} {:<22} {:<8} {:<10} {:<20}".format("序号", "实验名称", "状态", "耗时", "时间"))
    print("-" * 70)
    for i, mode in enumerate(ABLATION_LIST, 1):
        mode_str = mode if mode else "baseline"
        info = progress.get(mode_str, {})
        status = info.get('status', '未开始')
        elapsed = info.get('elapsed_seconds', 0)
        ts = info.get('timestamp', '-')
        time_str = f"{int(elapsed//60)}m{int(elapsed%60)}s" if elapsed > 0 else "-"
        print("{:<4} {:<22} {:<8} {:<10} {:<20}".format(i, mode_str, status, time_str, ts))
    print("=" * 70)
    completed = [v for v in progress.values() if v.get('completed')]
    if completed:
        total_time = sum(v.get('elapsed_seconds', 0) for v in completed)
        print("已完成: {}/{}".format(len(completed), len(ABLATION_LIST)))
        print("总耗时: {}h {}m {}s".format(total_time // 3600, total_time % 3600 // 60, total_time % 60))

def main():
    parser = argparse.ArgumentParser(description='SpaComNet 多数据集消融实验')
    parser.add_argument('--datasets', type=str, default=None,
                        help='指定数据集，逗号分隔，默认使用脚本内 DATASETS 列表')
    parser.add_argument('--from', type=int, default=1, dest='start_idx',
                        help='从第几个实验开始（1-based）')
    parser.add_argument('--only', type=str, default=None,
                        help='只跑指定实验，逗号分隔')
    parser.add_argument('--force', action='store_true',
                        help='强制重新跑，忽略进度记录')
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(',')] if args.datasets else DATASETS

    if not os.path.exists(TRAIN_SCRIPT):
        print(f"❌ 找不到训练脚本: {TRAIN_SCRIPT}")
        return

    print("=" * 70)
    print("SpaComNet 多数据集消融实验自动运行")
    print("=" * 70)
    print(f"训练脚本: {TRAIN_SCRIPT}")
    print(f"计划数据集: {len(datasets)} 个")
    for i, ds in enumerate(datasets, 1):
        print(f"  {i}. {ds}")
    print(f"每个数据集: {len(ABLATION_LIST)} 组消融")
    print(f"预估总耗时: ~{len(datasets) * 26}h (单数据集约26h)")
    print("=" * 70)

    all_reports = []

    for ds_idx, dataset in enumerate(datasets, 1):
        print(f"\n{'='*70}")
        print(f"🗂️  数据集 [{ds_idx}/{len(datasets)}]: {dataset}")
        print(f"{'='*70}")

        # 切换数据集
        try:
            set_config('data_root', dataset)
        except Exception as e:
            print(f"❌ 修改 data_root 失败: {e}")
            break

        progress = load_progress(dataset)

        # 实验列表
        if args.only:
            only_modes = [m.strip() for m in args.only.split(',')]
            run_list = [None if m in ('None', 'baseline') else m for m in only_modes]
        else:
            run_list = ABLATION_LIST[args.start_idx - 1:]

        for i, mode in enumerate(run_list, 1):
            mode_str = mode if mode else "baseline"
            global_idx = ABLATION_LIST.index(mode) + 1 if mode in ABLATION_LIST else '?'

            if not args.force and mode_str in progress and progress[mode_str].get('completed'):
                print(f"\n[{i}/{len(run_list)}] 跳过已完成: {mode_str} (全局 #{global_idx})")
                continue

            print(f"\n{'='*70}")
            print(f"[{i}/{len(run_list)}] 全局 #{global_idx} | {mode_str}")
            print(f"{'='*70}")

            try:
                set_config('ablation_mode', mode)
            except Exception as e:
                print(f"❌ 修改 ablation_mode 失败: {e}")
                break

            success, elapsed = run_training()
            progress[mode_str] = {
                'completed': success,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'elapsed_seconds': int(elapsed),
                'status': '成功' if success else '失败'
            }
            save_progress(dataset, progress)

            if not success:
                print(f"\n⚠️ 实验 {mode_str} 失败，进度已保存。修复后重跑:")
                print(f"   python ablation_runner_multi.py --datasets {dataset} --only {mode_str}")
                break

            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            print(f"\n✅ 实验 {mode_str} 完成，耗时 {mins}m{secs}s")

            if i < len(run_list):
                print("  冷却 5 秒...")
                time.sleep(5)

        print_report(dataset, progress)
        all_reports.append((dataset, progress))

        if ds_idx < len(datasets):
            print(f"\n⏸ 数据集 {dataset} 完成，冷却 30 秒...")
            time.sleep(30)

    # 最终全局报告
    print("\n" + "=" * 70)
    print("🎉 全部数据集消融实验完成！")
    print("=" * 70)
    for dataset, progress in all_reports:
        comp = sum(1 for v in progress.values() if v.get('completed'))
        fail = sum(1 for v in progress.values() if not v.get('completed') and '失败' in v.get('status', ''))
        print(f"  {dataset}: 完成 {comp}/{len(ABLATION_LIST)}, 失败 {fail}")

    # 恢复
    print("\n恢复 args.py: data_root -> 列表, ablation_mode -> None")
    set_config('data_root', DATASETS if len(DATASETS) > 1 else DATASETS[0])
    set_config('ablation_mode', None)
    print("全部完成！")

if __name__ == '__main__':
    main()