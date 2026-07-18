"""
prepare_all.py — 一键生成所有 benchmark 数据划分
==================================================
依次执行:
  1. prepare_benchmark.py          — 主 benchmark 划分 (85/5/10)
  2. prepare_directed_cci.py       — 有向 CCI 邻接矩阵 (L-R 数据库)
  3. prepare_benchmark_directed.py — 有向 CCI 划分
  4. prepare_cross_region.py       — 跨区域划分

用法:
    python benchmark/prepare_all.py              # 全部生成
    python benchmark/prepare_all.py --force      # 覆盖已有
    python benchmark/prepare_all.py --skip-directed  # 跳过高开销步骤
"""
import os
import sys
import io
import subprocess
import argparse

# 修复 Windows GBK 编码问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)

STEPS = [
    {
        'name': '主 Benchmark 划分',
        'script': 'prepare_benchmark.py',
        'desc': '生成 train/val/test 边划分 + 特征导出',
    },
    {
        'name': '有向 CCI 邻接矩阵',
        'script': 'prepare_directed_cci.py',
        'desc': '从 Ligand-Receptor 数据库生成有向通讯矩阵',
    },
    {
        'name': '有向 CCI 划分',
        'script': 'prepare_benchmark_directed.py',
        'desc': '为有向 CCI 生成 L-R 拆分的 train/test 划分',
    },
    {
        'name': '跨区域划分',
        'script': 'prepare_cross_region.py',
        'desc': '按空间 X 坐标分成左右半区',
    },
]


def run_step(name, script, extra_args):
    """运行单个步骤，失败不中断后续步骤"""
    script_path = os.path.join(SCRIPT_DIR, script)
    cmd = [sys.executable, '-u', script_path] + extra_args

    print(f"\n{'=' * 60}")
    print(f"▶ {name}")
    print(f"  {cmd}")
    print(f"{'=' * 60}\n")

    result = subprocess.run(cmd, cwd=ROOT)

    if result.returncode == 0:
        print(f"\n✅ {name} — 完成\n")
        return True
    else:
        print(f"\n❌ {name} — 失败 (exit code {result.returncode})，继续下一步...\n")
        return False


def main():
    parser = argparse.ArgumentParser(description='一键生成所有 benchmark 数据划分')
    parser.add_argument('--force', action='store_true', help='覆盖已有划分')
    parser.add_argument('--skip-directed', action='store_true', help='跳过高开销的有向 CCI 步骤')
    args = parser.parse_args()

    extra = ['--force'] if args.force else []

    print("=" * 60)
    print("SpaComNet Benchmark — 一键数据准备")
    print(f"项目目录: {ROOT}")
    print("=" * 60)

    results = {}
    for step in STEPS:
        if args.skip_directed and 'directed' in step['script']:
            print(f"\n⏭️  跳过: {step['name']}")
            results[step['name']] = 'skipped'
            continue

        ok = run_step(step['name'], step['script'], extra)
        results[step['name']] = '✅' if ok else '❌'

    # 汇总
    print("\n" + "=" * 60)
    print("📋 汇总")
    print("=" * 60)
    for name, status in results.items():
        print(f"  {status}  {name}")
    print("=" * 60)


if __name__ == '__main__':
    main()
