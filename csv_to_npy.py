#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
csv_to_npy.py (修复版 v2)
将 image_feature.csv 转换为 .npy 二进制，解决索引列字符串导致的类型转换错误。

用法:
    python csv_to_npy.py "Dataset/GSE299573_dense/GSM9040999_square/spatial/image_feature.csv"
"""
import pandas as pd
import numpy as np
import sys
import os

if len(sys.argv) < 2:
    print("用法: python csv_to_npy.py <image_feature.csv 路径>")
    print('示例: python csv_to_npy.py "Dataset/GSE299573_dense/GSM9040999_square/spatial/image_feature.csv"')
    sys.exit(1)

csv_file = sys.argv[1]
npy_file = csv_file.replace('.csv', '.npy')

if not os.path.exists(csv_file):
    print(f"❌ 文件不存在: {csv_file}")
    sys.exit(1)

print(f"🔄 开始转换: {csv_file}")
print(f"   目标文件: {npy_file}")

# 先快速读第一行，看看总行数
try:
    with open(csv_file, 'r', encoding='utf-8') as f:
        first_line = f.readline()
        n_cols = len(first_line.split('\t'))
        # 如果第一行是 tab 分隔，列数会很多；如果是逗号，则按逗号
        if n_cols < 10:
            n_cols = len(first_line.split(','))
    print(f"   检测到约 {n_cols} 列（含索引列）")
except Exception as e:
    print(f"   检测列数失败: {e}")

print("   预计需要 10~40 分钟（15GB CSV → 6GB npy）...")

chunks = []
chunk_size = 2000
total_rows = 0

# 【核心修复】不指定 dtype=float32，让 pandas 自动推断；读取后取 .values（纯数据，不含索引字符串）再转 float32
for i, chunk in enumerate(pd.read_csv(
    csv_file,
    index_col=0,          # 第一列是 barcode 字符串索引
    chunksize=chunk_size,
    low_memory=False      # 避免类型推断分块不一致
)):
    # chunk.values 是纯 numpy 数据（不含字符串索引），直接转 float32
    chunks.append(chunk.values.astype(np.float32))
    total_rows += chunk.shape[0]

    if (i + 1) % 5 == 0 or chunk.shape[0] < chunk_size:
        print(f"   已加载 Chunk {i+1}: 累计 {total_rows} 行 | 数据形状 {chunk.shape}")

    # 每 10 个 chunk 合并一次，防止 chunks 列表过大撑爆内存
    if len(chunks) >= 10:
        merged = np.vstack(chunks)
        chunks = [merged]

# 最终合并
arr = np.vstack(chunks)
np.save(npy_file, arr)

file_mb = os.path.getsize(npy_file) / 1024 / 1024
print(f"\n✅ 转换完成!")
print(f"   形状: {arr.shape}")
print(f"   大小: {file_mb:.1f} MB")
print(f"   路径: {npy_file}")
print(f"\n💡 现在 train_v3.py 会自动优先读取 .npy，加载时间从数小时缩短到 <30 秒")