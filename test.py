import pandas as pd
import numpy as np

# 检查 A3 的邻接矩阵
adj_path = "Dataset/GSE158704/GSM4797918_A3/spatial/adjacency_matrix.csv"
adj = pd.read_csv(adj_path, index_col=0)
print(f"A3 邻接矩阵形状: {adj.shape}")  # 必须是 (1080, 1080)

# 检查是否是方阵
if adj.shape[0] != adj.shape[1]:
    print(f"❌ 致命错误: 邻接矩阵非方阵! 这是 0.45 ROC 的根本原因")
    print(f"   缺失维度: {abs(adj.shape[0] - adj.shape[1])}")