---
name: few-shot-results-2026-07-15
description: A1 few-shot experiment preliminary results and SpaComNet failure analysis
metadata:
  type: project
---

# 少样本通讯预测 — A1 初步结果 (2026-07-15)

## 结果

| Method | 5% | 10% | 20% | 50% | 100% | 训练方式 |
|--------|:---:|:---:|:---:|:---:|:---:|------|
| XGBoost | 0.871 | 0.903 | 0.925 | 0.943 | 0.945 | 边级采样 |
| SpatialGCN | 0.804 | 0.805 | 0.804 | 0.888 | 0.982 | 边级采样 |
| SpaComNet | ❌ | ❌ | **0.508** | ❌ | 0.931 | 全矩阵重建 |

## SpaComNet 崩溃分析

**根本原因**: VGAE 训练用全邻接矩阵 BCE (N² = 7M 位置)。
- 100% edges: 6371/7M = 0.09% 正类 → 用 pos_weight + focal loss 处理
- 20% edges: 1274/7M = 0.018% 正类 → 极端稀疏, 模型学到「全预测零」
- Train ROC 卡在 0.458 (比随机差), Loss 负值 → 置信地预测错误

**不是**超参数问题, 是 VGAE 全矩阵训练范式的根本局限。

## 两种修复方向

### 选项 A: 转做任务一 (跨区域泛化)
- 少样本不是 SpaComNet 的设计目标
- 跨区域泛化才是 GRN 发挥价值的地方
- 在这个结果中诚实报告 SpaComNet 的限制

### 选项 B: 加边级损失模式 (推荐)
- train_v4.py 加 `--edge_level_loss` flag 
- 少样本时用边级 BCE + 负采样 (与 SpatialGCN 相同)
- 论文中说明「对于极度稀疏场景, 我们将训练切换为边级分类模式」
- 预期待补: SpaComNet 在少样本下也能稳健

## 代码状态
- `benchmark/run_few_shot.py` — ✅ 编排器完成
- `benchmark/compare_few_shot.py` — ✅ 汇总脚本完成  
- SpaComNet 路径兼容 — ✅ 已修复 (shadow spatial 目录)
- SpaComNet 训练 — ❌ 全矩阵训练在少样本崩溃

**Why:** 少样本实验是四个新 CCI 任务中最先启动的, 遇到 SpaComNet 架构限制
**How to apply:** 新会话先决定选项 A/B, 然后继续跑 A3 + GSE299573 样本
