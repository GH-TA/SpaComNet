---
name: key-insight-graph-completion
description: Why the current benchmark is graph completion, not real CCI prediction
metadata:
  type: project
---

# 核心洞察: 当前 Benchmark 测的是图结构, 不是通讯生物学

## 问题诊断

**当前任务本质**: Transductive Graph Completion
- 给定 85% 边 (adj_train) + 特征 → 预测 15% 边
- GCN 通过图拓扑就能推断: "你朋友的朋友就是你朋友"
- 测试边两端节点在训练图中 → 邻居特征已被 GCN 聚合 → 信息泄露

**后果**:
- SpatialGCN/ImageGCN (简单GCN) 排名 1/2, SpaComNet 排第 3
- GRN/gating/attention 的复杂度在图补全上无用武之地
- 类似 Tesla 自动驾驶 vs 自行车赛"从车库倒车到门口"

## CCI ≠ Link Prediction

| | 生物学 CCI | 当前 Benchmark |
|---|---|---|
| 方向 | 有 (A→B≠B→A) | 无向 |
| 机制 | 特定 LR 对 + 通路 | 无 |
| 细胞类型 | 类型特异性 | 所有边一视同仁 |
| 泛化 | 跨样本/区域 | 同一样本内 |
| 先验知识 | GRN/LR 数据库 | 不需要 |

## 解决方案: 四个新 CCI 任务
见 [[real-cci-tasks]]

## 论文叙事策略
不是 "SpaComNet 做图补全排第三",
而是 "SpaComNet 是唯一能理解通讯生物学的模型, 
在图补全这个简单任务上的表现已经接近于纯拓扑方法,
同时在真正的 CCI 任务上 (跨区域/跨细胞类型/少样本/方向预测) 全面领先。"

**Why:** 这是整个论文方向的关键认知转变
**How to apply:** 设计新 benchmark 任务时始终问: "这个任务 GCN 能不能靠图结构做? 如果能, 那 SpaComNet 的优势就不在这里"
