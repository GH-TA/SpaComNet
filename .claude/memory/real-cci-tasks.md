---
name: real-cci-tasks
description: Four new benchmark tasks for real CCI prediction beyond graph completion
metadata:
  type: project
---

# 真正的 CCI 预测任务 — 四个新 Benchmark

> 2026-07-15: 当前 benchmark 本质是 transductive graph completion, 偏向简单 GCN。
> 四个新任务让 SpaComNet 的 GRN/Gate/Attention 成为核心优势。

## 核心洞察
- 当前任务: 给定 85% 边 + 特征 → 预测 15% 边 = 图补全 (graph completion)
- GCN 通过图结构就能推断: "你朋友的朋友就是你朋友" (共同邻居)
- SpaComNet 的 GRN/gating/attention 这些复杂度在图补全上无用武之地
- 类比: Tesla 自动驾驶 vs 自行车赛"从车库倒车到门口" — 自行车也能赢

## 四个新任务

### 任务一: 跨区域泛化 (Cross-Region Generalization)
- **逻辑**: 不同组织区域不同通讯模式, 但 GRN 是全局的
- **Train**: 组织左半区 | **Test**: 组织右半区 (全新细胞, 全新图结构)
- **GCN 崩溃原因**: Transductive — 测试细胞不在训练图中
- **SpaComNet 优势**: GRN 编码器 (BMP2→BMPR1A→SMAD1) 不随区域改变
- **难度**: ⭐⭐ (中等, 按空间坐标划分)

### 任务二: 细胞类型间通讯 (Cross-Cell-Type CCI)
- **逻辑**: 生物学家关心"T细胞和巨噬细胞怎么对话", 不是任意细胞对
- **做法**: 只评估不同 cell type 之间的边, 过滤同型边
- **GCN 退化原因**: 同型通讯容易 (空间邻近+相似邻居), 异型通讯难
- **SpaComNet 优势**: Attention + GRN 捕获跨细胞类型的 LR 匹配
- **难度**: ⭐⭐ (中等, 需要 scanpy 聚类注释)

### 任务三: 少样本通讯预测 (Few-Shot CCI) — 优先做
- **逻辑**: 5% train edges 时纯数据驱动崩溃, GRN 先验兜底
- **做法**: subsample train edges (5%/10%/20%/50%/100%) → 画性能曲线
- **预期**: SpatialGCN 在 20% 以下陡降, SpaComNet 平缓下降
- **Killer figure**: 直观展示"先验知识的价值"
- **难度**: ⭐ (低, 只需 subsample)

### 任务四: 通讯方向预测 (Directed CCI)
- **逻辑**: 真正 CCI 有方向 — 谁发 (配体) 谁收 (受体)
- **做法**: 从 LR 数据库 + 表达量推断 A→B 方向, 二分类有向边
- **SpaComNet 独有**: GRN 编码器天然知道配体-受体基因关系
- **难度**: ⭐⭐⭐ (较高, 需要构建有向 ground truth)

## 论文叙事
```
Before: "复杂GNN在链路预测上排第三"
After:  "SpaComNet 不是最快的图补全工具——它是唯一理解通讯生物学的模型"
```

## 推荐执行顺序
1. 任务三 (少样本) — 半天, 立即出图
2. 任务一 (跨区域) — 2天, 最强区分度
3. 任务二 (细胞类型) — 2天, 生物学家最关心
4. 任务四 (方向) — 可选, 真正体现 GRN 价值

**Why:** 当前 benchmark 测的是图结构不是通讯生物学, 需要重新设计 evaluation
**How to apply:** 按 Phase 1→2→3→4 顺序实现
