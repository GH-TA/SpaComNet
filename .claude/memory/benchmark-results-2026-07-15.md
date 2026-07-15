---
name: benchmark-results-2026-07-15
description: Complete benchmark results with 12 methods × 5 samples including DeepLinc
metadata:
  type: project
---

# Benchmark 完整结果 (2026-07-15, 12方法 × 5样本)

## 最终排名

| # | Method | A1 | A2 | A3 | A4 | GSE299573 | **Mean** | 类型 |
|:--:|--------|:---:|:---:|:---:|:---:|:---:|:---:|------|
| 1 | SpatialGCN | 0.982 | 0.931 | 0.939 | 0.969 | 0.985 | **0.961** | Transductive GCN |
| 2 | ImageGCN | 0.976 | 0.930 | 0.933 | 0.968 | 0.982 | **0.958** | Transductive GCN |
| 3 | **SpaComNet** | 0.931 | 0.925 | 0.938 | 0.944 | 0.964 | **0.940** | 多模态GNN |
| 4 | XGBoost | 0.945 | 0.947 | 0.907 | 0.898 | 0.814 | **0.902** | ML |
| 5 | **DeepLinc** 🆕 | 0.802 | 0.811 | 0.827 | 0.855 | 0.819 | **0.823** | VGAE+对抗 |
| 6 | GCNG | 0.801 | 0.818 | 0.863 | 0.812 | 0.790 | **0.817** | GCN |
| 7 | stLearn | 0.815 | 0.819 | 0.788 | 0.809 | 0.500 | **0.746** | 统计 |
| 8 | SpatialGAT | 0.832 | 0.649 | 0.719 | 0.703 | 0.818 | **0.744** | GAT |
| 9 | COMMOT | 0.642 | 0.658 | 0.676 | 0.636 | 0.501 | **0.623** | OT |
| 10 | CellPhoneDB | 0.494 | 0.491 | 0.524 | 0.473 | 0.501 | **0.497** | 表达only |
| 11 | CellChat | 0.493 | 0.490 | 0.520 | 0.472 | 0.500 | **0.495** | 表达only |
| 12 | DeepCCI | 0.515 | 0.475 | 0.492 | 0.467 | 0.504 | **0.491** | 表达only |

## DeepLinc 关键发现
- 排名第5, 唯一的高档次空间深度学习方法 (Genome Biology, IF 10+)
- 只用表达特征达到 0.823 — 比用图像+表达的 SpatialGAT (0.744) 强
- 与 GCNG (0.817) 持平但更稳定 (std 0.023 vs 0.027)
- GSE299573 上超越 GCNG (0.819 vs 0.790) 和 XGBoost (0.814)
- 证明 VGAE + 对抗正则化 >> AE+GCN (DeepCCI 0.49)

**Why:** 12方法完整对比, 包含新集成的 DeepLinc
**How to apply:** `python benchmark/compare_results.py --chart --html`
