---
name: deeplinc-integration
description: DeepLinc benchmark integration status and results
metadata:
  type: project
---

# DeepLinc 集成 (2026-07-15)

**方法**: DeepLinc (Li & Yang, *Genome Biology*, 2022) — VGAE + 对抗正则化的空间 CCI 方法
**来源**: 师姐建议添加, 清华大学 杨雪瑞组
**代码**: `F:/SCN/benchmark/external/deeplinc_wrapper.py`
**GitHub**: https://github.com/xryanglab/DeepLinc

## 实现细节
- VGAE Encoder: 2层 GCN (GraphConvSparse from train_v4.py) → μ, logσ → reparameterize → Z
- Decoder: 内积 Z@Z^T
- Discriminator: 3层 MLP (128→64→32→1), 区分 Z ~ N(0,I) vs Z from encoder
- 训练: 交替优化 (1 discriminator step + 1 generator step)
- 消息传递图: `adj_train` (避免空间k-NN泄露, 与 SpatialGCN v2 一致)
- 节点特征: 表达矩阵 PCA 256维
- 泄露检查: test edges in graph = 0%

## Benchmark 结果 (300 epochs, seed=42)
| Sample | ROC-AUC |
|--------|:---:|
| A1 | 0.8015 |
| A2 | 0.8111 |
| A3 | 0.8267 |
| A4 | 0.8548 |
| GSE299573 | 0.8194 |
| **Mean** | **0.8227** |

排名: 12个方法中第5 (在 XGBoost 0.902 和 GCNG 0.817 之间)
- 比 DeepCCI (0.49) 强 33 个点 — 空间信息价值巨大
- 比 stLearn (0.746) 强 8 个点 — VGAE 优于统计方法
- 只用表达特征, 比 SpatialGAT (0.744) 强 — VGAE 比 GAT 稳定
- 稳定性极好 (std 0.023)

**Why:** 师姐要求的对比实验, 补齐了空间深度学习方法的对比
**How to apply:** `python benchmark/run_benchmark.py --only deeplinc`

## 管道集成
- `benchmark/config.py`: BENCHMARK_METHODS 中 'deeplinc' 在 'deepcci' 和 'spacomnet' 之间
- `benchmark/run_benchmark.py`: METHOD_SCRIPT 中 'deeplinc' 映射到 wrapper
