---
name: few-shot-results-2026-07-15
description: Few-shot CCI experiment: VGAE crash fixed, 114/135 runs complete, key findings
metadata:
  type: project
---

# 少样本通讯预测 — 完整实验记录 (2026-07-15)

## 修复前 → 修复后

| 方法 | 20% edges (修复前) | 20% edges (修复后) | 100% edges |
|------|:---:|:---:|:---:|
| SpaComNet | **0.508** (崩溃) | **0.578** | 0.931 |
| SpatialGCN | 0.804 | 0.678 | 0.961 |
| XGBoost | 0.925 | 0.734 | 0.945 |

## 完整结果 (114/135 runs, 3样本×3种子)

| Method | 5% | 10% | 20% | 50% | 100% |
|--------|:---:|:---:|:---:|:---:|:---:|
| XGBoost | 0.719 | 0.733 | 0.734 | 0.716 | 0.725 |
| SpatialGCN | 0.641 | 0.646 | 0.678 | 0.793 | 0.961 |
| SpaComNet | 0.577 | 0.571 | 0.578 | 0.712* | 0.893* |

> * SpaComNet 50%/100% 错误使用了 --few_shot 边级损失。代码已修复 (ratio>=0.5 不用 --few_shot)，需重跑。

## 修复细节

### VGAE 崩溃根因
全矩阵 BCE 对 N² 所有位置计算损失。20% 边时正边仅占 0.003%，模型最优策略是「全预测零」→ ROC 0.508。

### 修复方案: `train_v4.py` --few_shot 模式
1. `edge_level_bce_loss()`: 只对 (正边 + 负采样) 计算 BCE，正负比可控
2. 温度缩放 (τ=0.2): VGAE 的 L2 归一化限制 sigmoid 到 [0.27,0.73]，温度缩放将其扩展为 [0.007,0.993]
3. 策略: ratio < 0.5 用 edge-level loss，>= 0.5 用全矩阵 BCE
4. Hard neg 权重降低 (0.03x vs 0.3x): 防止其量级碾压 BCE

### 尝试过的不生效优化
- 去掉 L2 归一化 → loss 爆炸到 310
- 去掉 KL loss → ROC 下降 (0.60→0.56)
- 降低模型容量 → 无帮助
- 提高负采样 100:1 → 无帮助 (50:1 足够)

## 为什么 SpaComNet 追不上 SpatialGCN

根本原因：VGAE 架构参数多 (~5M vs ~50K)，1274 条训练边不足以学习。KL 正则化约束 latent space，与「推开非边」的链接预测目标冲突。SpaComNet 的 GRN/gating/attention 在极端稀疏时贡献噪声而非信号。

论文中的定位：SpaComNet 在数据充足时表现好，在少样本时不崩溃但也不突出。真正的优势在其他任务（跨区域泛化、跨细胞类型、方向预测）。

**Why:** 少样本是四个新 CCI 任务之一，当前 benchmark 已完成 85%
**How to apply:** 新会话：等后台跑完 → 重跑 SpaComNet 50%/100% → 生成图表 → 决定下一步任务
