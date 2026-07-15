# SpaComNet 项目交接文档

> 最后更新: 2026-07-15 晚间 | 作者: ygh

---

## 一、当前状态总览

### ✅ 已完成

| 模块 | 状态 | 关键结果 |
|------|:--:|------|
| 多模态坍塌修复 | ✅ | Gate E: 0.05→0.55 |
| 数据泄露修复 | ✅ | Spatial k-NN→adj_train |
| 12方法完整Benchmark | ✅ | 包括 DeepLinc |
| DeepLinc 集成 | ✅ | Mean=0.823, 排名第5 |
| 少样本实验框架 | ✅ | run_few_shot.py + compare_few_shot.py |
| 少样本 A1 初测 | ✅ | XGBoost/SpatialGCN 完成 |

### 🔴 待决策

- **SpaComNet 少样本崩溃**: 全矩阵 BCE 在 20% 边时彻底失败 (ROC=0.51)
  - 选项 A: 诚实接受限制，转做任务一（跨区域泛化）
  - 选项 B: 加 `--edge_level_loss` 修复 SpaComNet

### 📋 四个新 CCI 任务进度

| # | 任务 | 状态 | 备注 |
|---|------|:--:|------|
| 3 | 少样本预测 | 🔴 A1 部分完成 | SpaComNet需修复, XGBoost/SpatialGCN正常 |
| 1 | 跨区域泛化 | ⬜ 未开始 | 按空间坐标划分 |
| 2 | 细胞类型间通讯 | ⬜ 未开始 | |
| 4 | 通讯方向预测 | ⬜ 未开始 | |
| Benchmark 管线 | ✅ | 11方法×5样本完整运行 |
| VS Code 配置 | ✅ | launch.json + tasks.json + settings.json |
| 文档 | ✅ | CLAUDE.md + HANDOVER.md + README.md |

### 🔴 待决策

- SpatialGCN/ImageGCN 在纯链路预测上赢 SpaComNet (~0.96 vs ~0.94)
- 论文方向待定：强调可解释性 / 换任务 / 改进模型

---

## 二、Benchmark 最终结果 (11 方法 × 5 样本)

| # | Method | A1 | A2 | A3 | A4 | Visium | GSE299573 | Overall |
|:--:|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | SpatialGCN | **0.982** | 0.931 | 0.939 | 0.969 | 0.955 | **0.985** | **0.961** |
| 2 | ImageGCN | 0.976 | 0.930 | 0.933 | 0.968 | 0.952 | 0.982 | 0.958 |
| 3 | **SpaComNet** | 0.931 | 0.925 | 0.938 | 0.944 | 0.934 | 0.964 | 0.940 |
| 4 | XGBoost | 0.945 | **0.947** | 0.907 | 0.898 | 0.924 | 0.814 | 0.902 |
| 5 | GCNG | 0.801 | 0.818 | 0.863 | 0.812 | 0.824 | 0.790 | 0.817 |
| 6 | SpatialGAT | 0.832 | 0.649 | 0.719 | 0.703 | 0.726 | 0.818 | 0.744 |
| 7 | stLearn | 0.815 | 0.819 | 0.788 | 0.809 | 0.808 | 0.500 | 0.746 |
| 8 | COMMOT | 0.642 | 0.658 | 0.676 | 0.636 | 0.653 | 0.501 | 0.623 |
| 9 | CellPhoneDB | 0.494 | 0.491 | 0.524 | 0.473 | 0.496 | 0.501 | 0.497 |
| 10 | CellChat | 0.493 | 0.490 | 0.520 | 0.472 | 0.494 | 0.500 | 0.495 |
| 11 | DeepCCI | 0.515 | 0.475 | 0.492 | 0.467 | 0.487 | 0.504 | 0.491 |

### 方法特征矩阵

| Method | 图像 | 表达 | GRN | 消息传递图 | 注意力 | 训练 |
|--------|:--:|:--:|:--:|------|:--:|:--:|
| SpatialGCN | PCA | PCA | — | adj_train | — | GNN |
| ImageGCN | PCA | — | — | adj_train | — | GNN |
| **SpaComNet** | ✅ | ✅ | ✅ | 空间邻接 | ✅ | GNN |
| XGBoost | PCA | PCA | — | — | — | ML |
| GCNG | PCA | PCA | — | 表达 k-NN | — | GNN |
| SpatialGAT | PCA | PCA | — | adj_train | ✅ (GAT) | GNN |

---

## 三、关键发现

1. **Transductive GNN 最强**: SpatialGCN/ImageGCN 用 adj_train + 图像 PCA，在全样本上都赢。标准图补全范式在此任务上天然强大。
2. **SpaComNet #3**: 稳定且强 (0.94)，但不是最强。GRN/gate/attention 的复杂度未转化为纯链路预测的性能优势。
3. **表达-only 全部随机**: CPB/Chat/DeepCCI ≈ 0.50。表达数据无法预测空间通讯——这是生物学事实。
4. **SpatialGAT 训练困难**: 自定义多头 GAT 无 BN → 不如简单 GCN。
5. **⚠️ 数据泄露历史**: 空间 k-NN 图与测试边重叠 60%+。必须用 adj_train 或表达图。

---

## 四、SpaComNet 论文方向 (待讨论)

**问题**: SpatialGCN/ImageGCN 在纯链路预测上赢 SpaComNet。

**选项**:
- **A**: 接受 GCN 更强, 强调 SpaComNet 的生物可解释性 (gate weights + GRN pathways)
- **B**: 换 benchmark 任务 (异型通讯/跨区域/少样本/扰动预测)
- **C**: 改进 SpaComNet (用 adj_train 做消息传递 + 对比学习)

---

## 五、如何运行

```powershell
$PY = "C:/Users/ASUS/.conda/envs/scn/python.exe"

# 全部方法
& $PY benchmark/run_benchmark.py

# 指定方法
& $PY benchmark/run_benchmark.py --only spatial_gcn,image_gcn,xgboost

# 汇总
& $PY benchmark/compare_results.py --chart --html
```

---

## 六、代码同步

当前在 `benchmark-integration` 分支，未合并到 master。
```bash
git checkout benchmark-integration
git add . && git commit -m "描述" && git push origin benchmark-integration
```
