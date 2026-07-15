# SpaComNet — 空间转录组细胞通讯网络预测

基于多模态深度学习（组织图像 + 基因表达 + 基因调控网络）预测空间转录组中细胞间的通讯关系。

> **论文状态**: 进行中 | **代码状态**: 将随文章发表公开

---

## 快速开始

```powershell
$PY = "C:/Users/ASUS/.conda/envs/scn/python.exe"

# 跑 SpaComNet 单样本
& $PY -u train_v4.py `
  --benchmark_split benchmark_splits/GSE158704/GSM4797916_A1 `
  --result_dir benchmark_results/GSE158704/GSM4797916_A1/spacomnet `
  --device cuda:0

# 批量跑全部方法
& $PY benchmark/run_benchmark.py

# 查看对比结果
& $PY benchmark/compare_results.py --chart --html
```

---

## Benchmark 结果 (2026-07-15, 11 方法 × 5 样本, seed=42)

| # | Method | A1 | A2 | A3 | A4 | GSE299573 | Mean | 模态 |
|:--:|--------|:---:|:---:|:---:|:---:|:---:|:---:|------|
| 1 | SpatialGCN | 0.982 | 0.931 | 0.939 | 0.969 | **0.985** | **0.961** | 图像+表达 (transductive GCN) |
| 2 | ImageGCN | 0.976 | 0.930 | 0.933 | 0.968 | 0.982 | 0.958 | 图像 (transductive GCN) |
| 3 | **SpaComNet** | 0.931 | 0.925 | 0.938 | 0.944 | 0.964 | 0.940 | **全模态 (图像+表达+GRN)** |
| 4 | XGBoost | 0.945 | 0.947 | 0.907 | 0.898 | 0.814 | 0.902 | 图像+表达 PCA (ML) |
| 5 | GCNG | 0.801 | 0.818 | 0.863 | 0.812 | 0.790 | 0.817 | 表达 k-NN GCN |
| 6 | SpatialGAT | 0.832 | 0.649 | 0.719 | 0.703 | 0.818 | 0.744 | 图像+表达 (GAT) |
| 7 | stLearn | 0.815 | 0.819 | 0.788 | 0.809 | 0.500 | 0.746 | 表达+空间 (统计) |
| 8 | COMMOT | 0.642 | 0.658 | 0.676 | 0.636 | 0.501 | 0.623 | 表达+空间 (OT) |
| 9 | CellPhoneDB | 0.494 | 0.491 | 0.524 | 0.473 | 0.501 | 0.497 | 表达 only |
| 10 | CellChat | 0.493 | 0.490 | 0.520 | 0.472 | 0.500 | 0.495 | 表达 only |
| 11 | DeepCCI | 0.515 | 0.475 | 0.492 | 0.467 | 0.504 | 0.491 | 表达 only |

**关键发现**:
- Transductive GNN (SpatialGCN/ImageGCN) 用 adj_train + 图像特征在此任务上最强
- SpaComNet 整体第三，是唯一集成 GRN 和门控多模态融合的方法
- 表达-only 方法 (CellPhoneDB/CellChat/DeepCCI) 本质随机 — 表达数据无法预测空间通讯
- 多模态坍塌已修复：所有样本 Gate E 0.45-0.63

---

## 项目概述

### 输入 → 模型 → 输出

| 输入模态 | 维度 | 说明 |
|----------|------|------|
| 组织图像特征 | N × 100,352 | ResNet50 提取的 patch 特征 |
| 基因表达矩阵 | N × G (18K-36K) | 每个 spot 的基因表达量 |
| 基因调控网络 (GRN) | G × G | 转录因子-靶基因调控关系 |
| 空间坐标 | N × 2 | 细胞/spot 在组织中的位置 |

> **输出**: 细胞通讯邻接矩阵 [N × N]

### 模型架构

```
图像特征 ──→ Image Encoder ──┐
                              ├──→ Gated Fusion ──→ Attention ──→ Cell Encoder (GCN) ──→ 邻接矩阵
表达矩阵 ──→ Expression Encoder ──┘        ↑
                                           │
GRN ──────→ GRN Encoder ───→ gene_mean ───┘
```

核心创新：
- **门控多模态融合**: 动态学习图像和表达的融合权重，避免模态坍塌
- **GRN 编码器**: 将基因调控先验知识注入细胞表示
- **注意力机制**: 自动对齐基因级特征与细胞级特征
- **空间约束**: Cell Encoder 使用空间邻接图做 GCN 消息传递

---

## 环境安装

```bash
conda create -n scn python=3.10 -y && conda activate scn
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install scanpy scipy scikit-learn pandas numpy matplotlib seaborn
pip install tensorflow opencv-python pillow xgboost pyarrow
pip install cellphonedb commot stlearn  # 外部方法 (可选)
```

---

## 对比实验 (Benchmark)

### 所有方法

| 方法 | 类型 | 输入 | 说明 |
|------|------|------|------|
| SpatialGCN | GNN | adj_train + 图像PCA + 表达PCA | Transductive 最强基线 |
| ImageGCN | GNN | adj_train + 图像PCA | 纯图像 GNN |
| **SpaComNet** | 多模态 GNN | 图像 + 表达 + GRN + 空间邻接 | 我们的方法 |
| XGBoost | ML | 图像PCA + 表达PCA | 非深度基线 |
| GCNG | GNN | 表达k-NN图 + 图像PCA + 表达PCA | GCN 基线 |
| SpatialGAT | GNN | adj_train + GAT 注意力 | GAT 消融 |
| stLearn | 统计 | 表达 + 坐标 + LR pairs | 空间邻域 LR |
| COMMOT | OT | 表达 + 坐标 + LR pairs | 最优传输 |
| CellPhoneDB | LR 评分 | 表达 + LR pairs | 经典 LR 工具 |
| CellChat | LR 评分 | 表达 + LR pairs | 质量作用模型 |
| DeepCCI | DL | 表达 (AE+GCN) | scRNA-seq CCI |

### 运行流程

```powershell
# 第一步：准备统一数据划分
$PY benchmark/prepare_benchmark.py

# 第二步：批量跑
$PY benchmark/run_benchmark.py --only spatial_gcn,image_gcn,xgboost,gcng  # 核心基线
$PY benchmark/run_benchmark.py --only commot,stlearn,cellphonedb,cellchat,deepcci  # 外部方法
$PY benchmark/run_benchmark.py --only spacomnet  # SpaComNet

# 第三步：汇总
$PY benchmark/compare_results.py --chart --html
```

### 评估指标

- **ROC-AUC**: 主要指标
- **Average Precision (AP)**: PR 曲线下面积
- **Precision@K**: Top-K 精确率 (K=10, 50, 100)

### ⚠️ 数据泄露防护

以下做法会产生泄露（已修复）：
- ~~空间坐标作为 ML 特征~~ → XGBoost v2 已移除
- ~~空间邻接图做 GCN 消息传递~~ → GCNG v2 改用表达 k-NN 图
- ~~空间 k-NN 图做 GNN 消息传递~~ → SpatialGCN v2 改用 adj_train

---

## 项目结构

```
F:/SCN/
├── train_v4.py                  # 训练主脚本（普通 + benchmark 双模式）
├── model/args.py                # 配置中心
├── ablation_runner.py           # 批量消融
├── gate_diagnosis.py            # 门控坍塌诊断
├── process_data.py              # 数据预处理
├── benchmark/
│   ├── config.py / utils.py     # 共享配置与工具
│   ├── prepare_benchmark.py     # 数据划分
│   ├── run_benchmark.py         # 批量编排器
│   ├── compare_results.py       # 汇总报告 + 图表
│   ├── baselines/               # 核心基线 (XGBoost, GCNG, SpatialGCN 等)
│   └── external/                # 外部方法 wrapper (CellPhoneDB, COMMOT 等)
├── benchmark_splits/            # 固定划分数据 (5样本)
├── benchmark_results/           # 实验结果
├── benchmark_reports/           # 汇总图表
├── Dataset/                     # 原始数据（不上传 Git）
├── CLAUDE.md / HANDOVER.md / README.md
└── .vscode/                     # VS Code 配置
```

---

## 引用

论文发表后更新。
