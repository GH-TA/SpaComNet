# SpaComNet — 空间转录组细胞通讯网络预测

基于多模态深度学习（组织图像 + 基因表达 + 基因调控网络）预测空间转录组中细胞间的通讯关系。

> **论文状态**: 进行中 | **代码状态**: 将随文章发表公开

---

## 目录

- [快速开始](#快速开始)
- [项目概述](#项目概述)
- [环境安装](#环境安装)
- [数据准备](#数据准备)
- [训练模型](#训练模型)
- [消融实验](#消融实验)
- [对比实验 (Benchmark)](#对比实验-benchmark)
- [项目结构](#项目结构)
- [配置参考](#配置参考)
- [结果](#结果)

---

## 快速开始

```bash
# 1. 安装环境
conda create -n scn python=3.10 -y && conda activate scn
pip install torch scanpy scipy scikit-learn pandas numpy matplotlib xgboost pyarrow
pip install tensorflow opencv-python pillow  # 图像特征提取

# 2. 准备数据（首次运行）
python process_data.py

# 3. 训练模型（单个数据集）
# 先修改 model/args.py 中的 data_root 指向你的数据集
python train_v4.py

# 4. 跑对比实验
python benchmark/prepare_benchmark.py          # 生成统一数据划分
python benchmark/run_benchmark.py              # 批量跑所有基线
python benchmark/compare_results.py --chart    # 汇总结果+图表
```

---

## 项目概述

### 任务定义

**输入** → **模型** → **输出**

| 输入模态 | 维度 | 说明 |
|----------|------|------|
| 组织图像特征 | N × 100,352 | ResNet50 提取的 patch 特征 |
| 基因表达矩阵 | N × G (18K-36K) | 每个 spot 的基因表达量 |
| 基因调控网络 (GRN) | G × G | 转录因子-靶基因调控关系 |
| 空间坐标 | N × 2 | 细胞/spot 在组织中的位置 |

> **输出**: 细胞通讯邻接矩阵 [N × N]，预测哪些细胞之间存在通讯

### 模型架构

```
图像特征 ──→ Image Encoder ──┐
                              ├──→ Gated Fusion ──→ Attention ──→ Cell Encoder (GCN) ──→ 邻接矩阵
表达矩阵 ──→ Expression Encoder ──┘        ↑
                                           │
GRN ──────→ GRN Encoder ───→ gene_mean ───┘
```

核心创新：
- **门控多模态融合 (Gated Fusion)**: 动态学习图像和表达的融合权重，避免模态坍塌
- **GRN 编码器**: 将基因调控先验知识注入细胞表示
- **注意力机制**: 自动对齐基因级特征与细胞级特征
- **空间约束**: Cell Encoder 使用空间邻接图做 GCN 消息传递

---

## 环境安装

### 本地 Windows (RTX 5060 Ti)

```bash
# 创建环境
conda create -n scn python=3.10 -y
conda activate scn

# PyTorch (CUDA 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 核心依赖
pip install scanpy scipy scikit-learn pandas numpy matplotlib seaborn

# 图像处理 (特征提取)
pip install tensorflow opencv-python pillow

# 对比实验
pip install xgboost pyarrow
```

### AutoDL 服务器 (Linux)

```bash
# 服务器路径: /autodl-tmp/SpaComNet1/
cd /autodl-tmp/SpaComNet1
git clone https://github.com/GH-TA/SpaComNet.git .
pip install -r requirements.txt  # 如果有的话
```

### 验证安装

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import scanpy; print(f'Scanpy {scanpy.__version__}')"
```

---

## 数据准备

### 数据集目录结构

每个数据集需要以下结构：

```
Dataset/
└── GSE158704/                    # GEO 数据集
    └── GSM4797916_A1/            # 单个样本
        ├── spatial/
        │   ├── tissue_hires_image.png        # 组织切片图像
        │   ├── tissue_positions_list.csv     # 细胞坐标
        │   └── scalefactors_json.json        # 10X 缩放参数
        ├── raw_feature_bc_matrix/            # 10X 表达矩阵 (MTX格式)
        │   ├── matrix.mtx.gz
        │   ├── barcodes.tsv.gz
        │   └── features.tsv.gz
        ├── image_feature_sparse.npz          # 预提取图像特征 (稀疏格式, 可选)
        ├── image_feature_barcodes.txt        # 特征对应的 barcode
        └── patch/                            # 图像 patch (自动生成)
```

### 运行数据预处理

```bash
# 处理单个数据集
# 修改 model/args.py: data_root = 'Dataset/GSE175540'
python process_data.py

# 批量处理（自动发现子目录）
# 修改 model/args.py: data_root = 'Dataset/GSE158704'
python process_data.py
```

预处理流水线会自动：

1. **提取表达矩阵**: 从 10X MTX/H5 格式读取，过滤 in_tissue spots，保存为 `_count.tsv`
2. **提取图像特征**: 调用 `model/image_crop.py` 裁剪 patch → ResNet50 提取特征 → 保存为 `image_feature.csv`
3. **构建 GRN**: 从转录因子-靶基因数据库和配体-受体数据库构建基因调控网络
4. **生成邻接矩阵**: 基于空间坐标计算细胞间的空间邻近关系（k-NN 或半径图）
5. **同步坐标文件**: 采样后的坐标与表达矩阵 barcode 对齐

> **注意**: 图像特征提取是最慢的步骤（需要逐个 patch 跑 ResNet50）。如果已有预提取特征，将 `image_feature_sparse.npz` 放在样本根目录即可。

---

## 训练模型

### 配置

所有训练参数集中在 **`model/args.py`**，这是唯一的配置入口：

```python
# model/args.py 关键配置项

# 数据路径
data_root = 'Dataset/GSE175540'        # 单个数据集路径

# 训练参数
LEARNING_RATE = 1e-3
NUM_EPOCH = 200
DROPOUT = 0.3

# 多模态融合
FUSION_MODE = 'gated'                  # gated | concat | film | bifilm | hadamard
EXPR_PRIOR = 0.5                       # 门控先验 (0.5 = 表达和图像各一半)

# 损失权重
expr_recon_weight = 0.1                # 表达重建 loss 权重 (修复模态坍塌)
entropy_reg_weight = 0.5               # 熵正则权重
entropy_reg_target = 0.5               # 目标熵 (0.693 = 最大熵, 均匀门控)

# 消融模式
ablation_mode = None                   # None | img_only | expr_only | concat | no_entropy | ...
```

### 单数据集训练

```bash
# 1. 修改 model/args.py 中的 data_root
#    data_root = 'Dataset/GSE175540'

# 2. 运行训练
python train_v4.py
```

### 观察训练状态

训练中每 50 轮会打印门控诊断信息：

```
Epoch  50 | Loss: 0.8234 | Train: 0.9456 | Val: 0.9612 | Recon=0.0145 | Gate[E:0.352 I:0.648] H=0.642 | 23.5s
```

关键指标：
- **Gate[E:...]**: 表达权重，> 0.25 正常，< 0.15 表示门控坍塌
- **H=...**: 门控熵，> 0.55 正常（最大 0.693），< 0.3 坍塌
- **Recon=...**: 表达重建 loss，应随训练下降

### 门控坍塌诊断

如果 `Gate[E:...]` 太低（< 0.15），说明多模态退化为单模态：

```bash
# 运行门控诊断工具
python gate_diagnosis.py
```

**已知的坍塌修复方法**（已集成到当前代码）：
1. `expr_recon_weight` 从 0 → 0.1（新增表达重建 loss）
2. `entropy_reg_weight` 从 0.08 → 0.5（增强熵正则）
3. 增大 `EXPR_PRIOR` 给表达更高的初始权重

---

## 消融实验

### 什么是消融实验

系统性地关闭模型的某个组件，观察性能变化，验证每个组件的贡献。

### 批量运行

```bash
# 1. 在 model/args.py 配置消融列表
# ABLATION_LIST = [None, 'no_swa', 'img_only', 'expr_only', 'concat',
#                  'no_hard_neg', 'no_entropy', 'reduce_over', 'no_reduce']
# data_root = ['Dataset/GSE175540', 'Dataset/GSE225475', 'Dataset/GSE299573']

# 2. 运行
python ablation_runner.py                    # 全量跑
python ablation_runner.py --force            # 忽略进度重跑
python ablation_runner.py --only no_swa      # 只跑指定消融
python ablation_runner.py --from 3           # 从第3个配置开始
```

### 消融模式说明

| 模式 | 含义 | 目的 |
|------|------|------|
| `None` | 完整模型 (gated fusion) | 基准性能 |
| `img_only` | 仅图像特征 | 验证图像贡献 |
| `expr_only` | 仅表达特征 | 验证表达贡献 |
| `concat` | 简单拼接融合 | 对比门控融合 |
| `film` / `bifilm` / `hadamard` | 不同融合策略 | 消融融合方式 |
| `no_entropy` | 去掉熵正则 | 验证熵正则必要性 |
| `no_swa` | 去掉 SWA | 验证 SWA 贡献 |
| `no_hard_neg` | 无困难负样本挖掘 | 验证负采样策略 |
| `reduce_over` / `no_reduce` | 容量消融 | 验证模型容量 |

---

## 对比实验 (Benchmark)

### 概述

与基线方法的公平对比，验证 SpaComNet 多模态融合的必要性。

| 方法 | 类型 | 输入 | 说明 |
|------|------|------|------|
| **XGBoost** | 传统 ML | 表达PCA + 图像PCA | 非深度基线，验证 DL 是否必要 |
| **GCNG** | 图神经网络 | 表达PCA + 图像PCA + 表达k-NN图 | 纯 GCN 基线，去掉所有高级组件 |
| **SpaComNet** | 多模态 DL | 图像 + 表达 + GRN + 空间邻接 | 我们的方法 |

### 运行流程

```bash
# Windows 环境变量（避免 GBK 编码问题）
PY="C:/Users/ASUS/.conda/envs/scn/python.exe"

# ====== 第一步：准备统一数据划分 ======
# 为所有方法生成固定的 train/val/test split（seed=42）
$PY benchmark/prepare_benchmark.py

# 只处理某个数据集
$PY benchmark/prepare_benchmark.py --dataset GSE158704

# 覆盖已有划分
$PY benchmark/prepare_benchmark.py --force

# ====== 第二步：跑各个基线 ======
# XGBoost
$PY -m benchmark.baselines.xgboost_baseline \
    --split_dir benchmark_splits/GSE158704/GSM4797917_A2 \
    --result_dir benchmark_results/GSE158704/GSM4797917_A2/xgboost \
    --device cuda:0

# GCNG
$PY -m benchmark.baselines.gcng_baseline \
    --split_dir benchmark_splits/GSE158704/GSM4797917_A2 \
    --result_dir benchmark_results/GSE158704/GSM4797917_A2/gcng \
    --device cuda:0 --epochs 500

# ====== 第三步：批量跑所有样本 ======
$PY benchmark/run_benchmark.py --only xgboost,gcng

# ====== 第四步：汇总结果 ======
$PY benchmark/compare_results.py --chart --html
```

### 评估指标

所有方法使用**完全相同**的 train/val/test 划分，在同一测试集上报告：

- **ROC-AUC**: 接收者操作特征曲线下面积（主要指标）
- **Average Precision (AP)**: 精确率-召回率曲线下面积
- **Precision@K**: Top-K 预测的精确率（K=10, 50, 100）

### 数据泄露防护

> ⚠️ **重要**: 基线方法**不能**使用以下信息（否则会虚高 5-10%）：
> - 空间坐标作为特征（标签由空间邻近定义）
> - 空间邻接矩阵做消息传递（GCN 会直接学会空间结构）

当前代码已修复这些问题，详见 `CLAUDE.md` 中的「基线数据泄露修复」。

---

## 项目结构

```
F:/SCN/
│
├── train_v4.py                  # 🔴 训练主脚本（唯一训练入口）
├── ablation_runner.py           # 批量消融编排器
├── gate_diagnosis.py            # 门控坍塌诊断工具
├── process_data.py              # 数据预处理流水线
│
├── model/                       # 模型相关代码
│   ├── args.py                  # 🔴 唯一配置入口（所有超参）
│   ├── image_crop.py            # 图像 patch 裁剪 + ResNet50 特征提取
│   ├── create_link_matrix.py    # GRN 构建 + 邻接矩阵生成
│   └── models.py                # 旧版模型定义（已废弃，仅供参考）
│
├── benchmark/                   # 对比实验管线
│   ├── config.py                # Benchmark 配置
│   ├── prepare_benchmark.py     # 数据划分（train/val/test split）
│   ├── run_benchmark.py         # 批量编排器
│   ├── compare_results.py       # 汇总报告 + 可视化
│   ├── utils.py                 # 工具函数
│   └── baselines/
│       ├── xgboost_baseline.py  # XGBoost 基线
│       └── gcng_baseline.py     # GCNG 基线（纯 GCN）
│
├── Dataset/                     # 数据集（不进入 Git）
│   ├── L_R_file/                # 配体-受体数据库
│   ├── TFTG/                    # 转录因子-靶基因数据库
│   └── GSE*/                    # 各 GEO 数据集
│
├── result/                      # 训练结果
│   └── analysis/                # 消融分析图表
│
├── benchmark_splits/            # Benchmark 数据划分
├── benchmark_results/           # Benchmark 结果
│
├── archive/                     # 历史版本存档
│
├── CLAUDE.md                    # 项目上下文文档（给 Claude）
├── README.md                    # 本文件（使用说明书）
└── .gitignore
```

---

## 配置参考

`model/args.py` 中的完整配置项：

### 数据路径
```python
data_root = 'Dataset/GSE175540'     # 数据集根目录
platform = '10X'                    # 平台类型: 10X | HDST | slideseq | merfish
tf_target_file_path = 'Dataset/TFTG/...'  # 转录因子数据库
l_r_file_path = 'Dataset/L_R_file/...'    # 配体-受体数据库
```

### 训练超参
```python
LEARNING_RATE = 1e-3
NUM_EPOCH = 200
BATCH_SIZE = 64
DROPOUT = 0.3
HIDDEN_SIZE = 512
LATENT_SIZE = 256
```

### 多模态融合
```python
FUSION_MODE = 'gated'               # gated | concat | film | bifilm | hadamard
EXPR_PRIOR = 0.5                    # 门控先验
USE_GAT = False                     # 是否使用 GAT 替代 GCN
```

### 损失函数
```python
expr_recon_weight = 0.1             # 表达重建 MSE loss
entropy_reg_weight = 0.5            # 门控熵正则
entropy_reg_target = 0.5            # 目标熵
```

### 消融实验
```python
ablation_mode = None                # 单次训练设为 None
ABLATION_LIST = [...]               # 批量消融列表
DATASET_LIST = [...]                # 批量数据集列表
```

---

## 结果

### 消融实验核心发现

| 消融模式 | 相对全模型变化 | 说明 |
|----------|:---:|------|
| img_only | -0.27% | 图像几乎承担全部预测能力 |
| expr_only | 大幅下降 | 纯表达效果差 |
| no_entropy | 几乎无影响 | **修复前**熵正则权重太低 |

→ **根因诊断**: 多模态门控坍塌到 image-only，表达数据未利用  
→ **修复**: 新增表达重建 loss + 增强熵正则权重

### Benchmark 对比结果 (GSE158704, 4样本均值)

| 方法 | ROC-AUC | 输入模态 |
|------|:---:|------|
| **XGBoost** | 0.924 | 表达PCA + 图像PCA（无空间坐标） |
| **GCNG** | 0.824 | 表达PCA + 图像PCA + 表达k-NN图（无空间邻接） |
| **SpaComNet (修复前)** | ~0.947 | 图像+表达+GRN+空间邻接（门控坍塌中） |
| **SpaComNet (修复后)** | 待跑 | 同上（修复了坍塌） |

### 代码同步

```bash
# 本地 → GitHub
git add . && git commit -m "描述改动" && git push

# 服务器 ← GitHub
cd /autodl-tmp/SpaComNet1 && git pull
```

---

## 引用

论文发表后更新引用信息。

## 许可证

代码将在文章发表后公开，许可证待定。
