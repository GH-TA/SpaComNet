# SpaComNet — 空间转录组细胞通讯网络预测

**Spa**tial **Com**munication **Net**work: 基于多模态图神经网络的空间转录组细胞通讯预测模型。

---

## 目录

1. [环境配置](#环境配置)
2. [项目结构](#项目结构)
3. [数据准备](#数据准备)
4. [运行 Benchmark](#运行-benchmark)
5. [服务器部署](#服务器部署)
6. [结果解读](#结果解读)
7. [常见问题](#常见问题)

---

## 环境配置

### Conda 环境创建

```bash
# 创建 Python 3.10 环境
conda create -n scn python=3.10 -y
conda activate scn

# PyTorch (根据 CUDA 版本选择)
# CUDA 12.1:
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
# CUDA 11.8:
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118

# 科学计算
pip install numpy scipy pandas scikit-learn

# 单细胞分析
pip install scanpy

# XGBoost
pip install xgboost

# 可视化
pip install matplotlib seaborn
```

### 验证安装

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
python -c "import scanpy; print(f'scanpy: {scanpy.__version__}')"
```

### 硬件要求

| 样本规模 | 最小 GPU 显存 | 推荐 GPU |
|---------|:-----------:|:-------:|
| < 3000 细胞 | 8 GB | RTX 3060 |
| 3000-8000 细胞 | 16 GB | RTX 4060 Ti |
| > 8000 细胞 | 24 GB | RTX 4090 / A5000 |

---

## 项目结构

```
SCN/
├── train.py                        # 训练入口 (支持 benchmark/few_shot/cross_region/directed)
├── train_v4.py                     # [备份] 旧版，一周后删除
├── File_organization.py            # 第1步: 整理 GEO 原始数据 → Dataset/
├── process_data.py                 # 第2步: 处理特征 (GRN/图像/邻接矩阵)
├── model/                          # 模型核心库
│   ├── __init__.py                 # 公开 API 导出
│   ├── args.py                     # 全局配置 (超参/消融/路径)
│   ├── layers.py                   # 基础层: GraphConvSparse, VGAE, Linear_Encoder, AttentionFusion
│   ├── fusion.py                   # 融合模块: GatedFusion, FiLMFusion, Hadamard... (7种)
│   ├── spacomnet.py                # SpaComNet 主模型 (含有向 bilinear 解码器)
│   ├── training.py                 # 损失函数 + 训练工具 (focal/edge_bce/knn_graph/hard_neg...)
│   ├── models.py                   # [兼容] 旧版 re-export
│   ├── create_link_matrix.py       # GRN + 空间邻接矩阵构建
│   ├── image_crop.py               # ResNet50 图像特征提取
│   └── metrics.py                  # 评估指标
├── benchmark/
│   ├── config.py                   # Benchmark 配置 + 方法注册表
│   ├── prepare_benchmark.py        # 数据预处理: 生成固定 train/val/test 划分
│   ├── run_benchmark.py            # 标准 benchmark 编排器 (12 方法)
│   ├── compare_results.py          # 汇总 + 图表生成
│   ├── utils.py                    # 共享工具 (load/save/metrics/split)
│   ├── run_few_shot.py             # 少样本 benchmark 编排器
│   ├── prepare_cross_region.py     # 跨区域: 按空间坐标划分左右半区
│   ├── run_cross_region.py         # 跨区域 benchmark 编排器
│   ├── prepare_directed_cci.py     # 有向 CCI: L-R 数据库 → 有向邻接
│   ├── prepare_benchmark_directed.py # 有向数据划分
│   ├── run_directed_benchmark.py   # 有向 benchmark 编排器
│   ├── compare_directed_benchmark.py # 有向结果对比
│   └── baselines/                  # 基线方法 (XGBoost, GCNG, SpatialGCN...)
├── Dataset/                        # 原始数据 (GEO 下载，不上传 Git)
├── benchmark_splits/               # 预处理后的固定数据划分
├── benchmark_results/              # 实验结果输出
└── benchmark_reports/              # 汇总图表 + HTML 报告
```

---

## 完整工作流 (5 步)

从原始 GEO 数据到 benchmark 结果，按顺序运行以下步骤：

```
第1步                  第2步              第3步                 第4步          第5步
File_organization.py → process_data.py → prepare_benchmark.py → train.py → run_benchmark.py
 (整理GEO原始数据)      (生成GRN/图像特征)   (生成固定划分)         (训练模型)   (批量评估)
```

### Step 1: 整理原始数据

```bash
python File_organization.py
```
从 GEO 下载的 `.tar.gz` 压缩包 → 自动解压、扁平化、标准化命名 → `Dataset/GSE*/GSM*/`

### Step 2: 处理特征

```bash
python process_data.py
```
读取 `Dataset/` 中的样本 → 生成 GRN 矩阵、ResNet50 图像特征、空间邻接矩阵 → 保存到各样本的 `spatial/` 目录

### Step 3: 准备 Benchmark 划分

```bash
# 标准划分 (85/15 train/test, seed=42)
python benchmark/prepare_benchmark.py

# 有向 CCI (需先运行标准划分)
python benchmark/prepare_directed_cci.py
python benchmark/prepare_benchmark_directed.py

# 跨区域泛化
python benchmark/prepare_cross_region.py --k 10
```
输出: `benchmark_splits/<dataset>/<sample>/` (split.npz + features.npz)

### Step 4: 训练模型

```bash
# 标准模式
python train.py \
    --benchmark_split benchmark_splits/GSE158704/GSM4797916_A1 \
    --result_dir benchmark_results/GSE158704/GSM4797916_A1/spacomnet \
    --device cuda:0

# 有向模式 (Bilinear 解码器: Z_send @ W @ Z_recv.T)
python train.py \
    --benchmark_split benchmark_splits/GSE158704/GSM4797916_A1_directed \
    --result_dir benchmark_results/_directed/GSM4797916_A1/spacomnet \
    --device cuda:0 --directed

# 实验性 flags: --edge_dropout 0.3  --spatial_msg  --few_shot
```

### Step 5: 运行 Benchmark

```bash
# 标准 benchmark
python benchmark/run_benchmark.py --only spacomnet,xgboost --device cuda:0

# 有向 benchmark
python benchmark/run_directed_benchmark.py --methods spacomnet,xgboost --device cuda:0

# 跨区域 benchmark
python benchmark/run_cross_region.py --methods spacomnet,spatial_gcn,xgboost --device cuda:0

# 汇总结果
python benchmark/compare_results.py --chart --html
python benchmark/compare_directed_benchmark.py --chart --html
```

---

## 数据准备

### 1. 原始数据获取

从 GEO 下载原始数据后，按以下结构组织到 `Dataset/` 目录：

```
Dataset/
├── GSE158704/
│   └── GSM4797916_A1/
│       ├── spatial/
│       │   ├── tissue_positions_list.csv    # 空间坐标
│       │   ├── image_feature.csv            # ResNet50 图像特征 (100,352 维)
│       │   ├── adjacency_matrix.csv         # 通讯邻接矩阵 (ground truth)
│       │   └── *_GRAN_matrix.csv            # 基因调控网络 (GRN)
│       ├── patch/                           # 组织图像 patches
│       └── raw_feature_bc_matrix/           # 10X 格式表达矩阵
│           ├── barcodes.tsv.gz
│           ├── features.tsv.gz
│           └── matrix.mtx.gz
└── GSE299573/
    └── GSM9040999_square/
        └── ... (同上结构)
```

### 2. 生成 Benchmark 划分

生成固定的 85/15 train/test 划分 (seed=42)，所有方法共用：

```bash
python benchmark/prepare_benchmark.py
```

输出: `benchmark_splits/<dataset>/<sample>/`
- `split.npz` — 训练/验证/测试边 + 邻接矩阵
- `features.npz` — 表达矩阵 + 图像特征 + 空间坐标

### 3. 生成跨区域划分 (任务一)

按空间 X 坐标中位数将细胞分为左右两半，使用空间 k-NN 图做消息传递：

```bash
python benchmark/prepare_cross_region.py --k 10
```

输出: `benchmark_splits/<dataset>/<sample>_cross_region/`

### 4. 生成细胞类型标注 (任务二，可选)

```bash
python benchmark/annotate_cell_types.py --resolution 0.8
```

---

## 运行 Benchmark

### 标准 Benchmark (全数据链路预测)

```bash
# 先 dry-run 确认配置
python benchmark/run_benchmark.py --only xgboost,spatial_gcn --dry-run

# 分批运行 (避免 GPU OOM)
python benchmark/run_benchmark.py \
    --only xgboost,gcng,image_gcn,spatial_gcn,spatial_gat \
    --device cuda:0

python benchmark/run_benchmark.py \
    --only spacomnet \
    --device cuda:0

# 汇总结果 + 生成图表
python benchmark/compare_results.py --chart --html
```

### 少样本 Benchmark (任务三)

```bash
# 3 方法 × 5 比例 × 3 种子 × 3 样本 = 135 runs
python benchmark/run_few_shot.py \
    --samples GSM4797916_A1,GSM4797918_A3,GSM9040999_square \
    --methods spacomnet,spatial_gcn,xgboost \
    --ratios 0.05,0.10,0.20,0.50,1.00 \
    --seeds 42,123,456 \
    --device cuda:0

# 生成性能曲线
python benchmark/compare_few_shot.py --chart --html
```

输出: `benchmark_reports/few_shot_curve.png` + `few_shot_report.html`

### 跨区域泛化 Benchmark (任务一)

```bash
# 需先运行 prepare_cross_region.py

# 3 方法 × 5 样本 = 15 runs
python benchmark/run_cross_region.py \
    --methods spacomnet,spatial_gcn,xgboost \
    --device cuda:0
```

### 跨细胞类型评估 (任务二)

```bash
# 需先运行 annotate_cell_types.py
# 复用标准 benchmark 的已有预测，仅改变评估过滤条件
python benchmark/evaluate_cross_cell_type.py --chart
```

---

## 服务器部署

### 从 GitHub 拉取项目

```bash
git clone https://github.com/GH-TA/SCN.git
cd SCN
git checkout benchmark-integration

# 确认代码版本
git log --oneline -5
```

### 服务器环境配置

```bash
# 1. 创建 conda 环境
conda create -n scn python=3.10 -y
conda activate scn

# 2. 确认 CUDA 版本
nvidia-smi  # 查看右上角 CUDA Version

# 3. 安装 PyTorch (匹配 CUDA 版本)
#    CUDA 12.x:
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
#    CUDA 11.x:
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118

# 4. 安装其他依赖
pip install numpy scipy pandas scikit-learn scanpy xgboost matplotlib seaborn

# 5. 验证
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### 上传数据到服务器

```bash
# 方法1: rsync (断点续传，推荐)
rsync -avP --progress Dataset/ user@server:/path/to/SCN/Dataset/

# 方法2: scp
scp -r Dataset/ user@server:/path/to/SCN/
```

**注意**: `Dataset/` 包含大文件 (GRN 可达 2GB, 图像特征可达 1.3GB)。

### 服务器训练完整流程 (从头开始)

```bash
# === 激活环境 ===
conda activate scn
cd /path/to/SCN

# === Step 1: 确认数据完整 ===
ls Dataset/GSE158704/GSM4797916_A1/spatial/
# 应包含: tissue_positions_list.csv, image_feature.csv, adjacency_matrix.csv, *_GRAN_matrix.csv

# === Step 2: 生成划分 ===
python benchmark/prepare_benchmark.py

# === Step 3: 标准 Benchmark ===
screen -S bench_std
python benchmark/run_benchmark.py --only xgboost,gcng,spatial_gcn,image_gcn,spatial_gat --device cuda:0
# Ctrl+A, D 断开

screen -S bench_spacomnet
python benchmark/run_benchmark.py --only spacomnet --device cuda:0

# 汇总
python benchmark/compare_results.py --chart --html

# === Step 4: 少样本 Benchmark ===
screen -S bench_fewshot
python benchmark/run_few_shot.py \
    --samples GSM4797916_A1,GSM4797918_A3,GSM9040999_square \
    --methods spacomnet,spatial_gcn,xgboost \
    --ratios 0.05,0.10,0.20,0.50,1.00 \
    --seeds 42,123,456 \
    --device cuda:0
python benchmark/compare_few_shot.py --chart --html

# === Step 5: 跨区域 Benchmark ===
python benchmark/prepare_cross_region.py --k 10

screen -S bench_crossregion
python benchmark/run_cross_region.py \
    --methods spacomnet,spatial_gcn,xgboost \
    --device cuda:0

# === Step 6 (可选): 跨细胞类型评估 ===
python benchmark/annotate_cell_types.py --resolution 0.8
python benchmark/evaluate_cross_cell_type.py --chart
```

### 使用 screen 保持后台运行

```bash
screen -S <session_name>     # 创建新会话
# 在会话内: Ctrl+A, D          # 断开 (训练继续)
screen -ls                    # 列出所有会话
screen -r <session_name>     # 重新连接

# 推荐为每个任务创建独立会话
screen -S bench_std
screen -S bench_fewshot
screen -S bench_crossregion
```

### nohup 方式

```bash
nohup python ablation_runner.py > run.log 2>&1 &
tail -f run.log   # 查看实时日志
```

### 监控训练进度

```bash
# GPU 监控
watch -n 2 nvidia-smi

# 或使用 nvitop (更友好)
pip install nvitop
nvitop

# 查看进度
cat benchmark_results/_cross_region/progress.json

# 查看当前跑的样本
ls -lt benchmark_results/_cross_region/*/spacomnet/best_model.pth
```

### 门控诊断

训练日志中每 50 轮打印一次门控状态：

```
[门控诊断 Epoch 50] 表达:0.6776 图像:0.3224 熵:0.6277
```

| 指标 | 正常范围 | 异常 |
|------|----------|------|
| 表达权重 (E) | > 0.25 | < 0.15 → 门控坍塌 |
| 门控熵 | > 0.55 | < 0.4 → 模态坍缩 |
| Val ROC | 持续上升 | 停滞不涨 |

如出现异常，检查 `train.py` 输出中的 `!! 警告：表达权重过低`。

---

## 结果解读

### 输出文件

```
benchmark_results/<dataset>/<sample>/<method>/
├── metrics.json         # 核心指标: roc_auc, average_precision, precision_at_k
├── predictions.npz      # 预测矩阵 (adj_pred / comm_matrix / scores)
├── runtime.json         # 运行统计 (耗时, 参数, 细胞数)
└── best_model.pth       # 最优模型权重
```

### 标准 Benchmark 排名 (12 方法 × 5 样本, seed=42)

| # | Method | Mean ROC | 类型 |
|:--:|--------|:---:|------|
| 1 | SpatialGCN | 0.961 | GCN + adj_train + Image+Expr |
| 2 | ImageGCN | 0.958 | GCN + adj_train + Image |
| 3 | **SpaComNet** | 0.940 | 多模态 VGAE + GRN + Gate |
| 4 | XGBoost | 0.902 | 梯度提升树 |
| 5 | DeepLinc | 0.823 | VGAE + 对抗正则化 |

### 少样本结果 (3 样本 × 3 种子, 135 runs)

| Method | 5% | 10% | 20% | 50% | 100% |
|--------|:---:|:---:|:---:|:---:|:---:|
| SpatialGCN | 0.641 | 0.646 | 0.687 | 0.827 | 0.969 |
| XGBoost | 0.719 | 0.733 | 0.741 | 0.747 | 0.755 |
| SpaComNet | 0.577 | 0.571 | 0.581 | 0.784 | 0.911 |

---

## 常见问题

### CUDA Out of Memory

```bash
# 只跑小样本
python benchmark/run_benchmark.py --only spacomnet --datasets GSE158704

# 或降低模型容量 (修改 model/args.py)
# HIDDEN_SIZE = 256  (原 512)
# LATENT_SIZE = 128   (原 256)
```

### 训练很慢

```bash
# 确认 GPU 在使用
nvidia-smi

# 如果 GPU 利用率低，检查是否数据加载受阻
# SpaComNet 在 3000 细胞以下用 dense graph (快)，以上用 sparse (慢但省内存)
```

### 从中断处继续

所有 runner 脚本自动跳过已完成条目 (通过 `progress.json`):

```bash
# 直接重新运行相同命令即可
python benchmark/run_few_shot.py ... --device cuda:0

# 强制重跑
python benchmark/run_few_shot.py ... --force --device cuda:0
```

### GRN 文件太大

SpaComNet 自动跳过 >500MB 的 GRN 文件，使用稀疏单位矩阵替代。消融实验表明 GRN 影响 <1%。

### subprocess 输出看不到

训练输出通过 subprocess 捕获，仅在方法完成后打印结果。运行中可通过以下方式确认训练在进行：

```bash
# GPU 利用率
nvidia-smi

# 模型文件更新时间
watch -n 5 "ls -lt benchmark_results/*/sample/*/best_model.pth"
```

---

## 模型架构速览

```
图像特征 ──→ Image Encoder ──┐
                             ├──→ GatedFusion ──→ Attention ──→ Cell Encoder (VGAE) ──→ 邻接矩阵
表达矩阵 ──→ Expression Encoder ──┘    ↑
                                       │
GRN ──────→ GRN Encoder ───→ gene_mean ─┘
```

### 有向模式 (Bilinear 解码器, 2026-07-17)

```
cell_mean ──→ send_proj (2层MLP) → Z_send ──┐
                                              ├──→ Z_send @ W @ Z_recv.T / τ → 有向邻接矩阵
cell_mean ──→ recv_proj (2层MLP) → Z_recv ──┘
```

- **W**: 可学习双线性交互矩阵 (latent_size x latent_size)，初始化为近单位阵
- **tau**: 可学习 temperature (初始 0.1)，控制预测置信度
- **不对称性**: score[i->j] != score[j->i] (W 非对称)，天然支持方向预测

### 代码位置

| 组件 | 文件 | 说明 |
|------|------|------|
| GCN/GAT/VGAE 基础层 | `model/layers.py` | GraphConvSparse, VGAE, Linear_Encoder, AttentionFusion |
| 7种融合模块 | `model/fusion.py` | GatedFusion, FiLMFusion, ConcatFusion... |
| SpaComNet 主模型 | `model/spacomnet.py` | 含 directed bilinear 解码器 |
| 损失+训练工具 | `model/training.py` | focal_loss, edge_bce, spatial_loss, knn_graph... |
| 训练入口 | `train.py` | CLI 入口，支持多模式 |

## 引用

- 原始 SpaComNet 论文 (待发表)
- GSE158704: MERFISH mouse brain (Zhang et al., 2021)
- GSE299573: Visium human heart
