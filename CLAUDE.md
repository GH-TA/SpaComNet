# CLAUDE.md — SpaComNet 项目说明书

> 最后更新: 2026-07-16 深夜 | 给下一个 Claude 会话的上下文

---

## ⚠️ 新会话继续点

**当前状态**: 三个 CCI 任务中两个完成 + 一个设计完毕待重跑。切换到服务器训练。

### 🔴 继续点: 在服务器上跑跨区域泛化 benchmark

训练因两个严重 bug 中断（详见代码修改记录），修复后需在服务器上重跑：

```bash
# 1. 准备跨区域数据划分（一次性）
python benchmark/prepare_cross_region.py --k 10

# 2. 跑跨区域 benchmark（3方法 × 5样本 = 15 runs）
python benchmark/run_cross_region.py \
    --methods spacomnet,spatial_gcn,xgboost \
    --device cuda:0

# 3. 生成图表
python benchmark/compare_cross_region.py --chart --html
```

### 三任务完成状态

| 任务 | 状态 | 关键结果 |
|------|:--:|------|
| 任务三 (少样本) | ✅ 135/135 | XGBoost ≤20%最强; SpaComNet 方差最低 |
| 任务二 (跨细胞类型) | ✅ 评估完成 | 所有方法 Delta≈0 (79-90%边本就是跨类型) |
| 任务一 (跨区域) | 🔧 Bug已修复 | 待重跑 (A3初测: SGCN 0.801, XGBoost 0.484) |

### 少样本最终结果 (135/135, 3样本×3种子)

| Method | 5% | 10% | 20% | 50% | 100% |
|--------|:---:|:---:|:---:|:---:|:---:|
| SpatialGCN | 0.641 | 0.646 | 0.687 | 0.827 | **0.969** |
| XGBoost | **0.719** | **0.733** | **0.741** | 0.747 | 0.755 |
| SpaComNet | 0.577 | 0.571 | 0.581 | 0.784 | 0.911 |

图表: `benchmark_reports/few_shot_curve.png` + `few_shot_report.html`

**环境**:
- 本地: `F:/SCN`, Conda `scn`, RTX 5060 Ti (16GB), Windows 11
- 服务器: 见 README.md 服务器部署章节
- 分支: `benchmark-integration`

---

## ⚙️ 代码修改记录 (2026-07-16)

### 新增文件
- `benchmark/annotate_cell_types.py` — Leiden 聚类细胞类型标注
- `benchmark/evaluate_cross_cell_type.py` — 跨细胞类型评估脚本
- `benchmark/prepare_cross_region.py` — 跨区域数据划分
- `benchmark/run_cross_region.py` — 跨区域 benchmark 编排器

### `train_v4.py` — 跨区域支持 + Bug 修复
- `--cross_region` flag (L1734): argparse
- `train_benchmark_mode(cross_region=False)`: 参数传递
- **Bug 1 修复 (L1285-1308)**: `adj_norm`（消息传递）与 `adj_label`（训练目标）解耦。跨区域模式下 `adj_norm` 用空间 k-NN 图，`adj_label` 始终用 CCI 训练边。
- **Bug 2 修复 (L1302-1311)**: `to_dense_or_sparse_tensor()` — N≤5000 时用 dense tensor（100MB），比 sparse COO 快 50x（74s→1.2s/epoch）

### `benchmark/baselines/spatial_baselines.py` — 跨区域支持
- `--cross_region` flag: 加载 `spatial_graph` 作为消息传递图，自动转 dense

### `benchmark/baselines/xgboost_baseline.py`
- `--cross_region` flag (no-op, XGBoost 无图结构)

---

## ⚙️ 代码修改记录 (2026-07-15)

### `train_v4.py` — 少样本修复
- `edge_level_bce_loss()` (L462): 边级 BCE + 温度缩放 + 负采样
- `--few_shot` flag (L1733): argparse
- `train_benchmark_mode(few_shot=False)`: 参数传递
- 训练循环 BCE (L1382): `if few_shot: edge_level else: full_matrix`
- Hard neg 权重 (L1437): `0.03 if few_shot else 0.3`

### `benchmark/run_few_shot.py` — 编排器
- `run_method(ratio=...)`: 接受 ratio 参数
- SpaComNet 调用: `ratio < 0.5` 时加 `--few_shot`，否则默认全矩阵 BCE

---

## 2026-07-15 晚间: DeepLinc 集成 ✅

- 师姐要求新增 **DeepLinc** (Li & Yang, *Genome Biology*, 2022) 作为对比方法
- VGAE + 对抗正则化, 清华大学杨雪瑞组, IF 10+
- 实现: `benchmark/external/deeplinc_wrapper.py` (~330行)
  - 复用 train_v4.py 的 GraphConvSparse GCN 层
  - 新增 Discriminator (MLP 128→64→32→1)
  - 交替训练 (1 discriminator step + 1 generator step)
  - 消息传递图用 adj_train (无泄露)
- 结果: Mean ROC = 0.823, 排名第5 (12方法中)
  - A1=0.802, A2=0.811, A3=0.827, A4=0.855, GSE299573=0.819
  - 比 DeepCCI (0.49) 强 33 个点, 比 stLearn (0.746) 强 8 个点
  - 只用表达特征达到此结果, VGAE 范式 >> GAT
- 管道: config.py + run_benchmark.py 已注册

### 关键认知突破 🔴

**当前 benchmark 本质是 transductive graph completion, 不是真正的 CCI 预测**
- 给定 85% 边 + 特征 → 预测 15% 边 = 图补全
- GCN 通过图拓扑就能推断 ("你朋友的朋友就是你朋友")
- SpaComNet 的 GRN/gating/attention 需要更难的 CCI 任务才能体现价值
- **已决定**: 设计四个新任务 (少样本/跨区域/跨细胞类型/方向预测)
- 详细方案见 `.claude/memory/real-cci-tasks.md`

### 上午: SpaComNet 接入 Benchmark ✅
- `train_v4.py` 新增 `train_benchmark_mode()` + argparse CLI
- `run_benchmark.py` 集成 SpaComNet
- `.vscode/` VS Code 配置
- README.md / HANDOVER.md / CLAUDE.md 文档整理

### 下午: 基线补全 + 外部方法集成 ✅

**GSE299573 基线**:
- XGBoost 0.8137, GCNG 0.7903, SpaComNet 0.9638

**外部方法 (5 个 wrapper)**:

| 文件 | 方法 | Mean ROC | 备注 |
|------|------|:---:|------|
| `benchmark/external/cellphonedb_wrapper.py` | LR 外积 | 0.497 | 表达-only, ≈随机 |
| `benchmark/external/cellchat_wrapper.py` | Hill 变换 LR | 0.495 | 表达-only, ≈随机 |
| `benchmark/external/deepcci_wrapper.py` | AE+GCN | 0.491 | 表达-only, ≈随机 |
| `benchmark/external/commot_wrapper.py` | OT 空间 LR | 0.623 | 空间衰减, 弱 |
| `benchmark/external/stlearn_wrapper.py` | 空间邻域 LR | 0.746 | 最好但 GSE299573=0.50 |

**表达-only 方法低的原因**: 表达数据在此任务上本质随机 (纯表达相关性 ROC=0.506)。这是生物学事实，不是 bug。

### 晚间: 强多模态 GNN 基线 ✅

用户指出外部方法太弱 (≈随机) 缺乏说服力。新增 3 个多模态 GNN 基线：
- `benchmark/baselines/spatial_baselines.py` — 共享代码
- `benchmark/baselines/spatial_gcn_baseline.py` — SpatialGCN
- `benchmark/baselines/image_gcn_baseline.py` — ImageGCN
- `benchmark/baselines/spatial_gat_baseline.py` — SpatialGAT

### 数据泄露发现与修复 🔴

**V1 泄露**: SpatialGCN/ImageGCN 最初用空间 k-NN 图做消息传递 → ROC 虚高到 0.99
- 空间 k-NN 图与测试边的重叠率高达 61-65%
- 和之前 GCNG v1 一模一样的泄露模式

**V2 修复**: 改用 `adj_train` (仅训练边) 做消息传递图 → 标准 transductive link prediction
- 测试边泄露 = 0%
- ROC 从 0.99 降到合法水平 (0.93-0.98)

---

## Benchmark 最终结果 (2026-07-15)

### 11 方法 × 5 样本完整排名

| # | Method | A1 | A2 | A3 | A4 | Visium | GSE299573 | Overall | 图结构 | 特征 |
|:--:|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|------|------|
| 1 | SpatialGCN | 0.982 | 0.931 | 0.939 | 0.969 | 0.955 | **0.985** | **0.961** | adj_train | Img+Expr |
| 2 | ImageGCN | 0.976 | 0.930 | 0.933 | 0.968 | 0.952 | 0.982 | 0.958 | adj_train | Img only |
| 3 | **SpaComNet** | 0.931 | 0.925 | 0.938 | 0.944 | 0.934 | 0.964 | 0.940 | 空间邻接 | **全模态** |
| 4 | XGBoost | 0.945 | 0.947 | 0.907 | 0.898 | 0.924 | 0.814 | 0.902 | — | Img+Expr PCA |
| 5 | **DeepLinc** 🆕 | 0.802 | 0.811 | 0.827 | 0.855 | — | 0.819 | **0.823** | adj_train | Expr PCA |
| 6 | GCNG | 0.801 | 0.818 | 0.863 | 0.812 | 0.824 | 0.790 | 0.817 | 表达 k-NN | Img+Expr PCA |
| 7 | SpatialGAT | 0.832 | 0.649 | 0.719 | 0.703 | 0.726 | 0.818 | 0.744 | adj_train | Img+Expr |
| 8 | stLearn | 0.815 | 0.819 | 0.788 | 0.809 | 0.808 | 0.500 | 0.746 | — | 表达+空间 |
| 9 | COMMOT | 0.642 | 0.658 | 0.676 | 0.636 | 0.653 | 0.501 | 0.623 | — | 表达+空间 |
| 10-12 | CPB/Chat/DeepCCI | ~0.49 | ~0.49 | ~0.51 | ~0.47 | ~0.49 | ~0.50 | ~0.49 | — | 表达 only |

### 关键发现

1. **SpatialGCN/ImageGCN 全方位最强** — 简单 transductive GNN + adj_train + 图像特征即可达到 0.95-0.98。这是标准图补全范式的胜利。
2. **SpaComNet 是 #3** — 稳定且强，但不是最强。其架构复杂度 (gate/attention/GRN) 在纯链路预测上未转化为性能优势。
3. **表达-only 随机** — CellPhoneDB/CellChat/DeepCCI ≈ 0.50，表达数据无法预测空间通讯。
4. **SpatialGAT 弱** — 多头注意力 + 没有 BN → 训练不稳定，不如简单 GCN。
5. **XGBoost 在 HD 上退化** (0.92→0.81) — 大样本下 PCA 特征不足。
6. **门控修复验证** ✅ — 所有样本 Gate E/I 均衡 (0.45-0.63)。

### 门控权重

| 样本 | Gate E | Gate I | 熵 | 状态 |
|------|:------:|:------:|:---:|:----:|
| A1-A4 | 0.55-0.63 | 0.37-0.45 | ~0.64 | ✅ |
| GSE299573 | 0.45 | 0.55 | ~0.63 | ✅ |
| 修复前 | 0.05 | 0.95 | ~0.1 | 🔴 |

---

## 🔴 论文方向待讨论

**现状**: SpatialGCN/ImageGCN 在纯空间链路预测上赢 SpaComNet。

**可能方向**:

A. **接受 GCN 更强，换角度**:
   - SpaComNet 是唯一提供生物可解释性的方法 (gate weights 告诉你哪个模态重要, GRN 告诉哪个通路活跃)
   - GCN 是"黑盒预测"，SpaComNet 是"机制理解"
   - 适合投 Bioinformatics/Genome Biology 类期刊

B. **换 benchmark 任务**:
   - 预测异型细胞通讯 (不同 cell type 之间的边)
   - 跨区域预测 (train on region A, test on region B)
   - 少样本 (只用 10% train edges)
   
C. **改进 SpaComNet**:
   - 把 adj_train 也作为 Cell Encoder 的消息传递图 (当前用的是完整空间邻接)
   - 加入对比学习 loss
   - 简化或移除不贡献的组件

---

## 项目是什么

**SpaComNet** = 空间转录组细胞通讯网络预测模型。

- **任务**: 给定空间转录组数据（图像 + 基因表达 + 空间坐标），预测细胞之间的通讯关系
- **多模态输入**: (1) 组织图像 ResNet50 特征 (100K维) + (2) 基因表达矩阵 (18K-36K基因) + (3) 基因调控网络 GRN
- **输出**: 细胞通讯邻接矩阵 [N, N]
- **本地环境**: Windows 11, Conda `scn` (Python 3.10), RTX 5060 Ti (16GB)
- **用户**: 学术研究者, GitHub: GH-TA, PowerShell 用户

---

## 项目结构

```
SCN/
├── train_v4.py                  # 唯一训练脚本（普通 + benchmark 双模式）
├── model/args.py                # 配置中心
├── ablation_runner.py           # 批量消融
├── gate_diagnosis.py            # 门控诊断
├── benchmark/
│   ├── config.py                # Benchmark 配置 + 方法注册表
│   ├── prepare_benchmark.py     # 统一数据划分 (seed=42)
│   ├── run_benchmark.py         # 批量编排器
│   ├── compare_results.py       # 汇总图表
│   ├── utils.py                 # 共享工具 (load/save/metrics)
│   ├── baselines/
│   │   ├── xgboost_baseline.py
│   │   ├── gcng_baseline.py
│   │   ├── spatial_baselines.py     # ImageGCN/SpatialGCN/SpatialGAT 共享代码
│   │   ├── spatial_gcn_baseline.py  # → spatial_baselines.py --method spatial_gcn
│   │   ├── image_gcn_baseline.py    # → spatial_baselines.py --method image_gcn
│   │   └── spatial_gat_baseline.py  # → spatial_baselines.py --method spatial_gat
│   └── external/
│       ├── cellphonedb_wrapper.py
│       ├── commot_wrapper.py
│       ├── stlearn_wrapper.py
│       ├── cellchat_wrapper.py
│       └── deepcci_wrapper.py
├── benchmark_splits/            # 固定划分 (5样本)
├── benchmark_results/           # 11方法×5样本结果
├── benchmark_reports/           # summary_chart.png + report.html
└── Dataset/                     # 原始数据 (不上传 Git)
```

---

## 如何操作

### 快速命令
```powershell
$PY = "C:/Users/ASUS/.conda/envs/scn/python.exe"

# 跑所有方法
& $PY benchmark/run_benchmark.py --only xgboost,gcng,image_gcn,spatial_gcn,spatial_gat
& $PY benchmark/run_benchmark.py --only commot,stlearn,cellphonedb,cellchat,deepcci
& $PY benchmark/run_benchmark.py --only spacomnet

# 汇总
& $PY benchmark/compare_results.py --chart --html

# 单样本
& $PY -u train_v4.py --benchmark_split benchmark_splits/GSE158704/GSM4797916_A1 --result_dir benchmark_results/.../spacomnet --device cuda:0
```

### 代码同步
```bash
git checkout benchmark-integration
git add <files> && git commit -m "描述" && git push origin benchmark-integration
```

---

## 已知问题

1. **旧版 `model/models.py` 的 SpaComNet 已过期**，实际模型在 `train_v4.py` 内联定义
2. **本地 Windows ROOT 计算 bug**: 目录名非 `SpaComNet1` 时 ROOT 会算错，benchmark 函数已独立计算避开
3. **GRN 大文件**: GSE158704 GRN 2.1GB, GSE299573 625MB → benchmark 模式自动跳过 (>500MB)
4. **GSE299573**: 坐标 .parquet 格式 (需要 pyarrow)；图像特征 1.3GB；8000 细胞 ~15.9GB GPU
5. **⚠️ 数据泄露教训**: 空间 k-NN 图作消息传递 = 泄露 (与测试边重叠 60%+)；必须用 adj_train 或表达图
6. **SpaGraphCCI 代码已克隆** 到 `benchmark/external/SpaGraphCCI/` (但用其自定义 GAT 仍然弱)
