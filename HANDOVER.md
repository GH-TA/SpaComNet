# SpaComNet 项目交接文档

> 最后更新: 2026-07-12 | 作者: ygh

---

## 一、项目概述

**SpaComNet** = **Spa**tial Transcriptomics **Com**munication **Net**work

- **任务**: 给定空间转录组数据，预测细胞之间的通讯关系（link prediction）
- **多模态输入**: 组织图像特征 (ResNet50, 100K维) + 基因表达矩阵 (18K-36K基因) + 基因调控网络 GRN
- **输出**: 细胞通讯邻接矩阵 [N, N]
- **仓库**: https://github.com/GH-TA/SpaComNet (Private)
- **服务器**: AutoDL 云 GPU，路径 `/autodl-tmp/SpaComNet1/`

---

## 二、项目结构

```
F:/SCN/
├── train_v4.py                    # 🔥 唯一训练脚本（1211行，核心）
├── ablation_runner.py             # 批量消融编排器
├── gate_diagnosis.py              # 门控坍塌诊断工具
│
├── model/                         # 模型相关
│   ├── args.py                    # 🔥 唯一配置入口
│   ├── models.py                  # 旧版模型（已废弃，仅供参考）
│   ├── metrics.py                 # 评估指标
│   ├── image_crop.py              # ResNet50 图像特征提取
│   └── create_link_matrix.py      # GRN + 邻接矩阵构造
│
├── benchmark/                     # 🆕 对比实验管线 (2026-07-12)
│   ├── __init__.py
│   ├── config.py                  # 共享配置（数据集/方法注册/路径）
│   ├── utils.py                   # 共享工具（统一指标/IO/验证）
│   ├── prepare_benchmark.py       # Step 1: 统一数据划分 ✅
│   ├── run_benchmark.py           # Step 6: 批量编排器 ✅
│   ├── compare_results.py         # Step 7: 汇总报告 ✅
│   ├── baselines/
│   │   ├── xgboost_baseline.py    # XGBoost 基线 ✅
│   │   └── gcng_baseline.py       # 纯GCN基线 ✅
│   └── external/
│       └── __init__.py            # 外部方法 wrapper 占位
│
├── benchmark_splits/              # 🆕 统一数据划分（固定 seed=42）
│   ├── GSE158704/
│   │   ├── GSM4797916_A1/         # ✅ 已修复 (sparse NPZ→CSV, 2026-07-12)
│   │   ├── GSM4797917_A2/         # 6个文件 (split.npz + features.npz + csv)
│   │   ├── GSM4797918_A3/
│   │   └── GSM4797919_A4/
│   ├── GSE299573/
│   │   └── GSM9040999_square/
│   └── manifest.json
│
├── benchmark_results/             # 🆕 各方法输出 (8个结果)
├── benchmark_progress/            # 🆕 断点续跑进度
├── benchmark_reports/             # 🆕 汇总报告
│   ├── summary_table.csv
│   ├── summary_chart.png
│   └── report.html
│
├── result/                        # 修复后消融实验结果
├── result_old/                    # 修复前消融实验结果（60个CSV）
│   └── analysis/                  # 旧数据分析图表
├── archive/                       # 7个历史版本训练脚本（已存档）
│
├── Dataset/                       # 数据集目录
│   ├── GSE158704/                 # 4样本 (A1/A2/A3/A4)，全部可用
│   ├── GSE299573/                 # 1样本 (HD高密度)
│   ├── L_R_file/                  # 配体-受体数据库
│   └── TFTG/                      # TF-靶基因数据库
│
├── article/                       # 导师4篇参考文章PDF
├── process_data.py                # 数据预处理
├── File_organization.py           # 数据集目录整理工具
├── analyze_ablation.py            # 消融分析
├── generate_charts.py             # 图表生成
├── generate_report.py             # HTML报告生成
│
├── requirements.txt               # Python依赖（Linux版，仅供参考）
├── CLAUDE.md                      # Claude AI 项目说明书
├── SERVER_GUIDE.md                # 服务器操作指南
├── HANDOVER.md                    # 📍 本文档
├── COMPARISON_PLAN.md             # 对比实验规划文档
└── GITHUB_UPLOAD_LOG.md           # GitHub上传日志
```

---

## 三、技术栈

| 类别 | 技术 | 用途 |
|------|------|------|
| **深度学习框架** | PyTorch 2.11.0 + CUDA 12.8 | 模型训练/推理 |
| **机器学习** | XGBoost 3.2.0 (GPU hist) | 非DL基线 |
| **辅助框架** | TensorFlow 2.21.0 (Windows CPU only) | ResNet50特征提取 |
| **图神经网络** | 自定义 GCN/GAT/GraphConvSparse | 细胞邻接图建模 |
| **图像特征** | ResNet50 (预训练, 100352维输出) | 组织图像编码 |
| **科学计算** | NumPy 2.2, SciPy 1.15, Pandas 2.3 | 数据处理 |
| **可视化** | Matplotlib 3.10, Seaborn 0.13 | 图表生成 |
| **表达数据** | h5py 3.14 (读取10X h5格式) | 基因表达矩阵 |
| **图像处理** | OpenCV 5.0, Pillow 12.3 | 组织图像裁剪 |
| **GPU** | NVIDIA RTX 5060 Ti (16GB, Blackwell) | 🆕 本地显卡 |
| **环境管理** | Conda (scn 环境, Python 3.10) | Python隔离 |
| **版本控制** | Git + GitHub Private | 代码管理 |

### 模型架构参数

```
参数量: ~1.95亿 (完整配置)
Hidden Size: 1024 → 512 (编码器) → 1024 (解码器)
Latent Size: 512
Dropout: 0.5
融合模式: Gated Fusion (Sigmoid软边界门控)
训练轮数: 800 epochs
优化器: AdamW (lr=1e-4, weight_decay=1e-5)
损失函数: Focal Loss + 对比损失 + 空间约束 + 表达重建 + 熵正则
```

### 🆕 对比实验环境（本地 Windows）

```
Conda 环境: scn (Python 3.10)
GPU: NVIDIA GeForce RTX 5060 Ti (16GB, Blackwell)
PyTorch: 2.11.0+cu128 (从 2.13.0+cpu 升级)
TensorFlow: 2.21.0 (Windows 不支持 GPU，仅用于预处理)
新增包: xgboost 3.2.0, pyarrow 25.0
缺失: pytorch-geometric（GCNG 用自定义 GCN 层代替）
```

---

## 四、当前进展

### ✅ 已完成

| 模块 | 状态 | 说明 |
|------|:--:|------|
| 数据加载 | ✅ | 支持10X空间转录组格式，自动发现数据集 |
| 图像编码器 | ✅ | ResNet50特征提取 + 可学习投影层 |
| 表达编码器 | ✅ | TF-IDF式归一化 + MLP编码 + GRN embedding |
| Gated Fusion | ✅ | Sigmoid门控，硬下限0.3，三阶段温度退火 |
| Link Prediction | ✅ | GCN + 对比学习 + Focal Loss |
| 困难样本挖掘 | ✅ | 自适应Gamma，margin=0.5 |
| 降容策略 | ✅ | auto/no_reduce/reduce_over/reduce_hidden_only |
| SWA | ✅ | 默认禁用（消融基线），可启用 |
| 消融编排 | ✅ | ablation_runner.py 支持断点续跑 |
| 门控诊断 | ✅ | 每50轮打印权重分布 + 坍塌预警 |
| 训练日志 | ✅ | CSV + TXT 双格式输出 |
| 消融分析 | ✅ | 9张图表 + HTML报告 |
| GitHub | ✅ | 私有仓库 |
| **环境搭建** | ✅ | scn 环境 CUDA PyTorch 升级完成 |
| **统一数据划分** | ✅ | `benchmark/prepare_benchmark.py` 5样本成功 (含修复后的A1) |
| **XGBoost 基线** | ✅ | 5/5 样本测试通过，已修复空间坐标泄露 |
| **GCNG 基线** | ✅ | 5/5 样本测试通过，已修复空间邻接泄露 |
| **批量编排器** | ✅ | `benchmark/run_benchmark.py` 支持断点续跑 |
| **结果汇总** | ✅ | `benchmark/compare_results.py` + 图表 + HTML |
| **A1 图像特征修复** | ✅ | 从 sparse NPZ 重建完整 CSV+Npy (2649×100352) |
| **图像加载增强** | ✅ | train_v4/benchmark 支持 .npy > 稀疏NPZ > CSV 三种格式 |
| **基线数据泄露修复** | ✅ | XGBoost 移除坐标特征, GCNG 替换为表达k-NN图 |

### 🔄 进行中

| 任务 | 进度 | 说明 |
|------|:--:|------|
| 外部方法集成 | 🟡 5% | 框架就绪，wrapper 待编写 |

### ❌ 未开始

- COMMOT / stLearn / CellPhoneDB / CellChat / DeepCCI wrapper
- SpaComNet 自身接入 benchmark 管线（需加 `--benchmark_split` 标志）
- 多随机种子稳定性分析
- 论文写作

---

## 五、🆕 对比实验结果 (2026-07-12 更新)

### ⚠️ 旧结果已作废

初版基线存在严重**数据泄露**，导致 ROC 虚高 ~5-17%。详见下方修复记录。

### 修复后的正确结果 (GSE158704, 4样本)

| Method | A1 | A2 | A3 | A4 | **Mean** |
|--------|:---:|:---:|:---:|:---:|:---:|
| **XGBoost** | 0.9448 | 0.9466 | 0.9069 | 0.8981 | **0.9241** |
| **GCNG** | 0.8011 | 0.8182 | 0.8629 | 0.8117 | **0.8235** |
| **SpaComNet (修复前)** | — | ~0.947 | — | — | **~0.947** |

### 基线数据泄露修复详情

| 基线 | 泄露方式 | 修复前 ROC | 修复后 ROC | 修复手段 |
|------|----------|:----------:|:----------:|----------|
| XGBoost | 边特征含细胞空间坐标+欧氏距离 | ~0.996 | 0.924 | 移除所有坐标特征，仅保留表达+图像 |
| GCNG | 用空间邻接矩阵做 GCN 消息传递 | ~0.995 | 0.824 | 替换为表达相似性 k-NN 图 |

### 关键发现

1. **XGBoost 0.924** — 纯表达+图像特征（无空间信息）的强基线
   - 在小数据集 (A1/A2) 上表现接近 SpaComNet
   - A3/A4 样本因细胞数少 (1080/1242) 效果下降

2. **GCNG 0.824** — 无空间图结构时 GCN 预测能力大幅下降
   - 证明空间信息对链接预测任务至关重要
   - 仅靠表达相似性做消息传递无法替代空间邻接

3. **SpaComNet ≈0.947 vs XGBoost 0.947** (A2 对比)
   - 两者持平说明修复前的多模态坍塌确实存在
   - 修复后 (表达重建loss + 增强熵正则) SpaComNet 应显著超越 XGBoost
   - **待验证**: 在服务器上跑修复后的 SpaComNet benchmark

4. **GSE299573 未重跑** — 该数据集图像特征 1.3GB，加载慢，建议在服务器上跑

---

## 六、待解决问题 & 已知坑

### 🔴 核心问题

#### 1. 图像特征主导预测，多模态增量有限

**现象**: 即使门控修复后平衡（Expr=58% vs Img=42%），`img_only` 仍能达到全模型 98.9% 的性能。

| 对比 | 修复前 | 修复后 |
|------|:--:|:--:|
| Full vs img_only 差距 | 0.48% | 1.03% |
| 门控表达权重 | 0.05 | 0.58 |

**建议叙事**: "我们发现并修复了多模态模型中的模态坍塌问题，但进一步分析表明，在空间细胞通讯预测任务中，组织图像特征是主导模态。"

#### 2. 基线结果已修复，但 GSE299573 待重跑

**修复前**: XGBoost 和 GCNG 因数据泄露 ROC 虚高 (0.99+)
**修复后**: XGBoost 0.924, GCNG 0.824 (GSE158704 均值)
**GSE299573**: 图像特征 1.3GB，建议在服务器上跑（本地加载慢）

#### 3. ~~GSE158704/GSM4797916_A1 图像特征不完整~~ → 已修复

**根因**: CSV 从稀疏 NPZ 转换时中断，`image_feature_sparse.npz` 本身有完整 2649 行
**修复**: 从稀疏 NPZ 重新生成完整 CSV (1234MB) + Npy (1014MB)，并增强了所有加载代码

### 🟡 次要问题

#### 4. 旧版 `model/models.py` 与实际模型不一致

`model/models.py` 里的 SpaComNet 是过期版本（hardcoded concat，没用 GatedFusion）。实际使用的模型在 `train_v4.py` 内联定义。

#### 5. `cap_reduce_over` ROC≈0.47（接近随机）

Hidden=256, Latent=128, Dropout=0.8 导致严重欠拟合。这是设计预期的"灾难对照"，不是 bug。

#### 5. ~~需要重新跑 GSM4797916_A1 的图像特征提取~~ → 已修复

`image_feature_sparse.npz` 有完整数据，已重建 CSV+Npy。不需要重新跑 ResNet50。

### ⚠️ 容易出错的坑

| 坑 | 表现 | 解决 |
|----|------|------|
| 必须在项目根目录运行 | `ImportError: No module named 'model'` | `cd F:/SCN && python train_v4.py` |
| `data_root` 设为列表时遍历所有子目录 | 以为跑一个样本，实际跑了一堆 | 单样本用字符串，批量用列表 |
| 进度文件残留 | 以为在跑新实验，实际跳过了 | `rm ablation_progress_*.json` |
| 图片特征 CSV 超大 (1.3GB) | 加载慢，内存高 | 用 `.npy` 格式，或 PCA 降维 |
| `global_residual_proj` 绕过门控 | 原始表达数据直接注入 | 已知但未修复（需改模型架构） |
| Windows conda run 编码报错 | emoji/中文乱码 | 直接调用 scn 环境的 `python.exe` |
| GSE299573 坐标是 `.parquet` | `ImportError: pyarrow` | `pip install pyarrow` |
| XGBoost 特征维度爆炸 | 33K genes × 3 = 100K+ 维 | PCA→128 (表达) + PCA→128 (图像) |
| TensorFlow GPU 在 Windows 不可用 | TF≥2.11 不支持原生 Windows GPU | 仅用 TF 做 ResNet 推理，CPU 足够 |
| 图像特征 CSV 不完整 | `image_feature.csv` 行数 < 表达矩阵 | 优先读 `.npy`，或从 `image_feature_sparse.npz` 重建 |
| GCNG 输入维度太大 | 33K genes 直连 GCN 导致 17M 参数 | PCA→256 降维再输入 |
| 基线数据泄露 | 坐标/空间邻接当特征导致 ROC 虚高 | XGBoost 禁用坐标, GCNG 用表达 k-NN 图 |

---

## 七、操作记录

### 2026-07-12 下午（基线泄露修复 + A1 修复）

| 操作 | 内容 | 结果 |
|------|------|------|
| **诊断 A1** | 发现 `image_feature_sparse.npz` 有完整 2649 行，CSV 只有 944 行 | 📊 根因: CSV转换中断 |
| **修复图像加载** | train_v4.py + prepare_benchmark.py 支持 .npy > 稀疏NPZ > CSV | ✅ 5 个样本全通过 |
| **重建 A1 特征** | 从稀疏 NPZ 生成 `image_feature.npy` (1014MB) + `image_feature.csv` (1234MB) | ✅ 完整 2649×100352 |
| **诊断基线泄露** | XGBoost 用了空间坐标, GCNG 用了空间邻接做消息传递 | 🔴 泄露严重 |
| **修复 XGBoost** | 移除 coords/dist/dist_to_centroid，仅保留表达+图像 | ✅ ROC: 0.996→0.924 |
| **修复 GCNG** | 表达 k-NN 图替代空间邻接, 输入 PCA 降维 | ✅ ROC: 0.995→0.824 |
| **重跑所有基线** | GSE158704 × 5 样本 × 2 方法 | ✅ 见第五节新结果 |
| **更新文档** | CLAUDE.md, README.md, HANDOVER.md | ✅ |

### 2026-07-12 上午（对比实验管线搭建）

| 操作 | 内容 | 结果 |
|------|------|------|
| **环境搭建** | 卸载 CPU PyTorch 2.13，安装 CUDA 版 2.11.0+cu128 | ✅ GPU 可用 (RTX 5060 Ti) |
| **环境搭建** | 安装 xgboost 3.2.0, pyarrow 25.0, tensorboard | ✅ |
| **新建 benchmark/** | 创建完整的对比实验目录结构和共享模块 | ✅ 12个文件 |
| **编写 prepare_benchmark.py** | 统一数据划分 (seed=42)，导出 split.npz + features.npz + csv | ✅ 4/5样本成功 |
| **编写 xgboost_baseline.py** | PCA压缩特征 → XGBoost 二分类，处理类别不平衡 | ✅ 4/4跑通 |
| **编写 gcng_baseline.py** | 纯GCN (2层 SimpleGCN → InnerProduct Decoder) | ✅ 4/4跑通 |
| **编写 run_benchmark.py** | 批量编排器，subprocess调用，JSON进度追踪 | ✅ |
| **编写 compare_results.py** | 汇总 metrics.json → 终端表 + 柱状图 + HTML | ✅ |
| **数据问题** | GSM4797916_A1 图像特征不完整 (944 vs 2649) | 🟡 跳过 |
| **首次结果** | GCNG 0.9958 > XGBoost 0.9504 (mean ROC) | 📊 图结构必要性得证 |

### 2026-07-09 ~ 07-10（第2-3天，消融实验）

| 操作 | 内容 | 结果 |
|------|------|------|
| 修复后验证 | GSE175540 × 5样本 × noSWA | ROC=0.9552 |
| 修复后消融 | GSE299573 × 8变体 | 见下表 |
| 门控诊断 | 观察训练日志 | Expr=0.58, H=0.65 ✅ |
| 结果分析 | 9个CSV + 训练日志分析 | cap_reduce_over 异常是预期行为 |
| 交接文档 | 编写 HANDOVER.md + COMPARISON_PLAN.md | ✅ |

### 2026-07-09（第1天）

| 操作 | 内容 | 文件 |
|------|------|------|
| 消融数据分析 | 读取60个CSV，发现门控坍塌（Expr≈0.05） | `result/analysis/` |
| 根因诊断 | 定位5个根因（重建loss缺失、熵权重低等） | CLAUDE.md |
| **修复1** | 熵正则权重 0.08→0.5 | `train_v4.py:869-888` |
| **修复2** | 新增表达重建 MSE loss (weight=0.1) | `train_v4.py:869-888` |
| **修复3** | 增强门控诊断日志 | `train_v4.py:905-920` |
| **修复4** | 新增超参到配置中心 | `model/args.py:75-85` |
| **修复5** | 新增 ABLATION_LIST 和 DATASET_LIST | `model/args.py:22-38` |
| 同步 | ablation_runner 改为从 args.py 读取配置 | `ablation_runner.py` |
| 清理 | 7个旧版脚本移入 archive/ | `archive/` |
| 上传 | 初始化GitHub仓库 | GitHub |

---

## 八、下一步行动清单

### 🔴 Priority 1: 服务器上验证 SpaComNet 修复（最重要）

```bash
cd /autodl-tmp/SpaComNet1 && git pull
# 修改 model/args.py: data_root = 'Dataset/GSE175540'
python train_v4.py
# → 观察 Gate[E:...] > 0.25 且全模型 ROC > img_only ROC > 3%
# → 跑修复后 SpaComNet 接入 benchmark，与 XGBoost(0.924) 对比
```

### 🔴 Priority 2: 服务器上跑 GSE299573 基线

```bash
# 本地加载 1.3GB 图像太慢，服务器上跑
python benchmark/prepare_benchmark.py --dataset GSE299573 --force
python benchmark/run_benchmark.py --only xgboost,gcng
```

### 🟡 Priority 3: 外部方法集成

- COMMOT / stLearn / CellPhoneDB / CellChat / DeepCCI wrapper
- 每个 wrapper 需遵循 CLI 约定：`--split_dir <path> --result_dir <path>`

### 🟡 Priority 4: SpaComNet 接入 benchmark 管线

```bash
# 修改 train_v4.py，增加 --benchmark_split 标志
# 从 split.npz 加载固定划分，在统一 test set 上输出 metrics.json
```

### 🟢 Priority 5: 论文写作

- **核心故事线**: "发现模态坍塌 → 根因分析 → 修复 → 对比实验证明多模态+图结构优势"
- 新增: "基线数据泄露的发现与修复" 可作为 Methodology 的严谨性亮点

---

## 九、快速操作参考

### 跑对比实验

```bash
# 1. 准备数据划分（只需跑一次）
python benchmark/prepare_benchmark.py    # 全部数据集
python benchmark/prepare_benchmark.py --dataset GSE299573  # 单个

# 2. 跑单个方法
python benchmark/baselines/xgboost_baseline.py \
    --split_dir benchmark_splits/GSE299573/GSM9040999_square \
    --result_dir benchmark_results/GSE299573/GSM9040999_square/xgboost \
    --device cuda:0

# 3. 批量跑（编排器）
python benchmark/run_benchmark.py --only xgboost,gcng
python benchmark/run_benchmark.py --force  # 重跑
python benchmark/run_benchmark.py --dry-run  # 预览

# 4. 看结果
python benchmark/compare_results.py          # 终端表格
python benchmark/compare_results.py --chart --html  # 图表+HTML
```

### 跑消融实验

```bash
# 改 model/args.py: data_root 和 ablation_mode
python train_v4.py                          # 单次运行
python ablation_runner.py                   # 批量消融
python ablation_runner.py --only no_swa     # 只跑指定
```

### 代码同步

```bash
# 本地 → GitHub
git add . && git commit -m "描述" && git push

# 服务器 ← GitHub
cd /autodl-tmp/SpaComNet1 && git pull
```

### 查看 benchmark 结果摘要

```bash
python -c "
import json, os
for root, dirs, files in os.walk('benchmark_results'):
    for f in files:
        if f == 'metrics.json':
            path = os.path.join(root, f)
            m = json.load(open(path))
            name = path.replace('benchmark_results/', '').replace('/metrics.json', '')
            print(f'{name:<60} ROC={m[\"roc_auc\"]:.4f}  AP={m[\"average_precision\"]:.4f}')
"
```

---

## 十、关键代码位置速查

| 想看什么 | 文件:行号 |
|----------|----------|
| 修复后的 loss 构建 | `train_v4.py:869-888` |
| GatedFusion 类定义 | `train_v4.py:280-308` |
| 门控诊断日志 | `train_v4.py:905-920` |
| 消融参数映射表 | `train_v4.py:89-106` |
| mask_test_edges (数据划分) | `train_v4.py:513-539` |
| 图像特征加载 (含稀疏NPZ) | `train_v4.py:666-702` |
| 配置入口 (ABLATION_LIST) | `model/args.py:22-38` |
| Benchmark 共享配置 | `benchmark/config.py` |
| Benchmark 统一指标 | `benchmark/utils.py` |
| XGBoost 基线 (已去坐标) | `benchmark/baselines/xgboost_baseline.py` |
| GCNG 基线 (表达k-NN图) | `benchmark/baselines/gcng_baseline.py` |
| 数据准备脚本 | `benchmark/prepare_benchmark.py` |
| 批量编排器 | `benchmark/run_benchmark.py` |
| 结果汇总 | `benchmark/compare_results.py` |

---

*本文档用于项目交接和上下文恢复。请与 CLAUDE.md 和 COMPARISON_PLAN.md 配合使用。*
