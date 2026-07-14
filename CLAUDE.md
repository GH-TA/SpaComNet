# CLAUDE.md — SpaComNet 项目说明书

> 最后更新: 2026-07-14 | 给下一个 Claude 会话的上下文

---

## 2026-07-14 会话完成的工作

### Priority 4: SpaComNet 接入 Benchmark 管线 ✅

**问题**: train_v4.py 用自己的 `mask_test_edges()` 随机划分，XGBoost/GCNG 用 `prepare_benchmark.py` 固定划分，无法公平对比。

**修改的文件**:

| 文件 | 改动 |
|------|------|
| `train_v4.py` | 新增 `train_benchmark_mode()` 函数 (~260行) + argparse CLI (`--benchmark_split`, `--result_dir`, `--device`) |
| `benchmark/run_benchmark.py` | SpaComNet 从 skip 改为调用 `train_v4.py --benchmark_split` |

**核心逻辑**:
- `train_benchmark_mode()` 从 `features.npz` 加载表达+图像+坐标，从原始数据目录加载 GRN，从 `split.npz` 加载固定 train/val/test 边
- 训练时使用 benchmark 的 `adj_train` 做 GCN 消息传递，`val_edges` 做模型选择
- 输出 `metrics.json` (roc_auc, ap, precision_at_10/50/100) + `predictions.npz` + `runtime.json`，与基线格式完全一致

**运行方式**:
```bash
# 单样本
python train_v4.py --benchmark_split benchmark_splits/GSE158704/GSM4797916_A1 --result_dir benchmark_results/GSE158704/GSM4797916_A1/spacomnet

# 批量（与其他基线一起）
python benchmark/run_benchmark.py --only spacomnet

# 全部方法
python benchmark/run_benchmark.py

# 汇总对比
python benchmark/compare_results.py --chart --html
```

**验证标准**（修复后 SpaComNet 应满足）:
- Gate expr_weight > 0.25（门控未坍塌）
- SpaComNet ROC > XGBoost_v2 ROC + 2%（真正利用了多模态）
- SpaComNet ROC > img_only ROC + 3%（表达数据有贡献）

---

## 2026-07-12 会话完成的工作

### 1. 修复 GSM4797916_A1 图像特征 + 稀疏NPZ格式支持
- `image_feature.csv` 只有 944 行（不完整），但 `image_feature_sparse.npz` 有完整 2649 行
- 修复了 `train_v4.py` 和 `prepare_benchmark.py` 的图像加载逻辑，支持 `.npy` > 稀疏NPZ > CSV
- 从稀疏 NPZ 重新生成了 A1 的完整特征文件（npy 1014MB + csv 1234MB）

### 2. 基线数据泄露修复
- **XGBoost**: 移除了空间坐标特征（之前直接用细胞坐标+距离做特征→ROC虚高到0.996）
- **GCNG**: 用表达 k-NN 图替换空间邻接做消息传递（之前用空间邻接→ROC虚高到0.995）
- 修复后: XGBoost 0.924, GCNG 0.824（GSE158704 4样本均值）

### 3. 修改的文件清单
| 文件 | 改动 |
|------|------|
| `train_v4.py` | 稀疏NPZ加载 + barcode重排 |
| `benchmark/prepare_benchmark.py` | 稀疏NPZ加载 + barcode重排 |
| `benchmark/baselines/xgboost_baseline.py` | 移除空间坐标特征 |
| `benchmark/baselines/gcng_baseline.py` | 表达k-NN图替代空间邻接 + 输入PCA降维 |
| `CLAUDE.md` | 更新全量记录

---

## 项目是什么

**SpaComNet** = 空间转录组细胞通讯网络预测模型。

- **任务**: 给定空间转录组数据（图像 + 基因表达 + 空间坐标），预测细胞之间的通讯关系（link prediction on cell adjacency graph）
- **多模态输入**: (1) 组织图像 ResNet50 特征 (100K维) + (2) 基因表达矩阵 (18K-36K基因) + (3) 基因调控网络 GRN
- **输出**: 细胞通讯邻接矩阵 [N, N]
- **服务器路径**: `/autodl-tmp/SpaComNet1/`（AutoDL 云服务器）
- **GitHub**: https://github.com/GH-TA/SpaComNet (Private，文章发表后公开)
- **用户**: 学术研究者，GitHub用户名 GH-TA，零基础 Git 经验

---

## 2026-07-09 会话完成的工作

### 1. 消融实验数据分析
- 读取了 `result/` 中 60 个 SUMMARY CSV 文件（19 种消融变体 × 12 个数据集 × 3 次重复）
- 生成了 9 张可视化图表 + 1 份 HTML 报告 → 保存在 `result/analysis/`
- **关键发现**: `img_only`（仅图像）ROC=0.9440 几乎等于 gated 全模型 ROC=0.9467（仅差 0.27%）
  - → **多模态模型退化为单模态**：表达数据几乎没被利用

### 2. 根因诊断
通读 `train_v4.py` 源码，定位到 **5 个根因**：

| # | 问题 | 严重度 |
|---|------|--------|
| 1 | **表达重建 loss 完全缺失** — `count_recon` 被计算但从未用于任何 loss | 🔴 致命 |
| 2 | **熵正则权重太低** (0.08) — 门控已经坍塌到 image≈0.95, expr≈0.05 | 🔴 致命 |
| 3 | `global_residual_proj(X)` 绕过门控直接注入原始表达数据 | 🟠 中等 |
| 4 | 图像特征维度 (100K) 碾压表达维度 (18K-36K) | 🟡 次要 |
| 5 | GRN 路径太长太间接 | 🟡 次要 |

### 3. 代码修复（3 个文件）

**`train_v4.py`** — 训练主脚本：
- L869-888: 熵正则权重 0.08→0.5，新增表达重建 MSE loss
- L905-920: 增强门控诊断日志（每50轮打印 Gate 权重 + 状态判断）
- L970-976: epoch 日志加入 Gate[E:...] 和 Recon=... 指标

**`model/args.py`** — 统一配置入口：
- L75-85: 新增 `expr_recon_weight`, `entropy_reg_weight`, `entropy_reg_target` 等超参
- L19-38: 新增 `ABLATION_LIST`（批量消融列表）和 `DATASET_LIST`
- → **这是唯一的配置入口**，ablation_runner.py 从此文件读取所有配置

**`ablation_runner.py`** — 消融编排器：
- 删除了硬编码的 DATASETS 和 ABLATION_LIST，改为 `from model import args` 读取

### 4. 项目清理
- 7 个旧版训练脚本 → 移入 `archive/` 目录
- 保留 `train_v4.py` 为唯一训练脚本
- 创建 `gate_diagnosis.py` 门控诊断工具
- 创建 `GITHUB_UPLOAD_LOG.md` 详细上传操作日志

### 5. GitHub 上传
- 初始化 git 仓库，创建 `.gitignore`
- 推送到 https://github.com/GH-TA/SpaComNet (Private)
- 仓库包含 95 个文件，2 个 commit

---

## 当前项目状态

```
F:/SCN/ (本地) ←→ GitHub (Private) ←→ /autodl-tmp/SpaComNet1/ (服务器)
```

**关键文件清单**：
| 文件 | 作用 | 状态 |
|------|------|------|
| `train_v4.py` | 训练主脚本 | ✅ 已修复，待验证 |
| `model/args.py` | 唯一配置入口 | ✅ 已修复 |
| `ablation_runner.py` | 批量消融编排器 | ✅ 已同步 |
| `gate_diagnosis.py` | 门控坍塌诊断 | ✅ 新增 |
| `GITHUB_UPLOAD_LOG.md` | GitHub 操作日志 | ✅ 参考文档 |
| `archive/` | 7个历史版本 | 📦 存档 |
| `result/analysis/` | 旧消融分析图表 | 📊 旧数据参考 |

**已修改但未在服务器验证**: 所有 `train_v4.py` 和 `model/args.py` 的修复均未在 GPU 服务器上跑过。

---

## 下一步任务（按优先级排序）

### 🔴 Priority 1: 在服务器上验证修复（1-2 小时）
```bash
# 1. 服务器拉取最新代码
cd /autodl-tmp/SpaComNet1
git pull   # 或重新 clone

# 2. 清理旧进度和结果
rm ablation_progress_*.json
mkdir result_old && mv result/SUMMARY_*.csv result_old/

# 3. 单数据集验证
# 修改 model/args.py:
#   data_root = 'Dataset/GSE175540'
#   ablation_mode = None
python train_v4.py
# → 观察 Gate[E:...] 是否 > 0.25（修复前 ~0.05）
# → 记下 test_roc

# 4. 跑 img_only 对比
# 改 ablation_mode = 'img_only'
python train_v4.py
# → 全模型 ROC 应该比 img_only 高 > 3%（修复前只差 0.27%）
```

**验证成功的标准**:
- Gate expr_weight > 0.25（之前 0.05-0.1）
- 全模型 ROC - img_only ROC > 3%（之前仅 0.27%）
- `no_entropy` 消融出现明显影响（之前完全无影响）

### 🟡 Priority 2: 跑精简消融实验（~2 天，9 变体 × 3 数据集）
```bash
# 确认 model/args.py 中：
#   data_root = ['Dataset/GSE175540', 'Dataset/GSE225475', 'Dataset/GSE299573']
#   ABLATION_LIST = [None, 'no_swa', 'img_only', 'expr_only', 'concat', 
#                    'no_hard_neg', 'no_entropy', 'reduce_over', 'no_reduce']
python ablation_runner.py
```

### 🟢 Priority 3: 对比实验 + 稳定性分析
- 修复前 vs 修复后的对比（旧的 result_old/ 目录保留着）
- 多随机种子运行，报告 mean±std
- 生成新版图表和论文用图

### 🟢 Priority 4: 写文章
- **核心故事线**: "发现多模态融合中的模态坍塌 → 根因分析 → 表达重建约束 + 增强熵正则 → 修复后多模态真正有效"
- 旧消融结果 → Introduction/Motivation
- 新消融结果 → Results

---

## 如何操作（快速参考）

### 跑单个实验
```bash
# 改 model/args.py:
#   data_root = 'Dataset/GSE175540'   # 单个数据集
#   ablation_mode = None              # 消融模式
python train_v4.py
```

### 跑批量消融
```bash
# 改 model/args.py 中的 ABLATION_LIST（要跑哪些）和 data_root（哪些数据集）
python ablation_runner.py                    # 全量跑
python ablation_runner.py --force            # 忽略进度重跑
python ablation_runner.py --only no_swa      # 只跑指定消融
python ablation_runner.py --from 3           # 从第3个开始跑
```

### 代码同步流程
```bash
# 本地改了 → 推送到 GitHub
git add . && git commit -m "描述" && git push

# 服务器 → 拉取最新
cd /autodl-tmp/SpaComNet1 && git pull
```

### 训练中观察门控状态
```
Epoch  50 | Loss: 0.8234 | Train: 0.9456 | Val: 0.9612 | Recon=0.0145 | Gate[E:0.352 I:0.648] H=0.642 | 23.5s
                                                                           ↑ 表达权重  ↑ 熵
```

每 50 轮打印详细门控诊断，关键看：
- `Gate[E:...]` 表达权重 > 0.25 = 正常，< 0.15 = 坍塌
- `H=...` 熵 > 0.55 = 正常（最大 0.693）

---

## 关键代码位置速查

| 想看什么 | 文件:行号 |
|----------|----------|
| 修复后的 loss 构建 | `train_v4.py:869-888` |
| GatedFusion 类定义 | `train_v4.py:279-308` |
| 门控诊断日志 | `train_v4.py:905-920` |
| 消融参数映射表 | `train_v4.py:89-106` |
| 配置入口（ABLATION_LIST） | `model/args.py:22-38` |
| 修复新增超参 | `model/args.py:75-85` |
| ablation_runner 入口 | `ablation_runner.py:196-265` |

---

## 已知问题 & 注意事项

1. **旧版 `model/models.py` 里的 SpaComNet 是过期版本**（hardcoded concat，没用 GatedFusion），实际使用的模型在 `train_v4.py` 内联定义
2. **服务器 PATH 问题**: `train_v4.py` 里有 `sys.path.insert(0, ROOT)` 处理路径，如果 import model.args 失败，检查项目根目录是否正确
3. **PMT 大文件**: `Project Proposal.pptx` 2MB，已在 GitHub 上；服务器上不需要这个文件
4. **数据集路径**: 服务器上数据在 `Dataset/GSE*/` 下，不在 GitHub 仓库中（.gitignore 已排除）
5. **图片特征维度**: ResNet50 输出 100352 维，存在 `spatial/image_feature.csv` 中；这个维度远大于表达维度，是导致坍塌的结构性原因之一

---

## 2026-07-12 新增：对比实验管线（benchmark/）

### 环境
- **本地 Windows**: Conda `scn` 环境 (Python 3.10), GPU RTX 5060 Ti (16GB)
- **PyTorch**: 2.11.0+cu128（已从 CPU 版升级）
- **启动方式**: 不要用 `conda run`（编码乱码），直接用 `C:/Users/ASUS/.conda/envs/scn/python.exe`
- **新增依赖**: xgboost 3.2.0, pyarrow 25.0

### 核心模块
| 文件 | 作用 | 状态 |
|------|------|------|
| `benchmark/prepare_benchmark.py` | 统一数据划分 (seed=42, split.npz) | ✅ 4样本 |
| `benchmark/baselines/xgboost_baseline.py` | XGBoost 链接预测基线 | ✅ 跑通 |
| `benchmark/baselines/gcng_baseline.py` | 纯GCN基线 (自定义SimpleGCN) | ✅ 跑通 |
| `benchmark/run_benchmark.py` | 批量编排器 (参考ablation_runner) | ✅ |
| `benchmark/compare_results.py` | 汇总报告 + 图表 | ✅ |
| `benchmark/external/` | 外部方法wrapper | 🔴 待写 |

### 已跑结果 (2026-07-12)

**⚠️ 旧结果作废** — 之前的基线存在严重数据泄露（见下方修复记录），以下为修复后的正确结果：

| Method | GSE158704 A1 | A2 | A3 | A4 | Mean |
|--------|:---:|:---:|:---:|:---:|:----:|
| XGBoost | 0.9448 | 0.9466 | 0.9069 | 0.8981 | 0.9241 |
| GCNG | 0.8011 | 0.8182 | 0.8629 | 0.8117 | 0.8235 |
| SpaComNet (pre-fix) | — | ~0.947 | — | — | ~0.947 |

**关键发现**:
- XGBoost (纯表达+图像, 无空间坐标) ROC=0.924 — 强非空间基线
- GCNG (表达 k-NN 图, 无空间邻接) ROC=0.824 — 无空间信息时 GCN 无法有效预测
- SpaComNet (pre-fix) ROC≈0.947 — 但因为多模态坍塌，实际只用了图像，与 XGBoost 持平
- **修复后 SpaComNet 应显著超过所有基线**

### 基线数据泄露修复 (2026-07-12 下午)

**根因**: 旧版基线评估存在严重数据泄露：
1. **XGBoost**: 边特征中直接包含细胞空间坐标 + 欧氏距离，而标签就是空间邻近图
2. **GCNG**: 用空间邻接矩阵做 GCN 消息传递，等同于把答案结构喂给模型

**修复**:
1. XGBoost — 移除所有坐标相关特征（coords, dist, dist_to_centroid），仅保留表达+图像
2. GCNG — 用表达相似性 k-NN 图替换空间邻接矩阵做消息传递，训练标签仍用空间邻接

### 已知数据问题
- ~~**GSM4797916_A1**: 图像特征只有 944 行~~ → **已修复 (2026-07-12)**: 根因是 CSV 从稀疏 NPZ 转换不完整，稀疏 NPZ 本身有完整 2649 行。已重新生成完整 CSV+Npy，并给加载代码添加了稀疏 NPZ 支持。
- **GSE299573**: 坐标是 `.parquet` 格式，需要 `pyarrow`；图像特征 1.3GB，加载慢

### 图像特征存储格式（三种）
训练/benchmark 代码按优先级加载：`.npy` (最快) > `image_feature_sparse.npz` (稀疏CSR) > `.csv` (最慢)
- `spatial/image_feature.npy`: 稠密 NumPy，加载最快
- `<sample_root>/image_feature_sparse.npz` + `image_feature_barcodes.txt`: CSR 稀疏格式，原始 ResNet 特征（~14% 非零）
- `spatial/image_feature.csv`: 稠密 CSV，1.2GB+，不推荐直接读

### 快速命令
```bash
# 直接调用 scn 环境 Python（避免 conda run 编码问题）
PY="C:/Users/ASUS/.conda/envs/scn/python.exe"

# 准备数据
$PY benchmark/prepare_benchmark.py --dataset GSE299573

# 跑基线
$PY benchmark/baselines/xgboost_baseline.py --split_dir ... --result_dir ... --device cuda:0
$PY benchmark/baselines/gcng_baseline.py --split_dir ... --result_dir ... --device cuda:0

# 批量跑
$PY benchmark/run_benchmark.py --only xgboost,gcng

# 汇总
$PY benchmark/compare_results.py --chart --html
```
