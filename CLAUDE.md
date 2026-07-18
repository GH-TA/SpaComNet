# CLAUDE.md — SpaComNet

> 2026-07-18 | 管线完成 · 稳定性分析在跑 · CASE 分析 A1 完成

---

## 项目概要

**SpaComNet** = 空间转录组细胞通讯预测。多模态输入（图像 ResNet50 + 基因表达 + GRN），输出 [N,N] 通讯邻接矩阵。

- **环境**: Windows 11, Conda `scn` (Python 3.10), RTX 5060 Ti 16GB
- **用户**: GH-TA, 学术研究者
- **服务器**: AutoDL (autodl-tmp), `root@autodl-container-...`
- **GitHub**: `GH-TA/SpaComNet` (私有), 分支 `master`

---

## 核心命令

```bash
# 数据处理管线（本地或服务器）
python File_organization.py                    # 1. 整理原始文件
python process_data.py                         # 2. 提特征（慢，图像 ~1h）
python benchmark/prepare_all.py                # 3. 一键生成全部划分

# 训练
python -u train.py --benchmark_split benchmark_splits/GSE158704/GSM4797916_A1 \
    --result_dir benchmark_results/xxx/spacomnet --device cuda:0 [--seed 42]

# 一键稳定性分析
python benchmark/run_stability.py                                    # 训练 + 汇总
python benchmark/run_stability.py --summarize-only                   # 只重新汇总
python benchmark/run_stability.py --samples A1,A4 --seeds 42,123,456

# CASE 分析
python benchmark/case_analysis.py --sample A1
```

---

## 关键数据流

```
Dataset/  →  prepare_all.py  →  benchmark_splits/  →  train.py  →  benchmark_results/
  30GB                             17GB (自动生成)                    metrics.json + predictions.npz
```

`prepare_all.py` 依次生成 4 种划分：主(85/5/10)、有向 CCI、跨区域、有向+跨区域。

---

## 新增脚本（本次会话）

| 文件 | 功能 |
|------|------|
| `benchmark/prepare_all.py` | 一键运行 4 个 prepare 脚本 |
| `benchmark/run_stability.py` | 多样本多 seed 稳定性分析 + 汇总 mean±std |
| `benchmark/case_analysis.py` | 新发现通讯 + 空间可视化 + L-R 分析 |
| `train.py --seed` | 新增 `--seed` 参数（原写死 42） |

---

## 当前状态

| 任务 | 状态 |
|------|:--:|
| 12 方法 × 5 样本 benchmark | ✅ 跑完 |
| 跨区域 benchmark | ✅ 15/15 |
| 有向 CCI benchmark | ⚠️ 4/5（Visium 没跑） |
| 稳定性分析 | 🔄 服务器跑完，汇总已修复 |
| CASE A1 | ✅ 报告在 `benchmark_reports/case_study/` |
| CASE A4 / Visium | 📋 待做 |

---

## ⚠️ 重要注意事项

1. **Windows GBK 编码问题** — 脚本里有 `sys.stdout = io.TextIOWrapper(...)` 修复，新增脚本必须加
2. **数据泄露教训** — 消息传递图不能包含测试边信息，必须用 adj_train 或独立空间图
3. **`best_model.pth` 巨大**（~500MB-1GB），只保留 `metrics.json` 即可
4. **CASE 分析发现** — 模型输出在 0.7311 饱和，sigmoid+BCE 导致；改 temperature scaling 可缓解
5. **`train_v4.py` 已废弃** — 用 `train.py`

---

## 项目结构

```
SCN/
├── train.py                          # 唯一训练脚本
├── process_data.py                   # 特征提取管线
├── File_organization.py              # 原始文件整理
├── model/                            # 模型组件 (spacomnet/fusion/layers/training/args)
├── benchmark/
│   ├── config.py                     # 方法注册 + 路径配置
│   ├── prepare_all.py                # 🆕 一键生成划分
│   ├── prepare_benchmark.py          # 主 benchmark 划分
│   ├── prepare_directed_cci.py       # 有向 CCI 邻接矩阵
│   ├── prepare_benchmark_directed.py # 有向划分
│   ├── prepare_cross_region.py       # 跨区域划分
│   ├── run_benchmark.py              # 批量编排
│   ├── run_stability.py              # 🆕 稳定性分析
│   ├── case_analysis.py              # 🆕 CASE 分析
│   ├── compare_results.py            # 汇总图表
│   ├── baselines/                    # XGBoost/GCNG/SpatialGCN/ImageGCN/SpatialGAT
│   └── external/                     # DeepLinc/CellPhoneDB/CellChat/DeepCCI/COMMOT/stLearn
├── benchmark_splits/                 # 自动生成，不提交
├── benchmark_results/                # 实验结果
├── benchmark_reports/                # 图表 + 报告
└── Dataset/                          # 原始数据，不提交
```
