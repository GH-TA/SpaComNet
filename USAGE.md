# SpaComNet 使用指南

> 最后更新: 2026-07-14 | VS Code + PowerShell 环境

---

## 环境

- **Python**: `C:/Users/ASUS/.conda/envs/scn/python.exe` (Conda `scn` 环境)
- **GPU**: NVIDIA GeForce RTX 5060 Ti (16GB)
- **终端**: VS Code → PowerShell

先在终端设一个别名，后面直接用 `$PY`：

```powershell
$PY = "C:/Users/ASUS/.conda/envs/scn/python.exe"
```

---

## 一、Benchmark 对比实验（统一划分，公平对比）

### 1.1 准备数据（只需跑一次）

```powershell
& $PY -u benchmark/prepare_benchmark.py
```

生成 `benchmark_splits/` 下的 `features.npz` + `split.npz`（训练/验证/测试固定划分）。

### 1.2 跑 SpaComNet（本模型）

```powershell
# 单样本（验证用）
& $PY -u train_v4.py `
  --benchmark_split benchmark_splits/GSE158704/GSM4797916_A1 `
  --result_dir benchmark_results/GSE158704/GSM4797916_A1/spacomnet `
  --device cuda:0

# 批量跑全部 5 个样本（推荐）
& $PY -u benchmark/run_benchmark.py --only spacomnet
```

### 1.3 跑基线方法

```powershell
# XGBoost（纯表达+图像，无空间特征）
& $PY -u benchmark/run_benchmark.py --only xgboost

# GCNG（表达 k-NN 图 GCN）
& $PY -u benchmark/run_benchmark.py --only gcng

# 一次跑全部基线
& $PY -u benchmark/run_benchmark.py --only xgboost,gcng

# 跑全部方法（包括外部方法，需要先装依赖）
& $PY -u benchmark/run_benchmark.py
```

### 1.4 查看对比结果

```powershell
# 终端表格
& $PY benchmark/compare_results.py

# 生成图表 + HTML 报告
& $PY benchmark/compare_results.py --chart --html
# → 图表: benchmark_reports/summary_chart.png
# → HTML: benchmark_reports/report.html
```

---

## 二、传统训练模式（不参与 benchmark 对比）

用 `model/args.py` 配置的 `data_root` 和 `ablation_mode`：

```powershell
# 改 model/args.py 中的 data_root 和 ablation_mode，然后：
& $PY -u train_v4.py
```

训练结果保存在 `result/` 目录。

---

## 三、批量消融实验

```powershell
# 改 model/args.py 中的 ABLATION_LIST，然后：
& $PY -u ablation_runner.py

# 部分选项
& $PY -u ablation_runner.py --force          # 忽略进度重跑
& $PY -u ablation_runner.py --only no_swa    # 只跑指定消融
& $PY -u ablation_runner.py --from 3         # 从第 3 个开始续跑
```

---

## 四、监控与调试

### 4.1 实时看训练日志

```powershell
# 持续刷新（Ctrl+C 停止）
Get-Content benchmark_results/GSE158704/GSM4797916_A1/spacomnet/run_output.txt -Tail 15 -Wait
```

### 4.2 检查 GPU 状态

```powershell
nvidia-smi
```

### 4.3 门控诊断

训练日志中关键行，每 50 轮打印一次：

```
[门控诊断 Epoch 50] 表达:0.6776 图像:0.3224 熵:0.6277
```

| 指标 | 正常范围 | 异常 |
|------|----------|------|
| 表达权重 (Gate[E:...]) | > 0.25 | < 0.15 → 门控坍塌 |
| 门控熵 (H=...) | > 0.55 | < 0.4 → 模态坍缩 |
| Val ROC | 持续上升 | 停滞不涨 |

---

## 五、VS Code 快捷键

| 操作 | 快捷键 |
|------|--------|
| 打开终端 | `` Ctrl+` `` |
| 运行当前文件 | 右键 → `Run Python File in Terminal` |
| F5 调试 | 选择预设配置运行 |
| 停止运行 | 终端中按 `Ctrl+C` |

---

## 六、输出文件说明

```
benchmark_results/
└── GSE158704/
    └── GSM4797916_A1/
        └── spacomnet/
            ├── metrics.json      ← ROC-AUC, AP, Precision@K
            ├── predictions.npz   ← 完整预测邻接矩阵
            ├── runtime.json      ← 耗时、版本信息
            ├── run_output.txt    ← 完整训练日志
            ├── training_log.txt  ← 结构化训练记录
            └── best_model.pth    ← 最佳模型权重
```

---

## 七、项目结构速查

| 文件 | 作用 |
|------|------|
| `train_v4.py` | 训练主脚本（支持普通模式 + benchmark 模式） |
| `model/args.py` | 全局超参数配置 |
| `ablation_runner.py` | 批量消融实验编排器 |
| `gate_diagnosis.py` | 门控坍塌诊断工具 |
| `benchmark/prepare_benchmark.py` | 生成统一数据划分 |
| `benchmark/run_benchmark.py` | 对比实验编排器 |
| `benchmark/compare_results.py` | 汇总对比报告 |
| `benchmark/config.py` | Benchmark 共享配置 |
| `CLAUDE.md` | 项目上下文文档 |
