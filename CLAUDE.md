# CLAUDE.md — SpaComNet 项目说明书

> 最后更新: 2026-07-09 | 给下一个 Claude 会话的上下文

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
