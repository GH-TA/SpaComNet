# CHANGELOG — 每日工作记录

---

## 2026-07-18 | 稳定性分析 + CASE + 工具链完善

### 新增
- **`benchmark/prepare_all.py`** — 一键生成全部 4 种数据划分
- **`benchmark/run_stability.py`** — 多样本多 seed 稳定性分析 + 自动汇总 mean±std
- **`benchmark/case_analysis.py`** — CASE 分析：新发现通讯、空间可视化、L-R 配体-受体匹配
- **`train.py --seed`** — 随机种子参数化（原写死 42）

### 修复
- `run_stability.py` import 作用域 bug（pd/np 在 main() 内导致 summarize() 崩）
- `prepare_all.py` Windows GBK 编码问题
- 服务器 `git stash` 解决本地冲突

### 结果
- `prepare_all.py` 本地验证：20 个划分全部生成成功
- A1 CASE 分析完成：发现 50 条新通讯，Top L-R 对有生物学意义 (B2M-TFRC, HLA-A-APLP2 等)
- ⚠️ 发现模型输出饱和问题（所有新边得分 0.7311），后续需 temperature scaling

### 服务器
- 稳定性分析 15/15 训练成功，`--summarize-only` 修复后重新汇总
- AutoDL, `root@autodl-container-...`

### 清理
- 删除 `benchmark_splits/`（17GB）并重新生成验证流程
- 删除旧文件清单已整理（见会话记录）
- CLAUDE.md 精简（430→70行）
- GitHub `benchmark-integration` 合并到 `master`

---

## 2026-07-17 | 数据处理管线修复 + 有向 CCI 重构

### 修复的 Bug（8 个）
| # | 文件 | 问题 |
|:--:|------|------|
| 1 | `model/args.py` | 缺 `processed_data_dir` |
| 2 | `model/args.py` | 缺 `platform` |
| 3 | `File_organization.py` | `data_root` list→string |
| 4 | `File_organization.py` | `os.getcwd()` 路径不稳定 |
| 5 | `File_organization.py` | 无差别解压 .gz |
| 6 | `File_organization.py` | 扁平化逻辑不完善 |
| 7 | `model/create_link_matrix.py` | CSV 表头导致空矩阵 |
| 8 | `model/image_crop.py` | 同上 |

### 有向 CCI 重构
- 新增 `prepare_directed_cci.py` — L-R 数据库生成有向邻接矩阵
- 新增 `prepare_benchmark_directed.py` — 有向数据划分
- 新增 `run_directed_benchmark.py` / `compare_directed_benchmark.py` — 编排 + 对比
- 新增 `diagnose_directed_visium.py` — 数据泄露检查
- `train.py`: send/recv 双嵌入解码器 + temperature scaling
- 4/5 样本完成（Visium 太慢砍掉）

### 管线验证
- GSE158704_RAW.tar 完整走通：File_organization → process_data → prepare_benchmark → train

---

## 2026-07-16 | 跨区域 Benchmark

### 新增
- `benchmark/annotate_cell_types.py` — Leiden 聚类标注
- `benchmark/evaluate_cross_cell_type.py` — 跨细胞类型评估
- `benchmark/prepare_cross_region.py` — 跨区域划分
- `benchmark/run_cross_region.py` — 跨区域编排

### 修复
- `train.py`: adj_norm 与 adj_label 解耦（跨区域用空间 k-NN 图）
- to_dense_or_sparse_tensor() 性能修复（74s→1.2s/epoch）

### 结果
- 跨区域 15/15 跑完：SpatialGCN 0.787 > XGBoost 0.621 > SpaComNet 0.583

---

## 2026-07-15 | Benchmark 基线完成 + DeepLinc 集成

### 主要工作
- SpaComNet 接入 `run_benchmark.py` + argparse CLI
- 5 个外部方法 wrapper（CellPhoneDB/CellChat/DeepCCI/COMMOT/stLearn）
- DeepLinc 集成（VGAE+对抗正则化）
- 3 个多模态 GNN 基线（SpatialGCN/ImageGCN/SpatialGAT）
- 少样本 benchmark 框架

### 数据泄露修复
- SpatialGCN/ImageGCN 消息传递图从空间 k-NN 改为 adj_train
- GCNG 的 65% 泄露也已修复

### 结果
- 12 方法 × 5 样本完整结果
- SpaComNet Mean ROC 0.940（排名第 3）

### 关键认知
- 当前 benchmark 本质是 transductive graph completion
- 设计了 4 个更难任务：少样本/跨区域/跨细胞类型/方向预测
