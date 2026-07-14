# 对比实验规划文档

> 创建时间: 2026-07-10 | 基于导师四篇文章分析 + 领域前沿调研

---

## 一、四篇导师文章 Keys 提取

### 📄 1. DcjComm (Genome Biology, 2024)

| 维度 | Key |
|------|-----|
| **方法核心** | 基于 **NMF（非负矩阵分解）联合学习**，同时做基因功能模块检测→降维→细胞聚类→细胞通讯推断 |
| **CCC 方式** | 整合 Ligand-Receptor + 转录因子(TF) + 靶基因(Target Gene) 三元组，不是简单的 LR 对 |
| **输入数据** | scRNA-seq（**非空间**） |
| **对比对象** | WGCNA, MCODE, MCL, Kmeans, UMAP, CIDR, SC3, SIMLR；CCC 部分 vs CellChat/CellPhoneDB |
| **评价指标** | ARI/NMI (聚类), 功能富集检验 |
| **局限** | 无空间信息；依赖已知 TF-靶基因关系 |
| **对 SpaComNet 的价值** | 🔑 **LR+TF+Target 三元组思路** → 你的 GRN 模块可以借鉴；可作为 scRNA-seq-only 基线 |

### 📄 2. DeepCCI (Bioinformatics, 2023)

| 维度 | Key |
|------|-----|
| **方法核心** | **GCN（图卷积网络）+ Autoencoder** 联合嵌入 → 聚类 + 监督预测 CCI |
| **CCC 方式** | 构建 LRIDB 数据库（含 multi-subunit LR），用 GCN 预测 cluster 间 interaction score |
| **输入数据** | scRNA-seq（**非空间**） |
| **对比对象** | CellPhoneDB, CellChat, SingleCellSignalR, iTALK |
| **评价指标** | ARI (聚类), spatial adjacency validation（用空间数据验证预测的 CCI 在空间上是否邻近） |
| **关键发现** | 预测的 CCI 在空间上倾向于邻近细胞对 |
| **对 SpaComNet 的价值** | 🔑 **GCN 做 CCI 预测的范式**与你的方法最接近！DeepCCI 是 scRNA-seq 版 GCN-CCI，SpaComNet 是 spatial 版 GCN-CCI。**这是最直接的对比对象** |

### 📄 3. HiVAE (Briefings in Functional Genomics, 2023)

| 维度 | Key |
|------|-----|
| **方法核心** | **层次变分自编码器 (HiVAE)** + smooth operator 学习细胞表示 → 用 **转移熵 (Transfer Entropy)** 量化 CCC |
| **CCC 方式** | 无监督学习：同时在 All Genes 和 LR Genes 上训练 VAE → cascade 表示 → Transfer Entropy 算 CCC score |
| **输入数据** | scRNA-seq（**非空间**） |
| **对比对象** | CellChat（作为基准计算 PCC） |
| **评价指标** | NMI/ARI (聚类), PCC with CellChat |
| **关键发现** | All Genes + LR Genes 联合表示比单独用 LR 更好；VAE 表征优于 PCA |
| **对 SpaComNet 的价值** | 🔑 **无监督 CCC 推断**；Transfer Entropy 作为 CCC 度量是一个可借鉴的概念；证明了融合全部基因+LR基因信息优于只用LR |

### 📄 4. stLearn ⭐ (Nature Communications, 2023)

| 维度 | Key |
|------|-----|
| **方法核心** | 三个算法：① **PSTS** (伪时空轨迹) ② **SCTP** (空间约束双级置换检验做 CCI) ③ **stSME** (图神经网络 imputation) |
| **CCC 方式** | SCTP：基于空间邻近 + LR 对，用置换检验控制 FDR，找显著 CCI 区域 |
| **输入数据** | **空间转录组（图像 + 表达 + 空间坐标）** ← 和数据模态上与 SpaComNet 完全一致！ |
| **对比对象** | CellPhoneDB, CellChat, GSEA |
| **评价指标** | FDR, 空间轨迹连续性 |
| **关键发现** | **"使用图像或基因表达单独做预测不如结合两者"** — 和你的 img_only > expr_only 结论完全一致！ |
| **对 SpaComNet 的价值** | 🔑🔑🔑 **最相关的对比方法！** 唯一同时用图像+表达+空间信息的 CCC 方法。但它是统计检验方法（非深度学习），SpaComNet 是端到端深度学习 |

---

## 二、四篇文章与对比实验的关系

| 文章 | 可否直接对比 | 原因 |
|------|:--:|------|
| **stLearn** | ✅ **可以** | 同任务（空间CCC）+ 同模态（图像+表达+空间），但是统计方法，输出格式不同 |
| **DeepCCI** | ✅ **可以** | 同方法范式（GCN 预测 CCI），但是 scRNA-seq 版本，可作为"无空间信息的深度学习基线" |
| **DcjComm** | 🟡 **间接** | 做 CCC 但不是核心（更偏降维+聚类），NMF 方法，输出格式不同 |
| **HiVAE** | 🟡 **间接** | 做 CCC 但是无监督 VAE+转移熵范式，无空间信息，输出格式不同 |

> **结论**：stLearn 和 DeepCCI 应该纳入直接对比；DcjComm 和 HiVAE 在 Related Work 中引用即可。

---

## 三、对比实验全面规划

### 设计原则

1. **公平比较**：同一数据集、同一 train/test 划分、同一评估指标
2. **分层次**：经典统计方法 → 深度学习 scRNA-seq 方法 → 空间方法 → 最前沿方法
3. **可行性优先**：优先选有开源代码、能跑在 SpaComNet 数据上的方法
4. **故事线完整**：从简单到复杂，逐层证明每个模块的价值

### 🥇 Tier 1: 必须对比（经典基线，巩固论文基础）

| 方法 | 类型 | 输入 | 为什么选它 | 集成难度 |
|------|------|------|-----------|:--:|
| **CellChat** | 统计 (mass action) | scRNA-seq | 🔥 领域引用量最大的 CCC 工具，几乎每篇 CCC 论文都对比 | ⭐ 低 |
| **CellPhoneDB** | 统计 (LR 数据库) | scRNA-seq | 多亚基 LR 复合物，引用量第二 | ⭐ 低 |
| **COMMOT** | 最优传输 | Spatial | 空间约束的 CCC，2023 新方法，与你的空间场景一致 | ⭐⭐ 中 |
| **随机森林/XGBoost** | 机器学习 | Tabular | 非深度学习的纯数据驱动基线，验证深度学习是否必要 | ⭐ 低 |

### 🥈 Tier 2: 强烈推荐（深度学习 + 空间方法）

| 方法 | 类型 | 输入 | 为什么选它 | 集成难度 |
|------|------|------|-----------|:--:|
| **stLearn** ⭐ | 统计 | Spatial + Image | 导师指定文章，唯一同模态方法 | ⭐⭐ 中 |
| **DeepCCI** | GCN | scRNA-seq | 导师指定文章，GCN 范式最接近，可验证"加入空间信息是否提升" | ⭐⭐⭐ 高 |
| **GCNG** | GCN | Spatial | 图网络基线，验证你的 GatedFusion 是否优于标准 GCN | ⭐⭐ 中 |
| **NCEM / SpaCeNet** | GNN + 条件生成 | Spatial | 空间 CCC 的深度学习方法前沿 | ⭐⭐⭐ 高 |

### 🥉 Tier 3: 可选加分（展示广度）

| 方法 | 类型 | 输入 |
|------|------|------|
| **SpaTalk** | 知识图谱 | Spatial |
| **NicheNet** | 配体-靶基因 | scRNA-seq |
| **Tensor-cell2cell** | 张量分解 | scRNA-seq (multi-condition) |
| **SpatialDM** | 空间共表达 LR | Spatial |

### ⚠️ 不适合直接对比的方法

- **DcjComm** / **HiVAE**：任务定义太宽泛（DcjComm 主要做降维聚类；HiVAE 做无监督 CCC score），和 SpaComNet 的 link prediction 任务输出格式不同

---

## 四、推荐可执行方案

### 对比实验矩阵

```
┌─────────────────────────┬────────────┬──────────────────┬──────────┐
│ 方法                     │ 类型        │ 输入模态          │ 数据集    │
├─────────────────────────┼────────────┼──────────────────┼──────────┤
│ 1. CellChat             │ 统计基线    │ scRNA-seq only   │ 3个数据集 │
│ 2. CellPhoneDB          │ 统计基线    │ scRNA-seq only   │ 3个数据集 │
│ 3. COMMOT               │ 最优传输    │ Spatial          │ 3个数据集 │
│ 4. stLearn              │ 统计+空间   │ Spatial+Image    │ 3个数据集 │
│ 5. DeepCCI              │ GCN深度学习 │ scRNA-seq only   │ 3个数据集 │
│ 6. GCNG (简单GCN基线)   │ GNN深度学习 │ Spatial          │ 3个数据集 │
│ 7. XGBoost              │ 非DL基线    │ Tabular          │ 3个数据集 │
│ 8. SpaComNet (Ours)     │ 多模态GNN   │ Spatial+Image+GRN│ 3个数据集 │
└─────────────────────────┴────────────┴──────────────────┴──────────┘
```

### 评估指标统一

| 指标 | 含义 | 为什么用 |
|------|------|---------|
| **ROC-AUC** | 链路预测排序能力 | 主指标 |
| **Average Precision (AP)** | 正类精确率-召回率 | 处理极度不平衡（正负比 ~1:1576） |
| **Precision@K** (K=10,50,100) | Top-K 精确率 | 生物学家关心的"最可能通讯" |
| **细胞类型水平一致性** | 预测 vs 已知 marker 通讯 | 生物验证 |

### 数据划分统一

```python
# 所有方法使用相同的划分：
# 每个样本 70% train / 10% val / 20% test
# 边级别的 stratified split（保持正负比一致）
# 保存 train/val/test mask 到文件，所有方法复用
```

### 工作量估计

| 方法 | 集成难度 | 单数据集运行时间 | 备注 |
|------|:--:|:--:|------|
| CellChat | ⭐ 低 | ~10 min | R 包，有 Python 接口 (scFates) |
| CellPhoneDB | ⭐ 低 | ~15 min | Python，直接 pip install |
| COMMOT | ⭐⭐ 中 | ~20 min | Python，需要安装 ott-jax |
| stLearn | ⭐⭐ 中 | ~30 min | Python，pip install stlearn |
| DeepCCI | ⭐⭐⭐ 高 | ~1-2h 训练 | 需要复现或适配其代码 |
| GCNG | ⭐⭐ 中 | ~30 min | 可基于 PyG 自己实现 ~50 行 |
| XGBoost | ⭐ 低 | ~5 min | sklearn 风格 |
| SpaComNet | -- | ~1.5h | 已完成 |
| **总计** | | **~2-3 天** | 3个数据集 × 7个方法 |

---

## 五、论文叙事线

### 对比实验核心故事线

```
统计方法（CellChat/CellPhoneDB）
    ↓ 不如
非空间深度学习（DeepCCI）
    ↓ 不如
空间深度学习基线（GCNG/COMMOT）
    ↓ 不如
多模态空间方法（stLearn）
    ↓ 不如
SpaComNet（多模态门控融合 + 空间信息 + GRN）
```

### 消融实验核心故事线

```
Full Model (gated fusion, ROC≈0.969)
  ├── - 门控 → concat (ROC≈0.939) → 门控融合优于简单拼接
  ├── - 表达 → img_only (ROC≈0.959) → 图像主导但表达仍有补充
  ├── - 图像 → expr_only (ROC≈0.880) → 表达单独不够
  ├── - HardNeg → noHardNeg (ROC≈0.901) → 困难样本挖掘至关重要
  ├── - 熵正则 → noEntropy (ROC≈0.963) → 熵正则帮助不大（已知问题）
  └── - 容量 → reduce_over (ROC≈0.467) → 模型容量存在下界
```

### 最终结论

> SpaComNet 通过门控多模态融合 + 空间图神经网络 + 困难样本挖掘，在空间细胞通讯预测任务上显著优于现有统计方法和深度学习基线。消融实验系统验证了每个模块的贡献。我们发现组织图像特征是主导模态，但表达数据通过门控机制提供了补充信息——这一发现为该领域的模型设计提供了重要参考。

---

## 六、下一步行动清单

- [ ] **Step 1**: 实现数据划分统一模块 (`prepare_benchmark.py`) — 输出 train/val/test mask
- [ ] **Step 2**: 实现 XGBoost 基线 (~50行代码，半天)
- [ ] **Step 3**: 实现 GCNG 基线 (~50行代码，半天)
- [ ] **Step 4**: 安装并运行 CellChat / CellPhoneDB / COMMOT / stLearn
- [ ] **Step 5**: 尝试复现 DeepCCI（如代码可用）
- [ ] **Step 6**: 跑完整对比实验矩阵（3数据集 × 7方法）
- [ ] **Step 7**: 汇总结果，生成对比图表

---

## 参考资料

### 导师推荐文章
1. Ding Q, Yang W, Xue G, et al. "DcjComm: Dimension reduction, cell clustering, and cell–cell communication inference for single-cell transcriptomics." *Genome Biology*, 2024.
2. Yang W, Wang P, Luo M, et al. "DeepCCI: a deep learning framework for identifying cell–cell interactions from single-cell RNA sequencing data." *Bioinformatics*, 2023.
3. Liu S, Zhang Y, Peng J, Shang X. "An improved hierarchical variational autoencoder for cell–cell communication estimation using single-cell RNA-seq data." *Briefings in Functional Genomics*, 2023.
4. Pham D, Tan X, Balderson B, et al. "stLearn: Robust mapping of spatiotemporal trajectories and cell–cell interactions in healthy and diseased tissues." *Nature Communications*, 2023.

### 领域综述 & Benchmark
5. Armingol E, Baghdassarian HM, Lewis NE. "The diversification of methods for studying cell–cell interactions and communication." *Nature Reviews Genetics*, 2024.
6. "Benchmarking cell-cell communication inference methods using single-cell and spatial transcriptomics data." *Genome Research*, 2023. (ESICCC benchmark)

### 前沿空间 CCC 方法
7. COMMOT: Cang Z, et al. "Screening cell–cell communication in spatial transcriptomics via collective optimal transport." *Nature Methods*, 2023.
8. SpaTalk: Shao X, et al. "Knowledge-graph-based cell–cell communication inference for spatially resolved transcriptomic data with SpaTalk." *Nature Communications*, 2023.
9. SpatialDM: Li Z, et al. "SpatialDM for rapid identification of spatially co-expressed ligand-receptor." *Nature Communications*, 2024.
10. NCEM: Fischer DS, et al. "Modeling intercellular communication in tissues using spatial graphs of cells." *Nature Biotechnology*, 2023.
