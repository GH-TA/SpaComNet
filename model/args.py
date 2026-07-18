"""
SpaComNet 全局配置中心 (精简最优版)
两套消融系统合并为一套，消除冲突
"""

import os
import glob

# ==================== 项目根目录 ====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == 'model' else "."

# ==================== 数据集配置 ====================
# 单路径: data_root = "Dataset/GSE158704/GSM4797916_A1"
# 多路径: data_root = ["Dataset/GSE158704", "Dataset/GSE225475"]
# HD数据: data_root = ["Dataset/GSE299573_dense/GSM9040999_square"]
# data_root = ['Dataset/GSE175540', 'Dataset/GSE225475', 'Dataset/GSE299573']

data_root = ['Dataset\GSE158704\GSM4797916_A1']
processed_data_dir = "Dataset"

# ==================== 消融实验列表（ablation_runner.py 遍历此列表）====================
# 修改这里控制批量跑哪些消融，ablation_runner.py 会自动读取
# 单项测试时直接改下面的 ablation_mode 即可
ABLATION_LIST = [
    None,           # 1. 全模型 baseline (SWA + gated + 完整组件)
    'no_swa',       # 2. 禁SWA（消融对照基线）
    'img_only',     # 3. 仅图像 — 验证多模态>单模态的关键
    'expr_only',    # 4. 仅表达 — 证明表达单独不够
    'concat',       # 5. 拼接融合 — 证明门控必要性
    'no_hard_neg',  # 6. 去困难样本 — 重要组件
    'no_entropy',   # 7. 去熵正则 — 修复后应有影响
    'reduce_over',  # 8. 过度降容 — 负面对照
    'no_reduce',    # 9. 不降容 — 容量对比
    # 以下可选（按需取消注释）:
    # 'film',       # 单向FiLM
    # 'hadamard',   # Hadamard
    # 'no_grn',     # 去GRN
    # 'no_spatial', # 去空间约束
    # 'no_anneal',  # 无退火
]

# ==================== 平台/数据格式 ====================
# "10X" (Visium) | "MERFISH" | "HDST"
platform = "10X"

# ==================== GPU 配置 ====================
gpu_id = 0

# ==================== 模型架构 ====================
hidden_size = 1024
latent_size = 512
dropout = 0.5
use_gat = False          # GCN 更稳定

# ==================== 融合模式 ====================
# gated : Sigmoid软边界门控 ✅ 唯一推荐
# 其他(concat/film/bifilm/hadamard)仅用于消融对照
fusion_mode = 'gated'

# ==================== 训练超参数 ====================
expr_prior = 0.65
learning_rate = 0.0001
num_epoch = 300
weight_decay = 1e-5

# 各组件学习率倍数
lr_mult = {
    'image_encoder': 1.0,
    'expression_encoder': 1.0,
    'grn_encoder': 0.5,
    'cell_encoder': 0.5,
    'attention_fusion': 10.0,
    'gated_fusion': 20.0,
    'decoder': 1.0
}

# ==================== 损失函数 ====================
focal_alpha = 0.25
focal_gamma_base = 2.0

# 表达重建损失（修复多模态坍塌的关键）
# 强制 fusion_emb 保留表达信息，防止图像模态独占
expr_recon_weight = 0.1        # 重建损失权重（0=禁用, 0.05~0.2 推荐）
expr_recon_warmup = 20         # 重建损失预热轮数（前N轮不启用，让编码器先收敛）

# 门控熵正则（防止门控坍塌到单模态）
entropy_reg_weight = 0.5       # 熵正则权重（原来0.08，加大到0.5）
entropy_reg_target = 0.6       # 目标熵阈值（低于此值开始惩罚，最大熵≈0.693）

# 门控诊断（训练时自动记录门控权重分布）
gate_diag_interval = 10        # 每隔N轮打印门控权重

# 对比学习
contrastive_weight = 0.15
contrastive_temp = 0.2
neg_pool_size = 10000
contrastive_neg_samples = 5000

# 空间约束权重
spatial_near_w = 0.02
spatial_mid_w = 0.01
spatial_far_w = 0.005

# 正则化
anti_collapse_weight = 0.1
focal_warmup_epochs = 20
hard_neg_margin = 0.5

# ==================== 早停与调度 ====================
early_stop_patience = 60
early_stop_start_epoch = 120
grad_clip_norm = 5.0

# ==================== 【消融实验配置 - 唯一入口】====================
#
# 使用方式：只改这一行，其他全部自动
#
# None          → 默认最优（SWA动态 + 小样本不降容）
# 'no_swa'      → 无条件禁用SWA（消融对照）
# 'no_hard_neg' → 去掉困难样本（会崩盘，仅对照）
# 'expr_only'   → 仅用表达（小样本崩盘，仅对照）
# 'img_only'    → 仅用图像（消融对照）
# 'concat'      → 拼接融合（崩-7%，仅对照）
# 'film'        → 单向FiLM（崩-6.4%，仅对照）
# 'bifilm'      → 双向FiLM（崩-6.6%，仅对照）
# 'hadamard'    → Hadamard（崩-6.5%，仅对照）
# 'no_reduce'   → 强制不降容（小样本用）
# 'reduce_over' → 过度降容（灾难对照）
# 'no_anneal'   → 无退火（差异极小）
# 'anneal_2stage' → 两阶段退火（差异极小）
# 'no_grn'      → 去掉GRN（影响极小）
# 'no_spatial'  → 去掉空间约束（影响极小）
# 'no_entropy'  → 去掉熵正则（影响极小）
#
ablation_mode = None

# ==================== 路径生成函数 ====================

def get_paths(current_root=None):
    if current_root is None:
        current_root = data_root
    if isinstance(current_root, list):
        actual_root = current_root[0] if len(current_root) > 0 else "Dataset/GSE252176"
    else:
        actual_root = current_root

    base = os.path.normpath(os.path.join(ROOT, actual_root))
    actual = base

    if os.path.isdir(base):
        if not os.path.exists(os.path.join(base, "spatial")):
            subs = [d for d in os.listdir(base) 
                    if os.path.isdir(os.path.join(base, d)) and not d.startswith('.')]
            if len(subs) == 1:
                sub = subs[0]
                if sub in os.path.basename(base) or sub.isupper() or len(sub) <= 3:
                    actual = os.path.join(base, sub)

    spatial = os.path.join(actual, "spatial")

    img = os.path.join(spatial, "tissue_hires_image.png")
    if os.path.exists(spatial):
        for f in os.listdir(spatial):
            if f.endswith(".png") and "hires" in f.lower():
                img = os.path.join(spatial, f)
                break

    coord = os.path.join(spatial, "tissue_positions_list.csv")
    candidates = glob.glob(os.path.join(spatial, "*tissue_positions*.csv"))
    if candidates:
        coord = candidates[0]

    name = os.path.basename(actual)
    parent = os.path.basename(os.path.dirname(actual))
    full_name = f"{parent}_{name}" if parent.startswith("GSE") and name.startswith("GSM") else name

    return {
        'data_root': actual_root,
        'actual_path': actual,
        'spatial_dir': spatial,
        'image_path': img,
        'save_path': os.path.join(actual, "patch"),
        'coord_path': coord,
        'scale_path': os.path.join(spatial, "scalefactors_json.json"),
        'count_path': os.path.join(spatial, f"{full_name}_count.tsv"),
        'dataset_name': full_name,
        'tf_path': os.path.join(ROOT, "Dataset", "TFTG", "Curate", "Curate.txt"),
        'lr_path': os.path.join(ROOT, "Dataset", "L_R_file", "human_lr_pair.txt"),
        'result_path': os.path.join(ROOT, "result"),
        'model_path': os.path.join(ROOT, "result", "SpaComNet_best.pth")
    }

# ==================== 向后兼容变量 ====================
try:
    _paths = get_paths(data_root[0] if isinstance(data_root, list) else data_root)
except Exception:
    _paths = {
        'data_root': data_root[0] if isinstance(data_root, list) else data_root,
        'actual_path': '.', 'spatial_dir': '.', 'image_path': '',
        'save_path': '.', 'coord_path': '', 'scale_path': '',
        'count_path': '', 'dataset_name': 'unknown',
        'tf_path': '', 'lr_path': '',
        'result_path': 'result', 'model_path': 'result/model.pth'
    }

data_root_actual = _paths['actual_path']
spatial_dir = _paths['spatial_dir']
image_path = _paths['image_path']
save_path = _paths['save_path']
coord_path = _paths['coord_path']
scale_path = _paths['scale_path']
count_path = _paths['count_path']
tf_target_file_path = _paths['tf_path']
l_r_file_path = _paths['lr_path']
result_save_path = _paths['result_path']
best_model_save = _paths['model_path']

# ==================== 数据集发现工具 ====================

def is_dataset(path):
    if not os.path.isdir(path):
        return False
    spatial = os.path.join(path, "spatial")
    raw = os.path.join(path, "raw_feature_bc_matrix")
    return os.path.exists(spatial) or os.path.exists(raw) or any(f.endswith('.h5') for f in os.listdir(path))

def discover_datasets(parent):
    if not os.path.exists(parent):
        return []
    items = [d for d in os.listdir(parent) 
             if os.path.isdir(os.path.join(parent, d)) and not d.startswith('.')]
    datasets = []
    for item in items:
        if item in ['result', '__pycache__', 'TFTG', 'L_R_file']:
            continue
        path = os.path.join(parent, item)
        if is_dataset(path):
            datasets.append((path, item))
    return datasets