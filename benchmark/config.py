"""
SpaComNet 对比实验 — 共享配置
"""
import os

# ==================== 项目根目录 ====================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==================== 数据集 ====================
# 目标数据集列表（自动发现子样本）
BENCHMARK_DATASETS = [
    'Dataset/GSE158704',
    'Dataset/GSE299573',
    # 服务器上还有 GSE175540, GSE225475
]

# ==================== 方法注册表（执行顺序） ====================
BENCHMARK_METHODS = [
    'xgboost',
    'gcng',
    'image_gcn',
    'spatial_gcn',
    'spatial_gat',
    'commot',
    'stlearn',
    'cellphonedb',
    'cellchat',
    'deepcci',
    'deeplinc',
    'spacomnet',
]

# ==================== 划分参数 ====================
BENCHMARK_SEED = 42
TRAIN_RATIO = 0.85
VAL_RATIO = 0.05
TEST_RATIO = 0.10

# ==================== 必需指标 ====================
REQUIRED_METRICS = [
    'roc_auc',
    'average_precision',
    'precision_at_10',
    'precision_at_50',
    'precision_at_100',
]

# ==================== 路径 ====================
SPLITS_DIR = os.path.join(ROOT, 'benchmark_splits')
RESULTS_DIR = os.path.join(ROOT, 'benchmark_results')
PROGRESS_DIR = os.path.join(ROOT, 'benchmark_progress')
REPORTS_DIR = os.path.join(ROOT, 'benchmark_reports')
MANIFEST_PATH = os.path.join(SPLITS_DIR, 'manifest.json')
