"""
全局确定性种子锁定。

必须在任何随机操作之前调用。
所有入口点（train.py + benchmark/methods/）统一导入此模块。
"""

import os
import random
import numpy as np
import torch


def lock_seed(seed: int, deterministic: bool = True):
    """
    锁定所有随机源，确保完全可复现。

    Args:
        seed: 随机种子
        deterministic: 是否启用 CUDA 确定性模式（默认True，不可关闭）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    os.environ['PYTHONHASHSEED'] = str(seed)


def get_device(device_str: str = None) -> torch.device:
    """获取设备，自动检测 CUDA。"""
    if device_str and torch.cuda.is_available():
        return torch.device(device_str)
    elif torch.cuda.is_available():
        return torch.device('cuda:0')
    else:
        return torch.device('cpu')


def log_reproducibility(seed: int, device: torch.device):
    """打印可复现性设置信息。"""
    print(f"[experiments] Seed locked: {seed}")
    print(f"[experiments] Device: {device}")
    print(f"[experiments] cudnn.deterministic: {torch.backends.cudnn.deterministic}")
    print(f"[experiments] cudnn.benchmark: {torch.backends.cudnn.benchmark}")
    print(f"[experiments] PYTHONHASHSEED: {os.environ.get('PYTHONHASHSEED', 'not set')}")
