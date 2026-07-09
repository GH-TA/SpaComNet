# def get_acc(adj_rec,adj_label):
#     labels_all = adj_label.to_dense().view(-1).long()
#     preds_all = (adj_rec > 0.5).view(-1).long()
#     accuracy = (preds_all == labels_all).sum().float() / labels_all.size(0)
#     return accuracy
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
import warnings
warnings.filterwarnings("ignore")

def get_scores(edges_pos, edges_neg, adj_rec, adj_orig=None):
    """
    修复：兼容 NumPy 数组/张量输入，解决 device 属性调用错误
    核心保留：安全 sigmoid、GPU 加速、异常处理、数据泄露检测
    """
    # ========== 核心修复：统一处理 adj_rec 的数据类型 ==========
    # 标记原始输入类型，统一转为张量（保留设备信息）
    if isinstance(adj_rec, np.ndarray):
        # NumPy 数组 → 张量（默认 CPU，可根据需求指定 GPU）
        adj_rec = torch.tensor(adj_rec, dtype=torch.float32, device="cpu")
    elif not isinstance(adj_rec, torch.Tensor):
        raise TypeError(f"adj_rec 仅支持 NumPy 数组或 PyTorch 张量，当前类型：{type(adj_rec)}")
    
    # 确保 adj_rec 在合理设备上（避免 CPU/GPU 不匹配）
    device = adj_rec.device

    # ========== 原有核心逻辑：安全 sigmoid + 张量处理 ==========
    def safe_sigmoid(x):
        """安全的 sigmoid 实现，避免极端值问题"""
        return torch.sigmoid(torch.clamp(x, min=-50, max=50))
    
    # 统一处理 edges_pos/edges_neg 为 tensor（使用上面获取的 device）
    if not isinstance(edges_pos, torch.Tensor):
        edges_pos = torch.tensor(edges_pos, dtype=torch.long, device=device)
    if not isinstance(edges_neg, torch.Tensor):
        edges_neg = torch.tensor(edges_neg, dtype=torch.long, device=device)
    
    # 应用 sigmoid 并限制范围
    pos_preds = safe_sigmoid(adj_rec[edges_pos[:, 0], edges_pos[:, 1]])
    neg_preds = safe_sigmoid(adj_rec[edges_neg[:, 0], edges_neg[:, 1]])
    
    # 构建统一张量
    preds_all = torch.cat([pos_preds, neg_preds])
    labels_all = torch.cat([torch.ones_like(pos_preds), torch.zeros_like(neg_preds)])
    
    # 安全处理空预测
    if len(preds_all) == 0:
        return 0.5, 0.5
    
    # ========== 原有核心逻辑：sklearn 计算指标 ==========
    try:
        # 将数据移到 CPU（sklearn 需要 numpy）
        preds_np = preds_all.cpu().numpy()
        labels_np = labels_all.cpu().numpy()
        
        # 确保没有 NaN 值
        if np.isnan(preds_np).any():
            print("⚠️ 警告：预测值包含 NaN，已替换为 0.5")
            preds_np = np.nan_to_num(preds_np, nan=0.5)
        
        # 计算指标
        roc_score = roc_auc_score(labels_np, preds_np)
        ap_score = average_precision_score(labels_np, preds_np)
        
        # 验证指标合理性
        if roc_score > 0.999:
            print(f"⚠️ 警告：ROC={roc_score:.6f} 可能存在数据泄露")
        
        return roc_score, ap_score
        
    except Exception as e:
        print(f"❌ 指标计算错误: {str(e)}")
        return 0.5, 0.5

def _fast_auc(labels, predictions):
    """
    GPU加速的AUC计算（无需CPU转换）
    兼容：张量输入，自动处理设备匹配
    """
    # 确保输入为张量且设备一致
    if isinstance(labels, np.ndarray):
        labels = torch.tensor(labels, dtype=torch.float32, device=predictions.device)
    if isinstance(predictions, np.ndarray):
        predictions = torch.tensor(predictions, dtype=torch.float32, device=labels.device)
    
    # 排序预测值
    sorted_indices = torch.argsort(predictions, descending=True)
    labels_sorted = labels[sorted_indices]
    
    # 计算TP和FP
    cum_labels = torch.cumsum(labels_sorted, 0)
    total_pos = cum_labels[-1] if len(cum_labels) > 0 else 0
    total_neg = len(labels_sorted) - total_pos
    
    # 避免除零
    if total_pos == 0 or total_neg == 0:
        return torch.tensor(0.5, device=labels.device)
    
    # 计算TPR和FPR
    tpr = cum_labels / total_pos
    fpr = torch.arange(1, len(labels_sorted)+1, device=labels.device) / total_neg
    
    # 计算AUC（梯形法）
    auc_value = torch.trapz(tpr, fpr)
    return torch.clamp(auc_value, 0.0, 1.0)

def get_acc(adj_rec, adj_label):
    """
    修复：兼容 NumPy 数组输入，保持 GPU 计算优先级
    """
    # ========== 核心修复：统一数据类型 + 设备匹配 ==========
    # 处理 adj_rec
    if isinstance(adj_rec, np.ndarray):
        adj_rec = torch.tensor(adj_rec, dtype=torch.float32)
    # 处理 adj_label
    if isinstance(adj_label, np.ndarray):
        adj_label = torch.tensor(adj_label, dtype=torch.float32)
    
    # 确保两者设备一致
    adj_rec = adj_rec.to(adj_label.device)

    # ========== 原有核心逻辑：GPU 上计算准确率 ==========
    # 避免不必要的to_dense调用
    if hasattr(adj_label, 'to_dense'):
        labels_all = adj_label.to_dense().view(-1).long()
    else:
        labels_all = adj_label.view(-1).long()
    
    # 使用阈值0.5进行二值化
    preds_all = (torch.sigmoid(adj_rec) > 0.5).view(-1).long()
    
    # 确保在相同设备上计算
    accuracy = (preds_all == labels_all).sum().float() / labels_all.size(0)
    return accuracy