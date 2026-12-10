"""
多模态融合模块 — 只保留已验证的融合策略

保留:
  GatedFusion       — 带下界保护的门控融合 (标准)
  DummyFusion       — 消融用 (expr_only / img_only)
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class GatedFusion(nn.Module):
    """门控融合 (带下界保护，防模态坍塌)"""

    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3, expr_prior=0.65, lower_bound=0.1):
        super().__init__()
        self.lower_bound = lower_bound
        self.range = max(0.01, 1.0 - 2 * lower_bound)
        self.gate = nn.Sequential(
            nn.Linear(expr_dim + image_dim, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, 2)
        )
        raw_expr = max(0.01, min(0.99, (expr_prior - lower_bound) / self.range))
        raw_img = max(0.01, min(0.99, (1 - expr_prior - lower_bound) / self.range))
        self.gate[-1].bias.data = torch.tensor([
            math.log(raw_expr / (1 - raw_expr)),
            math.log(raw_img / (1 - raw_img))
        ])
        self.expr_proj = nn.Linear(expr_dim, output_dim) if expr_dim != output_dim else nn.Identity()
        self.image_proj = nn.Linear(image_dim, output_dim) if image_dim != output_dim else nn.Identity()

    def forward(self, expr_feat, image_feat, temperature=1.0):
        alpha = self.gate(torch.cat([expr_feat, image_feat], dim=1)) / temperature
        raw = torch.sigmoid(alpha)
        gates = self.lower_bound + self.range * raw
        gates = gates / gates.sum(dim=1, keepdim=True)
        return (gates[:, 0:1] * self.expr_proj(expr_feat) +
                gates[:, 1:2] * self.image_proj(image_feat), gates)
class DummyFusion(nn.Module):
    """单模态直通 (消融: expr_only / img_only)"""

    def __init__(self, mode='expr', output_dim=None):
        super().__init__()
        self.mode = mode

    def forward(self, expr_feat, image_feat, temperature=1.0):
        if self.mode == 'expr':
            dummy = torch.tensor([[1.0, 0.0]] * expr_feat.size(0), device=expr_feat.device)
            return expr_feat, dummy
        else:
            dummy = torch.tensor([[0.0, 1.0]] * image_feat.size(0), device=image_feat.device)
            return image_feat, dummy


class ConcatFusion(nn.Module):
    """简单 concat + 线性投影 (无门控, 消融对照: 证明 gated 的价值)."""

    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3, **kwargs):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(expr_dim + image_dim, output_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.LayerNorm(output_dim)
        )

    def forward(self, expr_feat, image_feat, temperature=1.0):
        fused = self.proj(torch.cat([expr_feat, image_feat], dim=1))
        # 固定 0.5 门控 (无学习), 供下游统一处理
        gates = torch.full((expr_feat.size(0), 2), 0.5, device=expr_feat.device)
        return fused, gates
