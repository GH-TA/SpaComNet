"""
多模态融合模块: Gated, Concat, FiLM, BiFiLM, Hadamard, SoftmaxGated, Dummy
从 train_v4.py 提取整理。
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SoftmaxGatedFusion(nn.Module):
    """Softmax 门控融合 (无下界保护，消融用)"""
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3, expr_prior=0.65):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(expr_dim + image_dim, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, 2)
        )
        nn.init.zeros_(self.gate[-1].bias)
        self.expr_proj = nn.Linear(expr_dim, output_dim) if expr_dim != output_dim else nn.Identity()
        self.image_proj = nn.Linear(image_dim, output_dim) if image_dim != output_dim else nn.Identity()

    def forward(self, expr_feat, image_feat, temperature=1.0):
        logits = self.gate(torch.cat([expr_feat, image_feat], dim=1)) / temperature
        gates = F.softmax(logits, dim=1)
        return (gates[:, 0:1] * self.expr_proj(expr_feat) +
                gates[:, 1:2] * self.image_proj(image_feat), gates)


class GatedFusion(nn.Module):
    """门控融合 (带下界保护，防模态坍塌)"""
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3, expr_prior=0.65, lower_bound=0.3):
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

    def reset_weights(self, new_prior=None):
        if new_prior is None:
            new_prior = 0.65
        device = self.gate[-1].bias.device
        raw_expr = max(0.01, min(0.99, (new_prior - self.lower_bound) / self.range))
        raw_img = max(0.01, min(0.99, (1 - new_prior - self.lower_bound) / self.range))
        self.gate[-1].bias.data = torch.tensor([
            math.log(raw_expr / (1 - raw_expr)),
            math.log(raw_img / (1 - raw_img))
        ], dtype=torch.float32).to(device)


class ConcatFusion(nn.Module):
    """简单拼接融合"""
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(expr_dim + image_dim, output_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.LayerNorm(output_dim)
        )

    def forward(self, expr_feat, image_feat, temperature=1.0):
        fused = self.proj(torch.cat([expr_feat, image_feat], dim=1))
        dummy = torch.full((expr_feat.size(0), 2), 0.5, device=expr_feat.device)
        return fused, dummy


class FiLMFusion(nn.Module):
    """Feature-wise Linear Modulation: 表达调制图像"""
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3):
        super().__init__()
        self.gamma_gen = nn.Sequential(nn.Linear(expr_dim, image_dim), nn.LayerNorm(image_dim), nn.Sigmoid())
        self.beta_gen = nn.Sequential(nn.Linear(expr_dim, image_dim), nn.LayerNorm(image_dim))
        self.fusion_proj = nn.Sequential(
            nn.Linear(image_dim + expr_dim, output_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.LayerNorm(output_dim)
        )

    def forward(self, expr_feat, image_feat, temperature=1.0):
        gamma = self.gamma_gen(expr_feat)
        beta = self.beta_gen(expr_feat)
        modulated = gamma * image_feat + beta
        fused = self.fusion_proj(torch.cat([expr_feat, modulated], dim=1))
        expr_s = gamma.mean(dim=1, keepdim=True)
        return fused, torch.cat([expr_s, 1.0 - expr_s], dim=1)


class BiFiLMFusion(nn.Module):
    """双向 FiLM: 表达↔图像互相调制"""
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3):
        super().__init__()
        self.e2i_g = nn.Sequential(nn.Linear(expr_dim, image_dim), nn.LayerNorm(image_dim), nn.Sigmoid())
        self.e2i_b = nn.Sequential(nn.Linear(expr_dim, image_dim), nn.LayerNorm(image_dim))
        self.i2e_g = nn.Sequential(nn.Linear(image_dim, expr_dim), nn.LayerNorm(expr_dim), nn.Sigmoid())
        self.i2e_b = nn.Sequential(nn.Linear(image_dim, expr_dim), nn.LayerNorm(expr_dim))
        self.fusion_proj = nn.Sequential(
            nn.Linear(expr_dim + image_dim, output_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.LayerNorm(output_dim)
        )

    def forward(self, expr_feat, image_feat, temperature=1.0):
        me = self.i2e_g(image_feat) * expr_feat + self.i2e_b(image_feat)
        mi = self.e2i_g(expr_feat) * image_feat + self.e2i_b(expr_feat)
        fused = self.fusion_proj(torch.cat([me, mi], dim=1))
        img_d = self.i2e_g(image_feat).mean(dim=1, keepdim=True)
        return fused, torch.cat([1.0 - img_d, img_d], dim=1)


class HadamardFusion(nn.Module):
    """Hadamard 乘积融合 + 插值门"""
    def __init__(self, expr_dim, image_dim, output_dim, dropout=0.3):
        super().__init__()
        self.ep = nn.Linear(expr_dim, output_dim)
        self.ip = nn.Linear(image_dim, output_dim)
        self.inter = nn.Sequential(nn.Linear(output_dim * 2, output_dim), nn.Sigmoid())
        self.fusion = nn.Sequential(
            nn.Linear(output_dim, output_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.LayerNorm(output_dim)
        )

    def forward(self, expr_feat, image_feat, temperature=1.0):
        e, i = self.ep(expr_feat), self.ip(image_feat)
        h = e * i
        g = self.inter(torch.cat([e, i], dim=1))
        mixed = h + g * e + (1 - g) * i
        fused = self.fusion(mixed)
        expr_s = g.mean(dim=1, keepdim=True)
        return fused, torch.cat([expr_s, 1.0 - expr_s], dim=1)


class DummyFusion(nn.Module):
    """单模态直通 (消融: expr_only / img_only)"""
    def __init__(self, mode='expr', output_dim=None):
        super().__init__()
        self.mode = mode
        self.proj = nn.Identity()

    def forward(self, expr_feat, image_feat, temperature=1.0):
        if self.mode == 'expr':
            dummy = torch.tensor([[1.0, 0.0]] * expr_feat.size(0), device=expr_feat.device)
            return expr_feat, dummy
        else:
            dummy = torch.tensor([[0.0, 1.0]] * image_feat.size(0), device=image_feat.device)
            return image_feat, dummy
