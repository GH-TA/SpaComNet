"""
SpaComNet 主模型: 多模态空间转录组细胞通讯网络预测
整合 图像 + 表达 + GRN → 门控融合 → 注意力 → 细胞图编码 → 通讯邻接矩阵
支持有向模式 (send/recv 双嵌入 + bilinear 解码器)
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model.layers import Linear_Encoder, VGAE, AttentionFusion
from model.fusion import (
    GatedFusion, SoftmaxGatedFusion, ConcatFusion,
    FiLMFusion, BiFiLMFusion, HadamardFusion, DummyFusion
)


class SpaComNet(nn.Module):
    """SpaComNet: 多模态图神经网络细胞通讯预测模型

    架构流程:
      图像特征 → Image_Encoder ↘
      表达矩阵 → Expression_Encoder → GatedFusion → AttentionFusion → Cell_Encoder → 邻接矩阵
      GRN → GRN_Encoder → gene_mean ↗

    有向模式: send/recv 双嵌入 + bilinear W 学习 L-R 维度配对
    """

    def __init__(self, Image_input_size, Expression_input_size, GRN_Input_size,
                 hidden_size, latent_size, use_gat=False, dropout=0.3,
                 fusion_mode='gated', expr_prior=0.65, ablation_fusion='gated',
                 ablation_lower=0.3, directed=False):
        super().__init__()
        self.Image_Encoder = Linear_Encoder(Image_input_size, hidden_size, latent_size, dropout)
        self.Expression_Encoder = Linear_Encoder(Expression_input_size, hidden_size, latent_size, dropout)
        self.GRN_Encoder = VGAE(GRN_Input_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout)
        self.ablation_fusion = ablation_fusion
        self.directed = directed

        # --- 融合模块选择 ---
        if ablation_fusion == 'gated':
            if ablation_lower <= 0.0:
                self.Fusion = SoftmaxGatedFusion(latent_size, latent_size, 2 * latent_size, dropout, expr_prior)
            else:
                self.Fusion = GatedFusion(latent_size, latent_size, 2 * latent_size, dropout, expr_prior, ablation_lower)
        elif ablation_fusion == 'concat':
            self.Fusion = ConcatFusion(latent_size, latent_size, 2 * latent_size, dropout)
        elif ablation_fusion == 'film':
            self.Fusion = FiLMFusion(latent_size, latent_size, 2 * latent_size, dropout)
        elif ablation_fusion == 'bifilm':
            self.Fusion = BiFiLMFusion(latent_size, latent_size, 2 * latent_size, dropout)
        elif ablation_fusion == 'hadamard':
            self.Fusion = HadamardFusion(latent_size, latent_size, 2 * latent_size, dropout)
        elif ablation_fusion in ['expr_only', 'img_only']:
            self.Fusion = DummyFusion(mode=ablation_fusion)
        else:
            raise ValueError(f"不支持的消融融合模式: {ablation_fusion}")

        self.AttentionFusion = AttentionFusion(2 * latent_size, Expression_input_size, dropout)
        self.Cell_Encoder = VGAE(latent_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout)

        self.linear_decoder = nn.Sequential(
            nn.Linear(2 * latent_size, hidden_size), nn.ReLU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, Expression_input_size)
        )
        self.global_residual_proj = nn.Linear(Expression_input_size, 2 * latent_size)
        nn.init.xavier_uniform_(self.global_residual_proj.weight)

        # --- 有向解码器 ---
        if directed:
            self.send_proj = nn.Sequential(
                nn.Linear(latent_size, latent_size), nn.LayerNorm(latent_size),
                nn.ReLU(),
                nn.Linear(latent_size, latent_size), nn.LayerNorm(latent_size),
            )
            self.recv_proj = nn.Sequential(
                nn.Linear(latent_size, latent_size), nn.LayerNorm(latent_size),
                nn.ReLU(),
                nn.Linear(latent_size, latent_size), nn.LayerNorm(latent_size),
            )
            self.bilinear_W = nn.Parameter(
                torch.eye(latent_size) + torch.randn(latent_size, latent_size) * 0.01
            )
            self.log_temperature = nn.Parameter(torch.tensor(np.log(0.1)))
            for module in [self.send_proj, self.recv_proj]:
                for p in module.parameters():
                    if p.dim() >= 2:
                        nn.init.xavier_uniform_(p)
        else:
            self.send_proj = None
            self.recv_proj = None
            self.bilinear_W = None
            self.log_temperature = None

    def reset_fusion_weights(self, new_prior=None):
        if hasattr(self.Fusion, 'reset_weights'):
            self.Fusion.reset_weights(new_prior)

    def forward(self, X, adj, image_feature, GRN, training=True, gate_temp=1.0):
        N, G = X.shape
        if training:
            mask = torch.empty_like(X).bernoulli_(0.9) / 0.9
            X = X * mask

        image_emb = self.Image_Encoder(image_feature)
        expr_emb = self.Expression_Encoder(X)

        if self.ablation_fusion == 'expr_only':
            fusion_emb = torch.cat([expr_emb, expr_emb], dim=1)
            fusion_gates = torch.tensor([[1.0, 0.0]] * N, device=expr_emb.device)
        elif self.ablation_fusion == 'img_only':
            fusion_emb = torch.cat([image_emb, image_emb], dim=1)
            fusion_gates = torch.tensor([[0.0, 1.0]] * N, device=image_emb.device)
        else:
            fusion_emb, fusion_gates = self.Fusion(expr_emb, image_emb, temperature=gate_temp)

        global_res = self.global_residual_proj(X)
        fusion_emb = fusion_emb + 0.05 * global_res

        gene_feat = X.t()
        _, gene_mean, _ = self.GRN_Encoder(gene_feat, GRN)
        cell_repr = self.AttentionFusion(fusion_emb, gene_mean)
        count = self.linear_decoder(fusion_emb)
        _, cell_mean, cell_std = self.Cell_Encoder(cell_repr, adj)

        if self.directed and self.send_proj is not None:
            Z_send = self.send_proj(cell_mean)
            Z_recv = self.recv_proj(cell_mean)
            Z_send = F.normalize(Z_send, p=2, dim=1)
            Z_recv = F.normalize(Z_recv, p=2, dim=1)
            temperature = torch.exp(self.log_temperature).clamp(min=0.01, max=1.0)
            Z = cell_mean
            Z_send_transformed = torch.matmul(Z_send, self.bilinear_W)
            rec_adj = torch.matmul(Z_send_transformed, Z_recv.t()) / temperature
        else:
            Z = F.normalize(cell_mean, p=2, dim=1)
            rec_adj = torch.matmul(Z, Z.t())

        return rec_adj, count, cell_mean, cell_std, Z, fusion_gates
