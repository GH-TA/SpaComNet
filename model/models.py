"""
向后兼容: 旧代码 import from model.models 仍可用。
实际模型定义已迁移到 model/layers.py, model/fusion.py, model/spacomnet.py。
新代码请直接 import from model。
"""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# Re-export from new modules
from model.layers import (
    GraphConvSparse, GraphAttentionSparse, VGAE, Linear_Encoder, AttentionFusion
)
from model.fusion import GatedFusion
from model.spacomnet import SpaComNet


# ==================== 仅保留的独立类 ====================

class ImageGCNEncoder(nn.Module):
    """图像特征 GCN 编码器 (旧版，保留供参考)"""
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.gcn1 = GraphConvSparse(input_dim, hidden_dim)
        self.gcn2 = GraphConvSparse(hidden_dim, latent_dim, activation=None)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x, adj):
        h = self.gcn1(x, adj)
        h = F.relu(h)
        z = self.gcn2(h, adj)
        return self.norm(z)


class Linear_Decoder(nn.Module):
    """线性解码器 (带残差，旧版保留)"""
    def __init__(self, latent_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(2 * latent_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.residual_proj = nn.Linear(2 * latent_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        residual = self.residual_proj(x)
        x = F.relu(self.linear1(x))
        x = self.layer_norm(x + residual)
        x = self.linear2(x)
        return x
