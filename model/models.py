import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import warnings

warnings.filterwarnings("ignore")


class ImageGCNEncoder(nn.Module):
    """图像特征GCN编码器（使用细胞空间邻接图）"""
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

class Linear_Encoder(nn.Module):
    """线性编码器（带残差连接）"""
    def __init__(self, input_size, hidden_size, latent_size):
        super(Linear_Encoder, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, latent_size)
        self.residual_proj = nn.Linear(input_size, hidden_size) if input_size != hidden_size else nn.Identity()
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

class Linear_Decoder(nn.Module):
    """线性解码器（带残差连接）"""
    def __init__(self, latent_size, hidden_size, output_size):
        super(Linear_Decoder, self).__init__()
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

class GatedFusion(nn.Module):
    """门控多模态融合：自动抑制低质量模态"""
    def __init__(self, latent_dim):
        super().__init__()
        # 门控网络：根据两个模态的特征计算融合权重
        self.gate = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.Sigmoid()  # 输出0-1的权重
        )
        # 投影回统一维度
        self.proj = nn.Linear(latent_dim * 2, latent_dim)
        
    def forward(self, expr_emb, image_emb):
        # expr_emb: [N, D], image_emb: [N, D]
        concat_feat = torch.cat([expr_emb, image_emb], dim=1)  # [N, 2D]
        
        # 计算门控权重：每个spot学习"信表达还是信图像"
        gate = self.gate(concat_feat)  # [N, D]，值域[0,1]
        
        # 加权融合：gate接近1时信表达，接近0时信图像
        fused = gate * expr_emb + (1 - gate) * image_emb  # [N, D]
        
        # 残差补充（防止信息丢失）
        fused = fused + 0.1 * self.proj(concat_feat)
        return fused    
    
    
class AttentionFusion(nn.Module):
    """注意力融合层（固定维度映射）"""
    def __init__(self, cell_dim, gene_num):
        super().__init__()
        self.attn_proj = nn.Linear(cell_dim, gene_num)  # 细胞特征→基因数维度
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.attn_proj.weight)
        nn.init.zeros_(self.attn_proj.bias)

    def forward(self, cell_feat, gene_embed, batch_size=20):
        """
        Args:
            cell_feat: [N, D_cell] 细胞融合特征（N=细胞数, D_cell=2*latent_size）
            gene_embed: [G, D_gene] 基因嵌入（G=基因数, D_gene=latent_size）
        Returns:
            [N, D_gene] 融合后的细胞特征
        """
        device = cell_feat.device
        N, D_cell = cell_feat.shape
        G, D_gene = gene_embed.shape

        # 计算注意力权重：细胞特征→基因数维度
        alpha = self.attn_proj(cell_feat)  # [N, G]
        alpha = F.softmax(alpha / np.sqrt(D_gene), dim=1)  # 归一化

        # 分批次计算（避免显存溢出）
        out = torch.zeros(N, D_gene, device=device)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            alpha_batch = alpha[start:end]  # [B, G]
            out[start:end] = torch.matmul(alpha_batch, gene_embed)  # [B, D_gene]

        # 全局基因残差
        global_gene_residual = torch.mean(gene_embed, dim=0, keepdim=True).expand(N, -1)
        out = out + 0.1 * global_gene_residual
        return torch.clamp(out, min=-10, max=10)

class GraphConvSparse(nn.Module):
    """稀疏图卷积层（核心修复：权重维度匹配特征维度）"""
    def __init__(self, input_dim, output_dim, activation=F.relu):
        super(GraphConvSparse, self).__init__()
        # 修复：权重维度 = 输入特征维度 × 输出维度
        self.weight = nn.Parameter(torch.randn(input_dim, output_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        self.activation = activation
        self.layer_norm = nn.LayerNorm(output_dim)
        # 修复：残差投影层适配特征维度
        self.residual_proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
        # 初始化残差投影层
        if isinstance(self.residual_proj, nn.Linear):
            nn.init.xavier_uniform_(self.residual_proj.weight)
            nn.init.zeros_(self.residual_proj.bias)

    def forward(self, inputs, adj):
        """
        Args:
            inputs: [N, D] 节点特征（N=节点数, D=特征维度）
            adj: [N, N] 邻接矩阵（稀疏/稠密）
        """
        # 残差连接：特征维度适配
        residual = self.residual_proj(inputs)  # [N, output_dim]
        
        # 图卷积计算：X @ W + b → 稀疏矩阵乘法
        x = torch.matmul(inputs, self.weight) + self.bias  # [N, output_dim]
        if adj.is_sparse:
            x = torch.sparse.mm(adj, x)  # [N, N] @ [N, output_dim] → [N, output_dim]
        else:
            x = torch.matmul(adj, x)
        
        # 残差 + 归一化
        x = self.layer_norm(x + residual)
        if self.activation:
            x = self.activation(x)
        return x

class VGAE(nn.Module):
    """变分图自编码器（适配GRN/细胞图，核心修复输入维度）"""
    def __init__(self, input_dim, hidden1_dim, hidden2_dim):
        super(VGAE, self).__init__()
        # 修复：输入维度=节点特征维度，而非节点数
        self.base_gcn = GraphConvSparse(input_dim, hidden1_dim)
        self.gcn_mean = GraphConvSparse(hidden1_dim, hidden2_dim, activation=None)
        self.gcn_logstddev = GraphConvSparse(hidden1_dim, hidden2_dim, activation=None)
        self.hidden2_dim = hidden2_dim

    def encoder(self, X, adj):
        """
        Args:
            X: [N, D] 节点特征（N=节点数, D=特征维度）
            adj: [N, N] 邻接矩阵（稀疏/稠密）
        Returns:
            sampled_z: [N, hidden2_dim] 采样的隐向量
        """
        hidden = self.base_gcn(X, adj)  # [N, hidden1_dim]
        self.mean = self.gcn_mean(hidden, adj)  # [N, hidden2_dim]
        self.logstd = self.gcn_logstddev(hidden, adj)  # [N, hidden2_dim]
        
        # 数值稳定
        self.mean = torch.clamp(self.mean, min=-10, max=10)
        self.logstd = torch.clamp(self.logstd, min=-10, max=10)
        
        # 重参数化
        gaussian_noise = torch.randn(X.size(0), self.hidden2_dim, device=X.device)
        gaussian_noise = torch.clamp(gaussian_noise, min=-3, max=3)
        sampled_z = gaussian_noise * torch.exp(self.logstd) + self.mean
        sampled_z = F.normalize(sampled_z, p=2, dim=1)  # L2归一化
        return sampled_z

    def forward(self, X, adj):
        Z = self.encoder(X, adj)
        A_pred = self.dot_product_decode(Z)
        return A_pred, self.mean, self.logstd

    @staticmethod
    def dot_product_decode(Z):
        """分块计算点积，避免显存溢出"""
        N = Z.shape[0]
        chunk_size = min(1024, N)  # 按显存调整
        A_pred = torch.zeros(N, N, device=Z.device, dtype=Z.dtype)
        
        for i in range(0, N, chunk_size):
            end_i = min(i + chunk_size, N)
            for j in range(0, N, chunk_size):
                end_j = min(j + chunk_size, N)
                A_pred[i:end_i, j:end_j] = torch.matmul(Z[i:end_i], Z[j:end_j].t())
        
        return torch.clamp(A_pred, min=-5, max=5)

class SpaComNet(nn.Module):
    """主模型：整合多模态特征的细胞通讯网络预测（核心修复）"""
    def __init__(self, Image_input_size, Expression_input_size, GRN_Input_size, hidden_size, latent_size):
        super(SpaComNet, self).__init__()
        # 1. 特征编码器
        self.Image_Encoder = Linear_Encoder(Image_input_size, hidden_size, latent_size)
        self.Expression_Encoder = Linear_Encoder(Expression_input_size, hidden_size, latent_size)
        
        # 2. GRN编码器（关键修复：输入维度=细胞数（基因特征维度），而非基因数）
        # GRN节点=基因（G个），每个基因的特征维度=细胞数（N）
        self.GRN_Encoder = VGAE(GRN_Input_size, hidden_size, latent_size)
        
        # 3. 注意力融合（细胞特征维度=2*latent_size，基因数=Expression_input_size）
        self.AttentionFusion = AttentionFusion(2*latent_size, Expression_input_size)
        
        # 4. 细胞图编码器（输入：融合后的细胞特征，维度=latent_size）
        self.Cell_Encoder = VGAE(latent_size, hidden_size, latent_size)
        
        # 5. 解码器
        self.linear_decoder = Linear_Decoder(latent_size, hidden_size, Expression_input_size)
        
        # 6. 全局残差投影
        self.global_residual_proj = nn.Linear(Expression_input_size, 2*latent_size)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.global_residual_proj.weight)
        nn.init.zeros_(self.global_residual_proj.bias)

    def forward(self, X, adj, image_feature, GRN):
        """
        Args:
            X: [N, G] 细胞×基因表达矩阵（N=细胞数, G=基因数）
            adj: [N, N] 细胞邻接矩阵（稀疏张量）
            image_feature: [N, I] 细胞图像特征（I=图像特征维度）
            GRN: [G, G] 基因调控网络邻接矩阵（稀疏张量）
        Returns:
            rec_adj: [N, N] 预测的细胞通讯矩阵
            count: [N, G] 重建的表达矩阵
            cell_mean/cell_std: 细胞VGAE的均值/方差
            Z: [N, latent_size] 细胞隐向量
        """
        # 维度校验（调试用）
        N, G = X.shape
        I = image_feature.shape[1]
        assert image_feature.shape[0] == N, "图像特征维度不匹配"
        assert GRN.shape[0] == GRN.shape[1] == G, "GRN矩阵维度不匹配"
        assert adj.shape[0] == adj.shape[1] == N, "细胞邻接矩阵维度不匹配"

        # 1. 图像+表达特征编码
        image_emb = self.Image_Encoder(image_feature)  # [N, latent_size]
        expr_emb = self.Expression_Encoder(X)          # [N, latent_size]
        
        # 2. 融合特征 + 全局残差
        fusion_emb = torch.cat([expr_emb, image_emb], dim=1)  # [N, 2*latent_size]
        global_residual = self.global_residual_proj(X)       # [N, 2*latent_size]
        fusion_emb = fusion_emb + 0.05 * global_residual     # 残差连接
        
        # 3. GRN编码（核心修复：输入=基因特征，维度匹配）
        # 基因特征：每个基因在所有细胞中的表达 [G, N]
        gene_feat = X.t()  # [G, N] → G个基因，每个基因的特征维度=N（细胞数）
        # GRN_Encoder输入维度=N，hidden_size=模型隐藏层维度
        _, gene_mean, gene_std = self.GRN_Encoder(gene_feat, GRN)  # gene_mean=[G, latent_size]
        
        # 4. 注意力融合（细胞特征 + 基因嵌入）
        cell_repr = self.AttentionFusion(fusion_emb, gene_mean)  # [N, latent_size]
        
        # 5. 重建表达矩阵
        count = self.linear_decoder(fusion_emb)  # [N, G]
        
        # 6. 细胞图编码（预测细胞通讯）
        _, cell_mean, cell_std = self.Cell_Encoder(cell_repr, adj)
        Z = F.normalize(cell_mean, p=2, dim=1)  # 隐向量归一化
        rec_adj = VGAE.dot_product_decode(Z)    # [N, N]
        
        return rec_adj, count, cell_mean, cell_std, Z