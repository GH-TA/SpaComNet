"""
SpaComNet — 多模态空间转录组细胞通讯网络预测
整合 图像 + 表达 → 门控融合 → 图编码 → CCI 邻接矩阵
"""
import torch
from torch import nn
from torch.nn import functional as F

from model.layers import (
    Linear_Encoder, VGAE, AttentionFusion,
)
from model.fusion import GatedFusion, DummyFusion, ConcatFusion


class GeneMLPResLN(nn.Module):
    """逐基因 MLP + 残差 + LayerNorm (消融 grn_mlp_resln)

    逐层镜像 GraphConvSparse 在 adj=I 下的结构: 无邻接项, 但保留
    独立可学习的残差投影、LayerNorm(相加后)、ReLU(仅第一层后)、输出截断。
    """

    def __init__(self, n_in, hidden, n_out):
        super().__init__()
        self.w1 = nn.Linear(n_in, hidden)
        self.res1 = nn.Linear(n_in, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.w2 = nn.Linear(hidden, n_out)
        self.res2 = nn.Linear(hidden, n_out)
        self.ln2 = nn.LayerNorm(n_out)

    def forward(self, x):
        h = F.relu(self.ln1(self.w1(x) + self.res1(x)))
        z = self.ln2(self.w2(h) + self.res2(h))
        return torch.clamp(z, min=-10, max=10)


class SpaComNet(nn.Module):
    """SpaComNet: 多模态图神经网络细胞通讯预测模型

    ┌─────────────────────────────────────────────────────────┐
    │  编码: 图像 PCA + 表达 PCA → 门控融合                    │
    │       → AttentionFusion (GeneEmbed) → Cell_Encoder      │
    │  解码: decoder_type (默认 cos) → rec_adj [N,N]          │
    └─────────────────────────────────────────────────────────┘
    """

    def __init__(self, Image_input_size, Expression_input_size, GRN_Input_size,
                 hidden_size, latent_size, use_gat=False, dropout=0.3,
                 expr_prior=0.65, ablation_fusion='gated', ablation_lower=0.1,
                 skip_mlp_encoders=False,
                 use_coexpr_grn=False, n_genes_grn=0,
                 decoder_type='cos', gcn_layers=2,
                 no_gene_reduce=False, grn_mlp=False,
                 grn_mlp_resln=False, grn_linear=False, gene_mlp_dims=None,
                 encoder_layers=3, noise_scale=0.1, recon_output_size=None, decoder_norm='none'):
        super().__init__()

        # ── 基础 flags ──
        self.ablation_fusion = ablation_fusion
        self.use_coexpr_grn = use_coexpr_grn
        self.latent_size = latent_size

        # ── 编码器 ──
        if skip_mlp_encoders:
            self.Image_Encoder = nn.Identity()
            self.Expression_Encoder = nn.Identity()
        else:
            # encoder_layers=2 → v0 结构 (2 层, 无 BN, 复刻最初模型); =3 → 默认 3 层+BN
            _v0 = (encoder_layers == 2)
            self.Image_Encoder = Linear_Encoder(Image_input_size, hidden_size, latent_size, dropout, v0=_v0)
            self.Expression_Encoder = Linear_Encoder(Expression_input_size, hidden_size, latent_size,
                                                     dropout, v0=_v0)

        # GRN Encoder: VGAE on gene-gene co-expression graph
        # gene_feat = X.t() → [G, N] (G genes as nodes, N spots as feature dim)
        # Without coexpr GRN: G=256 PCA genes, adj=eye(256), input_dim=N
        # With coexpr GRN: G=n_genes_grn raw/HVG genes, adj=coexpr [G,G], input_dim=N
        # ★ img_only (彻底去表达) 走 fusion_proj 直连
        #   → 仅该模式创建 (保持标准配置的 RNG 初始化流不变, 与历史结果可比)
        self.GRN_Encoder = VGAE(GRN_Input_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout,
                                noise_scale=noise_scale)
        # ★ 消融 grn_mlp: 基因嵌入来源从 VGAE(on GRAN 图) 换成逐基因 MLP (2 层: N→hidden→latent, 1 个 ReLU 隐藏层),
        #   无基因间交互、无变分噪声。gene_reduce 与 AttentionFusion 下游不变。
        #   (注意: gene_mlp 必须加入优化器, 见 train.py opt_params)
        if gene_mlp_dims:
            # ★ 自定义逐基因编码器维度 (逗号分隔): 多值=MLP(层间 ReLU), 单值=纯线性。
            #   输入固定 N(细胞数); 末维≠latent_size 时自动补 Linear→latent_size
            #   (Cell_Encoder 输入固定为 latent_size)。
            layers = []
            prev = GRN_Input_size
            for d in gene_mlp_dims[:-1]:
                layers += [nn.Linear(prev, d), nn.ReLU()]
                prev = d
            layers.append(nn.Linear(prev, gene_mlp_dims[-1]))
            if gene_mlp_dims[-1] != latent_size:
                layers.append(nn.Linear(gene_mlp_dims[-1], latent_size))
            self.gene_mlp = nn.Sequential(*layers)
        elif grn_mlp:
            self.gene_mlp = nn.Sequential(
                nn.Linear(GRN_Input_size, hidden_size), nn.ReLU(),
                nn.Linear(hidden_size, latent_size),
            )
        else:
            self.gene_mlp = None
        # ★ 消融 grn_linear: 逐基因线性投影 (N→latent, 无隐藏层无激活),
        #   比 grn_mlp 更弱的替换 (简单线性投影替代 GRN 图结构编码器)。
        if grn_linear:
            self.gene_linear = nn.Linear(GRN_Input_size, latent_size)
        else:
            self.gene_linear = None
        # ★ 消融 grn_mlp_resln: MLP + 残差 + LayerNorm, 逐层精确镜像 GraphConvSparse 在
        #   adj=I 下的结构 (residual_proj 为独立可学习 Linear, LN 在相加后, ReLU 仅第一层后)。
        #   用于归因: GCN 栈 vs 纯 MLP 的差距是否来自残差+LN。
        if grn_mlp_resln:
            self.gene_mlp_resln = GeneMLPResLN(GRN_Input_size, hidden_size, latent_size)
        else:
            self.gene_mlp_resln = None
        if ablation_fusion == 'img_only':
            self.fusion_proj = nn.Linear(2 * latent_size, latent_size)
        else:
            self.fusion_proj = None

        # ── AttentionFusion: gene_num = compact gene set for attention ──
        # ★ 固定 = latent_size (256), 独立于 Expression_input_size。
        #   标准配置 Expression_input_size=256=latent_size 不变; --no_pca (表达输入=33538) 时
        #   基因注意力仍是 256 个 compact 基因槽 (gene_reduce 5000→256), 不随表达输入维膨胀。
        if use_coexpr_grn and n_genes_grn > 0:
            self._gene_num = n_genes_grn
            if no_gene_reduce:
                # 消融: 跳过 gene_reduce 压缩, n_genes_grn 个基因槽直进注意力
                # (attn_proj 2L→n_genes_grn, softmax 在 5000 槽上)
                self.gene_reduce = None
                gene_num = n_genes_grn
            else:
                # Reduce coexpr GRN output from G_grn genes → latent_size for compact attention
                self.gene_reduce = nn.Sequential(
                    nn.Linear(n_genes_grn, 512), nn.ReLU(), nn.Dropout(dropout),
                    nn.Linear(512, latent_size),
                )
                gene_num = latent_size
        else:
            # 无 coexpr GRN: gene_feat = X.t() → 基因节点数 = 表达输入维 (PCA 维)
            self._gene_num = Expression_input_size
            self.gene_reduce = None
            gene_num = Expression_input_size

        # ── Fusion ──
        if ablation_fusion in ('gated', 'concat'):
            if ablation_fusion == 'concat':
                self.Fusion = ConcatFusion(
                    latent_size, latent_size, 2 * latent_size, dropout)
            else:
                self.Fusion = GatedFusion(
                    latent_size, latent_size, 2 * latent_size, dropout,
                    expr_prior, ablation_lower)
        elif ablation_fusion in ('expr_only', 'img_only', 'img_only_fusion'):
            self.Fusion = DummyFusion(mode=ablation_fusion)
        else:
            raise ValueError(f"不支持的融合模式: {ablation_fusion}")

        # ── Attention + Cell Encoder ──
        self.AttentionFusion = AttentionFusion(2 * latent_size, gene_num, dropout)
        self.Cell_Encoder = VGAE(latent_size, hidden_size, latent_size, use_gat=use_gat, dropout=dropout,
                                 gcn_layers=gcn_layers, noise_scale=noise_scale)

        # ── 表达重建解码器 ──
        # recon_output_size: 表达重建目标维 (默认 None = Expression_input_size = PCA 维)
        #   --expr_recon_target log_hvg 时 = n_genes_grn (5000), 重建归一化 log 表达
        _recon_out = recon_output_size if recon_output_size is not None else Expression_input_size
        self.linear_decoder = nn.Sequential(
            nn.Linear(2 * latent_size, hidden_size), nn.ReLU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, _recon_out)
        )
        self.global_residual_proj = nn.Linear(Expression_input_size, 2 * latent_size)
        nn.init.xavier_uniform_(self.global_residual_proj.weight)

        # ── Pure Transformer 已移除 (旧任务远距离方案, 2026-09 清理) ──

        # ── 解码器参数 ──
        self.decoder_type = decoder_type  # '3c' | 'dot' | 'cos' | 'cos_prod' | 'cos_sum' | 'vgae'
        self.decoder_norm = decoder_norm  # 'none' | 'sum' | 'prod' (实验: 加回范数项保留长度/度)
        self.w_cosine = nn.Parameter(torch.tensor(1.0))
        self.w_norm_sum = nn.Parameter(torch.tensor(0.1))
        self.w_norm_prod = nn.Parameter(torch.tensor(0.01))
        self.log_decoder_scale = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, X, adj, image_feature, GRN, training=True, gate_temp=1.0,
                X_raw=None):
        """编码器前向传播。

        Args:
            X:              [N, G_pca] PCA 降维后的表达 (256 维)
            adj:            消息传递图 [N, N]
            image_feature:  [N, I] PCA 降维后的图像 (256 维)
            GRN:            基因调控网络邻接 (GRAN 生物边或 eye)
            X_raw:          [N, G_orig] 原始表达 (用于 coexpr GRN)

        Returns:
            rec_adj:          [N,N] 重建 CCI 邻接矩阵
            count:            表达重建
            cell_mean:        细胞嵌入
            cell_std:         VGAE std
            Z:                归一化嵌入
            fusion_gates:     [N, 2 or 3] 门控系数
        """
        N, G = X.shape
        if training:
            mask = torch.empty_like(X).bernoulli_(0.9) / 0.9
            X = X * mask

        # ── 编码 ──
        image_emb = self.Image_Encoder(image_feature)
        expr_emb = self.Expression_Encoder(X)

        # ── Fusion ──
        if self.ablation_fusion == 'expr_only':
            fusion_emb = torch.cat([expr_emb, expr_emb], dim=1)
            fusion_gates = torch.tensor([[1.0, 0.0]] * N, device=expr_emb.device)
        elif self.ablation_fusion in ('img_only', 'img_only_fusion'):
            fusion_emb = torch.cat([image_emb, image_emb], dim=1)
            fusion_gates = torch.tensor([[0.0, 1.0]] * N, device=image_emb.device)
        else:
            fusion_emb, fusion_gates = self.Fusion(expr_emb, image_emb, temperature=gate_temp)

        # img_only (彻底版): 表达残差也跳过; img_only_fusion/expr_only: 残差照常 (X = 表达 PCA)
        # ★ global_residual_scale 历史恒为 0.0 (train.py 从未传参) — 模块保留为 0 乘,
        #   因为 global_residual_proj 的初始化消耗 RNG 流, 删除会移动后续模块的初始化种子
        if self.ablation_fusion != 'img_only':
            fusion_emb = fusion_emb + 0.0 * self.global_residual_proj(X)

        # ── GRN Encoder + AttentionFusion ──
        # With coexpr GRN: use raw gene expression as gene_feat [G_raw, N]
        # → VGAE aggregates over coexpression neighbors → gene_mean [G_raw, latent]
        # → gene_reduce compresses G_raw→256 (if active) → AttentionFusion cell attends
        # ★ img_only (彻底版): GRN 基因图分支吃表达矩阵, 去表达后跳过 (走 fusion_proj 直连)
        self.gene_A_pred_out = None  # 基因分支 VGAE 自带解码器 A_pred [G,G], 默认不存
        self.gene_logstd_out = None  # 基因分支 VGAE 的 logstd [G,D], 供 gene KL 用 (仅 VGAE 路径非空)
        self.attn_alpha_out = None  # ★ hook: spot→gene 注意力权重 (供下游基因归因, 仅非 img_only 路径非空)
        if self.ablation_fusion == 'img_only':
            gene_feat = None
            cell_repr = self.fusion_proj(fusion_emb)
        else:
            if self.use_coexpr_grn and X_raw is not None:
                gene_feat = X_raw.t()  # [G_raw, N]
            else:
                gene_feat = X.t()  # [G_pca, N]
            if self.gene_mlp_resln is not None:
                # 消融: MLP+残差+LN 替代 VGAE (镜像 adj=I 的 GCN 结构, 无边)
                gene_mean = self.gene_mlp_resln(gene_feat)
            elif self.gene_mlp is not None:
                # 消融: 逐基因 MLP 替代 VGAE (无基因间聚合、无变分噪声)
                gene_mean = self.gene_mlp(gene_feat)
            elif self.gene_linear is not None:
                # 消融: 逐基因线性投影替代 VGAE (无隐藏层无激活)
                gene_mean = self.gene_linear(gene_feat)
            else:
                gene_A_pred, gene_mean, gene_logstd = self.GRN_Encoder(gene_feat, GRN)
                self.gene_A_pred_out = gene_A_pred  # 基因-基因重建 (供 gene_recon loss 用)
                self.gene_logstd_out = gene_logstd  # 基因分支 logstd (供 gene KL 用)
            # ★ gene_mean 保存 hook (生物学验证: 每基因一个嵌入, gene_reduce 之前截获)
            self.gene_mean_out = gene_mean.clone()
            # Reduce gene dimension for compact attention (if coexpr GRN active)
            if self.gene_reduce is not None:
                # gene_mean [G_grn, latent_size] → reduce over gene dim → [256, latent_size]
                gene_mean = self.gene_reduce(gene_mean.t())  # [latent_size, G_grn] → [latent_size, 256]
            cell_repr = self.AttentionFusion(fusion_emb, gene_mean)
            self.attn_alpha_out = self.AttentionFusion.alpha_out.detach().clone()
        count = self.linear_decoder(fusion_emb)
        self.count_out = count.detach().clone()  # ★ hook: 预测表达 (供下游逐基因表达分析)

        # ── Cell Encoder ──
        cell_A_pred, cell_mean, cell_std = self.Cell_Encoder(cell_repr, adj)

        # ── 解码器 ──
        # 无向解码器 (decoder_type 可切换)
        def decode_fn(Z_input):
            scale = torch.exp(self.log_decoder_scale)
            Z_n = F.normalize(Z_input, p=2, dim=1)
            cos_s = torch.matmul(Z_n, Z_n.t())
            dt = self.decoder_type
            if dt == 'dot':  # 内积 (方向×范数天然组合)
                return torch.matmul(Z_input, Z_input.t()) * scale
            if dt == 'cos':  # 纯 cosine (只方向)
                return cos_s * scale
            sn = torch.norm(Z_input, p=2, dim=1, keepdim=True)
            rn = sn.t()
            mx = sn.max().clamp(min=1e-8)
            sum_n = (sn + rn) / mx
            prod_n = torch.matmul(sn, rn) / mx**2
            if dt == 'cos_prod':  # cos + 范数积 (≈内积, 去冗余 sum)
                return (self.w_cosine * cos_s + self.w_norm_prod * prod_n) * scale
            if dt == 'cos_sum':  # cos + 范数和 (去 prod)
                return (self.w_cosine * cos_s + self.w_norm_sum * sum_n) * scale
            # 默认 3c: cos + sum + prod
            return (self.w_cosine * cos_s +
                    self.w_norm_sum * sum_n +
                    self.w_norm_prod * prod_n) * scale

        Z = F.normalize(cell_mean, p=2, dim=1)
        if self.decoder_type == 'vgae':
            rec_adj = cell_A_pred  # VGAE 自带解码器: F.normalize(sampled_z) @ ...t()
        else:
            rec_adj = decode_fn(cell_mean)

        # ★ 实验: 加回范数项 (保留长度/节点度信息, --decoder_norm sum/prod)
        if self.decoder_norm != 'none':
            sn = torch.norm(cell_mean, p=2, dim=1, keepdim=True)
            mx = sn.max().clamp(min=1e-8)
            if self.decoder_norm == 'sum':
                rec_adj = rec_adj + self.w_norm_sum * ((sn + sn.t()) / mx)
            elif self.decoder_norm == 'prod':
                rec_adj = rec_adj + self.w_norm_prod * (torch.matmul(sn, sn.t()) / (mx ** 2))

        return rec_adj, count, cell_mean, cell_std, Z, fusion_gates
