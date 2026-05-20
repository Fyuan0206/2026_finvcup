"""
混合上下文编码器：CNN（局部）+ Transformer（长程依赖）
- CNN 分支：保留原始双分支（tail + full）的局部特征提取能力
- Transformer 分支：用自注意力捕捉全局时序依赖和事件间关系
- 可学习位置编码：替代固定 CNN，支持变长输入
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 可学习位置编码
# ---------------------------------------------------------------------------
class LearnablePositionalEncoding(nn.Module):
    """可学习的位置编码，支持变长序列。"""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        L = x.shape[1]
        positions = torch.arange(L, device=x.device).unsqueeze(0)  # [1, L]
        return x + self.pe(positions)


# ---------------------------------------------------------------------------
# Transformer 编码器层（简化版，无 dropout/norm 可配置）
# ---------------------------------------------------------------------------
class TransformerEncoderLayer(nn.Module):
    """标准 Transformer Encoder Layer。"""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 256,
                 dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = {"gelu": nn.GELU(), "relu": nn.ReLU()}[activation]

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention
        attn_out, _ = self.self_attn(
            src, src, src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )
        src = self.norm1(src + self.dropout(attn_out))

        # FFN
        ffn_out = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout(ffn_out))
        return src


# ---------------------------------------------------------------------------
# CNN 分支（保留 Baseline 的双分支结构）
# ---------------------------------------------------------------------------
class CNNContextBranch(nn.Module):
    """保留原始 ContextLabelEncoder 的 CNN 双分支。"""

    def __init__(self, vocab_size: int, embed_dim: int, channels: List[int], tail_k: int = 50):
        super().__init__()
        c1, c2 = channels
        self.tail_k = tail_k
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.tail_conv = nn.Sequential(
            nn.Conv1d(embed_dim, c1, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.tail_proj = nn.Linear(c2 * tail_k, c2)

        self.full_conv = nn.Sequential(
            nn.Conv1d(embed_dim, c1, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=5, padding=2),
            nn.GELU(),
        )
        # Full branch 用 attention pooling 替代 adaptive pool
        self.full_query = nn.Parameter(torch.randn(1, 1, c2) * 0.02)
        self.full_scale = c2 ** -0.5

        self.out_dim = c2 * 2

    def _attention_pool(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        scores = (self.full_query * x).sum(dim=-1) * self.full_scale  # [B, T]
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, T, 1]
        return (x * weights).sum(dim=1)  # [B, D]

    def forward(self, context_labels: torch.Tensor) -> torch.Tensor:
        x = self.embedding(context_labels).transpose(1, 2)  # [B, E, L]

        # Tail branch
        actual_tail_k = min(self.tail_k, x.shape[2])
        tail_x = x[:, :, -actual_tail_k:]  # [B, E, K']
        tail_feat = self.tail_conv(tail_x)  # [B, c2, K']
        if actual_tail_k < self.tail_k:
            # Pad to tail_k for linear
            pad = self.tail_k - actual_tail_k
            tail_feat = F.pad(tail_feat, (0, pad), value=0.0)
        tail_feat = self.tail_proj(tail_feat.flatten(1))  # [B, c2]

        # Full branch
        full_feat = self.full_conv(x)  # [B, c2, L]
        full_feat = self._attention_pool(full_feat.transpose(1, 2))  # [B, c2]

        return torch.cat([tail_feat, full_feat], dim=-1)  # [B, c2*2]


# ---------------------------------------------------------------------------
# Transformer 分支
# ---------------------------------------------------------------------------
class TransformerContextBranch(nn.Module):
    """Transformer 编码器分支，捕捉长程时序依赖。"""

    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 256,
                 dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = LearnablePositionalEncoding(d_model, max_len=max_len)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # 输出投影（可选，保持与 CNN 分支输出维度一致）
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.out_dim = d_model

    def forward(self, context_labels: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # context_labels: [B, L]
        x = self.embedding(context_labels)  # [B, L, D]
        x = self.pos_encoding(x)  # 加位置编码

        # Transformer layers
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=attention_mask)

        x = self.norm(x)

        # Global average pooling（考虑 mask）
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()  # [B, L, 1]
            x = x * mask_expanded
            pooled = x.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            pooled = x.mean(dim=1)  # [B, D]

        return self.out_proj(pooled)  # [B, D]


# ---------------------------------------------------------------------------
# 混合上下文编码器：CNN + Transformer
# ---------------------------------------------------------------------------
class HybridContextEncoder(nn.Module):
    """
    混合上下文编码器：
    - CNN 分支：局部模式 + tail 聚焦（保留原始能力）
    - Transformer 分支：长程依赖 + 全局上下文
    - 输出拼接后投影
    """

    def __init__(self, vocab_size: int, embed_dim: int = 16,
                 channels: List[int] = [32, 64], tail_k: int = 50,
                 trans_d_model: int = 128, trans_nhead: int = 4,
                 trans_num_layers: int = 2, trans_dim_feedforward: int = 256,
                 trans_dropout: float = 0.1, max_len: int = 512,
                 fusion_proj_dim: Optional[int] = None):
        super().__init__()
        self.cnn_branch = CNNContextBranch(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            channels=channels,
            tail_k=tail_k,
        )
        self.trans_branch = TransformerContextBranch(
            vocab_size=vocab_size,
            d_model=trans_d_model,
            nhead=trans_nhead,
            num_layers=trans_num_layers,
            dim_feedforward=trans_dim_feedforward,
            dropout=trans_dropout,
            max_len=max_len,
        )

        total_dim = self.cnn_branch.out_dim + self.trans_branch.out_dim

        if fusion_proj_dim is not None:
            self.fusion_proj = nn.Sequential(
                nn.Linear(total_dim, fusion_proj_dim),
                nn.LayerNorm(fusion_proj_dim),
                nn.GELU(),
            )
            self.out_dim = fusion_proj_dim
        else:
            self.fusion_proj = nn.Identity()
            self.out_dim = total_dim

    def forward(self, context_labels: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        cnn_feat = self.cnn_branch(context_labels)
        trans_feat = self.trans_branch(context_labels, attention_mask)
        fused = torch.cat([cnn_feat, trans_feat], dim=-1)
        return self.fusion_proj(fused)
