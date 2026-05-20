"""
支持 proj_dim 的文本编码器，兼容大模型（hidden_size=2560 等）
"""

import sys
from pathlib import Path

_baseline_path = str(Path(__file__).resolve().parents[3] / "2026_finvcup_baseline-main")
_baseline_models_path = Path(_baseline_path) / "src" / "models" / "multimodal_baseline.py"
import importlib.util
_spec = importlib.util.spec_from_file_location("multimodal_baseline", _baseline_models_path)
_baseline_mod = importlib.util.module_from_spec(_spec)
sys.modules["multimodal_baseline"] = _baseline_mod
_spec.loader.exec_module(_baseline_mod)
AttentionPooling = _baseline_mod.AttentionPooling

import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoderV2(nn.Module):
    def __init__(self, model_name: str, freeze_backbone: bool = True,
                 tail_ratio: float = 0.3, proj_dim: int | None = None):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = int(self.backbone.config.hidden_size)
        self.tail_ratio = tail_ratio
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.attn_pool = AttentionPooling(hidden_size)

        if proj_dim is not None and proj_dim != hidden_size:
            self.proj = nn.Sequential(
                nn.Linear(hidden_size, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.GELU(),
            )
            self.out_dim = proj_dim
        else:
            self.proj = nn.Identity()
            self.out_dim = hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state  # [B, L, H]

        L = hidden.shape[1]
        tail_start = max(0, L - int(L * self.tail_ratio))
        tail_hidden = hidden[:, tail_start:, :]
        tail_mask = attention_mask[:, tail_start:].unsqueeze(-1).to(hidden.dtype)
        masked_hidden = tail_hidden * tail_mask
        pooled = self.attn_pool(masked_hidden)
        return self.proj(pooled)
