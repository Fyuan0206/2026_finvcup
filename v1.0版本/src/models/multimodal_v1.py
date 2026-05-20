"""
V1.0 模型：音频 + 文本双重改进
- 音频：双声道 Whisper + 显式韵律特征
- 文本：Qwen3-4B + 投影层
- 上下文：HybridContextEncoder（CNN + Transformer）
- 其余复用 Baseline
"""

from typing import Dict
import importlib.util

import torch
import torch.nn as nn

import sys
from pathlib import Path

_baseline_path = str(Path(__file__).resolve().parents[3] / "2026_finvcup_baseline-main")
if _baseline_path not in sys.path:
    sys.path.insert(0, _baseline_path)

# 动态加载 baseline 的 HandcraftedFeatures，避免 `src` 命名空间冲突
_baseline_models_path = Path(_baseline_path) / "src" / "models" / "multimodal_baseline.py"
_spec = importlib.util.spec_from_file_location("multimodal_baseline", _baseline_models_path)
_baseline_mod = importlib.util.module_from_spec(_spec)
sys.modules["multimodal_baseline"] = _baseline_mod
_spec.loader.exec_module(_baseline_mod)
HandcraftedFeatures = _baseline_mod.HandcraftedFeatures

from src.models.audio_v2 import EnhancedAudioEncoder
from src.models.text_encoder import TextEncoderV2
from src.models.context_transformer import HybridContextEncoder


class MultimodalTurnTakingModelV1(nn.Module):
    """
    V1.0 模型架构：
    - EnhancedAudioEncoder: 双声道 Whisper + 韵律特征
    - TextEncoderV2: Qwen3-4B + 投影
    - HybridContextEncoder: CNN（局部）+ Transformer（长程）
    - HandcraftedFeatures: 同 Baseline
    - MLP 融合头
    """

    def __init__(self, cfg: Dict):
        super().__init__()

        # 音频编码器（改进版）
        audio_cfg = cfg["audio_encoder"]
        self.audio_encoder = EnhancedAudioEncoder(
            model_name=audio_cfg.get("model_name", "openai/whisper-large-v3"),
            sample_rate=int(cfg["sample_rate"]),
            whisper_proj_dim=int(audio_cfg.get("proj_dim", 512)),
            prosody_out_dim=int(audio_cfg.get("prosody_dim", 128)),
            final_proj_dim=int(audio_cfg.get("final_proj_dim", 512)),
            freeze_whisper=bool(audio_cfg.get("freeze", True)),
            unfreeze_last_n=int(audio_cfg.get("unfreeze_last_n", 0)),
            tail_ratio=float(audio_cfg.get("tail_ratio", 0.2)),
            use_prosody=bool(audio_cfg.get("use_prosody", True)),
            use_dual_channel=bool(audio_cfg.get("use_dual_channel", True)),
        )

        # 文本编码器（V2：支持投影）
        self.text_encoder = TextEncoderV2(
            model_name=cfg["text_encoder"]["model_name"],
            freeze_backbone=bool(cfg["text_encoder"].get("freeze_backbone", True)),
            tail_ratio=float(cfg["text_encoder"].get("tail_ratio", 0.3)),
            proj_dim=cfg["text_encoder"].get("proj_dim", None),
        )

        # 上下文标签编码器（混合：CNN + Transformer）
        ctx_cfg = cfg["context_encoder"]
        self.context_encoder = HybridContextEncoder(
            vocab_size=ctx_cfg["vocab_size"],
            embed_dim=ctx_cfg.get("embed_dim", 16),
            channels=ctx_cfg.get("channels", [32, 64]),
            tail_k=int(ctx_cfg.get("tail_k", 50)),
            trans_d_model=ctx_cfg.get("trans_d_model", 128),
            trans_nhead=ctx_cfg.get("trans_nhead", 4),
            trans_num_layers=ctx_cfg.get("trans_num_layers", 2),
            trans_dim_feedforward=ctx_cfg.get("trans_dim_feedforward", 256),
            trans_dropout=ctx_cfg.get("trans_dropout", 0.1),
            max_len=int(cfg.get("context_chunks", 375)) + 50,
            fusion_proj_dim=ctx_cfg.get("fusion_proj_dim", None),
        )

        # 手工特征（同 Baseline）
        self.hand_features = HandcraftedFeatures(
            num_labels=ctx_cfg["vocab_size"],
            context_chunks=int(cfg["context_chunks"]),
        )

        # 融合头
        fusion_in = (
            self.audio_encoder.out_dim
            + self.text_encoder.out_dim
            + self.context_encoder.out_dim
            + self.hand_features.out_dim
        )
        h1, h2 = cfg["fusion_head"]["hidden_dims"]
        dropout = cfg["fusion_head"]["dropout"]
        num_targets = len(cfg.get("labels", {}).get("multi_targets", []))
        self.num_targets = num_targets if num_targets > 0 else 1
        self.head = nn.Sequential(
            nn.Linear(fusion_in, h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h2, self.num_targets),
        )

    def forward(
        self,
        waveform: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        context_labels: torch.Tensor,
    ) -> torch.Tensor:
        audio_feat = self.audio_encoder(waveform)
        text_feat = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        context_feat = self.context_encoder(context_labels)
        hand_feat = self.hand_features(context_labels)
        fusion = torch.cat([audio_feat, text_feat, context_feat, hand_feat], dim=-1)
        logits = self.head(fusion)
        if self.num_targets == 1:
            return logits.squeeze(-1)
        return logits
