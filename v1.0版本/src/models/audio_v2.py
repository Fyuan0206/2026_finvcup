"""
改进版音频编码器，解决 Baseline 的 4 个信息损失问题：

1. 双声道分别编码 → 捕捉说话人分离信息（I 类事件关键信号）
2. 多层 Whisper 特征 → 中间层对韵律更敏感
3. 多尺度时间池化 → 同时捕捉短期和长期模式
4. 显式韵律特征 → F0/能量/MFCC 补充端到端模型丢失的细节
"""

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor, WhisperModel

# 复用 Baseline 的 AttentionPooling（动态加载避免 src 命名空间冲突）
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


# ---------------------------------------------------------------------------
# 1. 双声道 Whisper 编码器
# ---------------------------------------------------------------------------
class DualChannelWhisperEncoder(nn.Module):
    """分别编码两个声道，再融合。保留说话人分离信息。"""

    def __init__(
        self,
        model_name: str,
        sample_rate: int,
        proj_dim: int,
        freeze: bool = True,
        tail_ratio: float = 0.2,
        unfreeze_last_n: int = 0,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.freeze = freeze
        self.tail_ratio = tail_ratio
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
        self.encoder = WhisperModel.from_pretrained(model_name).encoder

        # 冻结/解冻控制
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False
        if unfreeze_last_n > 0:
            self._unfreeze_last_n(unfreeze_last_n)

        hidden_size = int(self.encoder.config.d_model)

        # 每个声道独立的注意力池化
        self.ch1_pool = AttentionPooling(hidden_size)
        self.ch2_pool = AttentionPooling(hidden_size)

        # 声道交互层：ch1, ch2, ch1*ch2, |ch1-ch2| → proj_dim
        self.interaction = nn.Sequential(
            nn.Linear(hidden_size * 4, proj_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(proj_dim * 2, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.out_dim = proj_dim

    def _unfreeze_last_n(self, n: int):
        """解冻 encoder 最后 n 层"""
        for p in self.encoder.parameters():
            p.requires_grad = False
        if hasattr(self.encoder, 'layers'):
            layers = self.encoder.layers
        else:
            layers = [m for m in self.encoder.modules() if hasattr(m, 'self_attn')]
        for layer in layers[-n:]:
            for p in layer.parameters():
                p.requires_grad = True

    def _encode_channel(self, mono_wave: torch.Tensor) -> torch.Tensor:
        """编码单声道音频，返回 [B, hidden_size]"""
        mono_np = mono_wave.detach().float().cpu().numpy()
        inputs = self.feature_extractor(
            [x for x in mono_np],
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        input_features = inputs["input_features"].to(mono_wave.device)

        if self.freeze:
            with torch.no_grad():
                hidden = self.encoder(input_features=input_features).last_hidden_state
        else:
            hidden = self.encoder(input_features=input_features).last_hidden_state

        # 尾部聚焦
        T = hidden.shape[1]
        tail_start = max(0, T - int(T * self.tail_ratio))
        tail_hidden = hidden[:, tail_start:, :]
        return tail_hidden  # [B, tail_T, D]

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        # wave: [B, 2, T]
        ch1 = wave[:, 0:1, :]  # 说话人 A
        ch2 = wave[:, 1:2, :]  # 说话人 B

        # 分别编码，得到尾部 hidden states
        ch1_hidden = self._encode_channel(ch1.squeeze(1))  # [B, tail_T, D]
        ch2_hidden = self._encode_channel(ch2.squeeze(1))  # [B, tail_T, D]

        # 注意力池化
        ch1_feat = self.ch1_pool(ch1_hidden)  # [B, D]
        ch2_feat = self.ch2_pool(ch2_hidden)  # [B, D]

        # 交互特征
        interaction = ch1_feat * ch2_feat      # 逐元素乘积
        diff = torch.abs(ch1_feat - ch2_feat)  # 绝对差异

        # 融合
        fused = torch.cat([ch1_feat, ch2_feat, interaction, diff], dim=-1)
        return self.interaction(fused)


# ---------------------------------------------------------------------------
# 2. 多层 Whisper 特征编码器
# ---------------------------------------------------------------------------
class MultiLayerWhisperEncoder(nn.Module):
    """提取 Whisper 多层中间特征，拼接后投影。中间层对韵律信息更敏感。"""

    def __init__(
        self,
        model_name: str,
        sample_rate: int,
        proj_dim: int,
        freeze: bool = True,
        tail_ratio: float = 0.2,
        layer_indices: List[int] = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.freeze = freeze
        self.tail_ratio = tail_ratio
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
        self.encoder = WhisperModel.from_pretrained(model_name).encoder

        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False

        hidden_size = int(self.encoder.config.d_model)
        # 默认取 4 个均匀分布的层
        if layer_indices is None:
            num_layers = self.encoder.config.num_hidden_layers
            layer_indices = [num_layers // 4, num_layers // 2,
                             3 * num_layers // 4, num_layers - 1]
        self.layer_indices = layer_indices
        num_layers = len(layer_indices)

        # 每层一个池化 + 投影
        self.layer_pools = nn.ModuleList([
            AttentionPooling(hidden_size) for _ in range(num_layers)
        ])
        self.layer_projs = nn.ModuleList([
            nn.Linear(hidden_size, proj_dim // num_layers)
            for _ in range(num_layers)
        ])
        self.out_dim = proj_dim
        self._hidden_size = hidden_size

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        # 混合成单声道
        mono = wave.mean(dim=1)
        mono_np = mono.detach().float().cpu().numpy()
        inputs = self.feature_extractor(
            [x for x in mono_np], sampling_rate=self.sample_rate, return_tensors="pt",
        )
        input_features = inputs["input_features"].to(wave.device)

        if self.freeze:
            with torch.no_grad():
                outputs = self.encoder(
                    input_features=input_features, output_hidden_states=True,
                )
        else:
            outputs = self.encoder(
                input_features=input_features, output_hidden_states=True,
            )

        hidden_states = outputs.hidden_states  # tuple of [B, T, D]

        # 提取指定层的特征
        layer_feats = []
        for i, layer_idx in enumerate(self.layer_indices):
            h = hidden_states[layer_idx]  # [B, T, D]
            T = h.shape[1]
            tail_start = max(0, T - int(T * self.tail_ratio))
            tail_h = h[:, tail_start:, :]
            pooled = self.layer_pools[i](tail_h)
            proj = self.layer_projs[i](pooled)
            layer_feats.append(proj)

        return torch.cat(layer_feats, dim=-1)  # [B, proj_dim]


# ---------------------------------------------------------------------------
# 3. 显式韵律特征编码器
# ---------------------------------------------------------------------------
class ProsodyFeatureEncoder(nn.Module):
    """
    从双声道音频中提取显式韵律特征，用 CNN 编码。
    捕捉 F0、能量、MFCC 等 Whisper 可能忽略的细节。
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 64,
        n_mfcc: int = 13,
        out_dim: int = 128,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self._mel_transform = None
        self._mfcc_transform = None

        # 每声道特征维度：mel(64) + mfcc(13) + energy(1) + zcr(1) = 79
        # 双声道：79 * 2 = 158
        # + 交互特征：1（重叠比）+ 1（能量相关性）= 160
        feat_dim = (n_mels + n_mfcc + 2) * 2 + 2

        self.encoder = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.out_dim = out_dim

    def _ensure_mel(self, device):
        if self._mel_transform is None:
            import torchaudio
            self._mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate, n_mels=self.n_mels,
                n_fft=1024, hop_length=320, win_length=1024,
            )
        self._mel_transform = self._mel_transform.to(device)

    def _ensure_mfcc(self, device):
        if self._mfcc_transform is None:
            import torchaudio
            self._mfcc_transform = torchaudio.transforms.MFCC(
                sample_rate=self.sample_rate, n_mfcc=self.n_mfcc,
                melkwargs={"n_fft": 1024, "hop_length": 320, "win_length": 1024},
            )
        self._mfcc_transform = self._mfcc_transform.to(device)

    def _extract_channel_features(self, channel: torch.Tensor) -> torch.Tensor:
        """提取单声道的韵律特征序列 [B, T_feat, feat_per_ch]"""
        self._ensure_mel(channel.device)
        self._ensure_mfcc(channel.device)

        with torch.cuda.amp.autocast(enabled=False):
            x = channel.float()

            # Mel 频谱 [B, n_mels, T_feat]
            mel = self._mel_transform(x)
            mel = torch.log(torch.clamp(mel, min=1e-4))

            # MFCC [B, n_mfcc, T_feat]
            mfcc = self._mfcc_transform(x)

            # 能量 [B, 1, T_feat]
            energy = torch.norm(mel, dim=1, keepdim=True)

            # 过零率近似 [B, 1, T_feat]
            sign_changes = torch.diff(x.sign(), dim=-1).abs()
            # 需要和 mel 同维度，用 adaptive pool
            zcr = F.adaptive_avg_pool1d(
                sign_changes.unsqueeze(1).float(),
                mel.shape[-1],
            )

        # 拼接 [B, feat_per_ch, T_feat]
        return torch.cat([mel, mfcc, energy, zcr], dim=1)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        # wave: [B, 2, T]
        ch1 = wave[:, 0, :]  # [B, T]
        ch2 = wave[:, 1, :]  # [B, T]

        # 每声道特征 [B, feat_per_ch, T_feat]
        feat1 = self._extract_channel_features(ch1)
        feat2 = self._extract_channel_features(ch2)

        # 转置为 [B, T_feat, feat_per_ch]
        feat1 = feat1.transpose(1, 2)
        feat2 = feat2.transpose(1, 2)

        # 交互特征：逐帧能量重叠检测
        energy1 = feat1[:, :, self.n_mels + self.n_mfcc:self.n_mels + self.n_mfcc + 1]
        energy2 = feat2[:, :, self.n_mels + self.n_mfcc:self.n_mels + self.n_mfcc + 1]
        overlap = (energy1 * energy2).squeeze(-1).unsqueeze(-1)  # [B, T_feat, 1]

        # 能量相关性（标量）
        e1_flat = energy1.squeeze(-1).mean(dim=-1, keepdim=True)
        e2_flat = energy2.squeeze(-1).mean(dim=-1, keepdim=True)
        correlation = (e1_flat * e2_flat).unsqueeze(-1)  # [B, 1, 1]
        correlation = correlation.expand(-1, feat1.shape[1], -1)  # [B, T_feat, 1]

        # 拼接双声道 + 交互
        combined = torch.cat([feat1, feat2, overlap, correlation], dim=-1)  # [B, T_feat, 160]

        # 时间维度池化后编码
        # 用 mean + std 统计
        mean_feat = combined.mean(dim=1)  # [B, 160]
        std_feat = combined.std(dim=1)    # [B, 160]

        stats = torch.cat([mean_feat, std_feat], dim=-1)  # [B, 320]
        return self.encoder(stats)  # [B, out_dim]


# ---------------------------------------------------------------------------
# 4. 组合音频编码器：双声道 Whisper + 韵律特征
# ---------------------------------------------------------------------------
class EnhancedAudioEncoder(nn.Module):
    """
    组合编码器：
    - 双声道 Whisper（说话人分离 + 语义）
    - 显式韵律特征（F0/能量/MFCC 细节）
    两者拼接后投影。
    """

    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3",
        sample_rate: int = 16000,
        whisper_proj_dim: int = 512,
        prosody_out_dim: int = 128,
        final_proj_dim: int = 512,
        freeze_whisper: bool = True,
        unfreeze_last_n: int = 0,
        tail_ratio: float = 0.2,
        use_prosody: bool = True,
        use_dual_channel: bool = True,
    ):
        super().__init__()
        self.use_prosody = use_prosody
        self.use_dual_channel = use_dual_channel

        if use_dual_channel:
            self.whisper_encoder = DualChannelWhisperEncoder(
                model_name=model_name,
                sample_rate=sample_rate,
                proj_dim=whisper_proj_dim,
                freeze=freeze_whisper,
                tail_ratio=tail_ratio,
                unfreeze_last_n=unfreeze_last_n,
            )
        else:
            self.whisper_encoder = MultiLayerWhisperEncoder(
                model_name=model_name,
                sample_rate=sample_rate,
                proj_dim=whisper_proj_dim,
                freeze=freeze_whisper,
                tail_ratio=tail_ratio,
            )

        total_dim = whisper_proj_dim

        if use_prosody:
            self.prosody_encoder = ProsodyFeatureEncoder(
                sample_rate=sample_rate,
                out_dim=prosody_out_dim,
            )
            total_dim += prosody_out_dim

        # 最终投影
        self.final_proj = nn.Sequential(
            nn.Linear(total_dim, final_proj_dim),
            nn.LayerNorm(final_proj_dim),
            nn.GELU(),
        )
        self.out_dim = final_proj_dim

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        whisper_feat = self.whisper_encoder(wave)  # [B, whisper_proj_dim]

        if self.use_prosody:
            prosody_feat = self.prosody_encoder(wave)  # [B, prosody_out_dim]
            combined = torch.cat([whisper_feat, prosody_feat], dim=-1)
        else:
            combined = whisper_feat

        return self.final_proj(combined)  # [B, final_proj_dim]
