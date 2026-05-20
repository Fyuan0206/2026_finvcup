import sys
from pathlib import Path

# 确保 baseline 在 path 中，以便子模块能导入 Baseline 的类
_baseline_path = str(Path(__file__).resolve().parents[3] / "2026_finvcup_baseline-main")
if _baseline_path not in sys.path:
    sys.path.insert(0, _baseline_path)

from .multimodal_v1 import MultimodalTurnTakingModelV1
from .audio_v2 import (
    DualChannelWhisperEncoder,
    MultiLayerWhisperEncoder,
    ProsodyFeatureEncoder,
    EnhancedAudioEncoder,
)
from .context_transformer import (
    HybridContextEncoder,
    CNNContextBranch,
    TransformerContextBranch,
    LearnablePositionalEncoding,
)

__all__ = [
    "MultimodalTurnTakingModelV1",
    "DualChannelWhisperEncoder",
    "MultiLayerWhisperEncoder",
    "ProsodyFeatureEncoder",
    "EnhancedAudioEncoder",
    "HybridContextEncoder",
    "CNNContextBranch",
    "TransformerContextBranch",
    "LearnablePositionalEncoding",
]
