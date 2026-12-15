"""视觉编码器（SigLIP）与音频编码器（Whisper Encoder）统一封装。

设计要点：
1. 冻结策略（Freeze）：当 freeze=True 时，不仅关闭 requires_grad，还在 train() 中强制保持 eval() 状态，
   避免 Dropout 或统计量抖动破坏预训练表征。
2. Whisper 时长对齐切分：Whisper 原生按 30s（3000 Mel 帧 -> 经两层 stride-2 卷积下采样为 1500 帧，即 50 Hz）
   处理音频。本封装支持按真实音频时长 `valid_seconds` 精确截断有效音频 Token，
   避免把 90% 的静音 Padding 送进后续 Connector 和 LLM。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, WhisperModel


class VisionEncoderWrapper(nn.Module):
    """封装 SigLIP 视觉编码器，输出所有 Patch Token 序列 [B, N_v, D_v]。"""

    def __init__(self, model_name: str = "google/siglip-base-patch16-224", freeze: bool = True) -> None:
        super().__init__()
        self.model_name = model_name
        self.freeze = freeze

        full_model = AutoModel.from_pretrained(model_name)
        self.encoder = full_model.vision_model if hasattr(full_model, "vision_model") else full_model
        self.hidden_size: int = self.encoder.config.hidden_size

        if self.freeze:
            self._apply_freeze()

    def _apply_freeze(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def train(self, mode: bool = True) -> "VisionEncoderWrapper":
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: [B, C, H, W] 或 [B * T, C, H, W]
        Returns:
            patch_tokens: [B, N_v, D_v]
        """
        if self.freeze:
            with torch.no_grad():
                outputs = self.encoder(pixel_values=pixel_values)
        else:
            outputs = self.encoder(pixel_values=pixel_values)
        return outputs.last_hidden_state


class AudioEncoderWrapper(nn.Module):
    """封装 Whisper Audio Encoder，输出 50Hz 帧级音频表征 [B, N_a, D_a]。"""

    FRAMES_PER_SECOND: int = 50  # Whisper 经 conv1(stride=1) + conv2(stride=2) 后固定为 50 tokens/s

    def __init__(self, model_name: str = "openai/whisper-tiny", freeze: bool = True) -> None:
        super().__init__()
        self.model_name = model_name
        self.freeze = freeze

        whisper = WhisperModel.from_pretrained(model_name)
        self.encoder = whisper.encoder
        self.hidden_size: int = self.encoder.config.d_model

        if self.freeze:
            self._apply_freeze()

    def _apply_freeze(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def train(self, mode: bool = True) -> "AudioEncoderWrapper":
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def forward(
        self,
        input_features: torch.Tensor,
        valid_seconds: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_features: Whisper 标准 Log-Mel 频谱 [B, 80, 3000]（或 128 维 for large-v3）
            valid_seconds: 若提供，则只保留前 `int(valid_seconds * 50)` 个有效音频帧 Token，剔除尾部静音 Padding。
        Returns:
            audio_tokens: [B, N_a, D_a]
        """
        if self.freeze:
            with torch.no_grad():
                outputs = self.encoder(input_features=input_features)
        else:
            outputs = self.encoder(input_features=input_features)

        hidden = outputs.last_hidden_state  # [B, 1500, D_a]
        if valid_seconds is not None:
            valid_len = max(1, min(hidden.shape[1], int(round(valid_seconds * self.FRAMES_PER_SECOND))))
            hidden = hidden[:, :valid_len, :]
        return hidden
