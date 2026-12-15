"""帧级音视频时间交错与轻量级 TMRoPE（Time-Aligned Multimodal RoPE）实现。

复现并改进 Qwen2.5-Omni 核心时间对齐思想：
- 将每秒的视频帧 Token 与对应秒数的音频切片 Token 在时间轴上交错排列：[V_t0, A_t0, V_t1, A_t1, ...]。
- 对同一时间片 t 内的视觉与音频 Token 施加相同时间戳的旋转位置编码（TMRoPE），
  使 LLM 在注意力点积中天然感知“第 t 秒的画面与第 t 秒的声音是同步发生的”。
- 内置 `use_time_interleave` 和 `use_tmrope` 两个消融开关，用于定量对比“拼接 vs 交错”与“有/无 TMRoPE”。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class TemporalAligner(nn.Module):
    """时间对齐流程对象：模态类型标识 -> 时间交错/拼接 -> 轻量级 TMRoPE 位置编码。"""

    def __init__(
        self,
        llm_dim: int,
        use_time_interleave: bool = True,
        use_tmrope: bool = True,
        max_seconds: int = 128,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.llm_dim = llm_dim
        self.use_time_interleave = use_time_interleave
        self.use_tmrope = use_tmrope
        self.max_seconds = max_seconds

        # 模态类型嵌入：0 = Vision, 1 = Audio，帮助 LLM 区分交错序列中的视觉与音频 Token
        self.modality_embed = nn.Embedding(2, llm_dim)
        nn.init.normal_(self.modality_embed.weight, std=0.02)

        # 预计算时间轴 RoPE 的频率表（沿隐藏维度成对旋转）
        assert llm_dim % 2 == 0, f"llm_dim must be even for TMRoPE, got {llm_dim}"
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, llm_dim, 2).float() / llm_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def apply_temporal_rope(self, tokens: torch.Tensor, time_ids: torch.Tensor) -> torch.Tensor:
        """Step 2: 按时间戳 time_ids 对多模态 Token 施加时间轴旋转位置编码（TMRoPE）。

        Args:
            tokens:   [B, L, D]
            time_ids: [B, L] 每个 Token 所属的整数秒索引（同秒的 V 与 A 共享相同 time_id）
        Returns:
            rotated:  [B, L, D]
        """
        # 内部转 FP32 计算三角函数旋转，避免 BF16 下相位精度漂移
        freqs = torch.einsum("bl,d->bld", time_ids.float(), self.inv_freq)  # [B, L, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [B, L, D]
        cos = emb.cos()
        sin = emb.sin()

        x = tokens.float()
        half = x.shape[-1] // 2
        x_rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        out = x * cos + x_rot * sin
        return out.type_as(tokens)

    def interleave_or_concat(
        self,
        vision_tokens: Optional[torch.Tensor] = None,
        audio_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Step 1: 注入模态嵌入，并按配置执行「帧级时间交错」或「传统模态拼接」。

        Args:
            vision_tokens: [B, T, M_v, D] 或 None
            audio_tokens:  [B, T, M_a, D] 或 None
        Returns:
            seq_tokens: [B, L_mm, D]
            time_ids:   [B, L_mm]
        """
        if vision_tokens is None and audio_tokens is None:
            raise ValueError("At least one of vision_tokens or audio_tokens must be provided.")

        # 注入模态类型嵌入（0=Vision, 1=Audio）
        if vision_tokens is not None:
            v_type = self.modality_embed.weight[0].view(1, 1, 1, -1).to(vision_tokens.dtype)
            vision_tokens = vision_tokens + v_type
        if audio_tokens is not None:
            a_type = self.modality_embed.weight[1].view(1, 1, 1, -1).to(audio_tokens.dtype)
            audio_tokens = audio_tokens + a_type

        # 情况 1：纯视觉输入（图文样本或无声视频）
        if audio_tokens is None:
            bsz, num_t, m_v, dim = vision_tokens.shape
            seq_tokens = vision_tokens.reshape(bsz, num_t * m_v, dim)
            t_idx = torch.arange(num_t, device=vision_tokens.device).repeat_interleave(m_v)
            time_ids = t_idx.unsqueeze(0).expand(bsz, -1)
            return seq_tokens, time_ids

        # 情况 2：纯音频输入（音文样本）
        if vision_tokens is None:
            bsz, num_t, m_a, dim = audio_tokens.shape
            seq_tokens = audio_tokens.reshape(bsz, num_t * m_a, dim)
            t_idx = torch.arange(num_t, device=audio_tokens.device).repeat_interleave(m_a)
            time_ids = t_idx.unsqueeze(0).expand(bsz, -1)
            return seq_tokens, time_ids

        # 情况 3：音视频双模态输入（确保时间片数 T 对齐）
        bsz, t_v, m_v, dim = vision_tokens.shape
        _, t_a, m_a, _ = audio_tokens.shape
        num_t = min(t_v, t_a)
        vision_tokens = vision_tokens[:, :num_t]
        audio_tokens = audio_tokens[:, :num_t]
        device = vision_tokens.device

        if self.use_time_interleave:
            # 帧级时间交错: 在每个时间片 t 内拼成 [V_t, A_t]，再展平为 [B, T * (M_v + M_a), D]
            interleaved = torch.cat([vision_tokens, audio_tokens], dim=2)  # [B, T, M_v + M_a, D]
            seq_tokens = interleaved.reshape(bsz, num_t * (m_v + m_a), dim)
            t_idx = torch.arange(num_t, device=device).repeat_interleave(m_v + m_a)
            time_ids = t_idx.unsqueeze(0).expand(bsz, -1)
        else:
            # 消融基线（传统拼接）: [V_0..V_{T-1}, A_0..A_{T-1}]
            v_flat = vision_tokens.reshape(bsz, num_t * m_v, dim)
            a_flat = audio_tokens.reshape(bsz, num_t * m_a, dim)
            seq_tokens = torch.cat([v_flat, a_flat], dim=1)
            t_v_idx = torch.arange(num_t, device=device).repeat_interleave(m_v)
            t_a_idx = torch.arange(num_t, device=device).repeat_interleave(m_a)
            time_ids = torch.cat([t_v_idx, t_a_idx], dim=0).unsqueeze(0).expand(bsz, -1)

        return seq_tokens, time_ids

    def forward(
        self,
        vision_tokens: Optional[torch.Tensor] = None,
        audio_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """总管线：时间交错/拼接 -> 可选 TMRoPE 时间位置旋转。"""
        seq_tokens, time_ids = self.interleave_or_concat(vision_tokens, audio_tokens)
        if self.use_tmrope:
            seq_tokens = self.apply_temporal_rope(seq_tokens, time_ids)
        return seq_tokens, time_ids
