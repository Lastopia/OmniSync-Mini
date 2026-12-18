"""OmniSyncModel：全模态大脑流程对象。

严格按 Pipeline 执行先后顺序组织方法：
1. encode_vision            -> 视觉帧经 SigLIP 编码为 [B, T, N_v, D_v]
2. encode_audio             -> 音频频谱经 Whisper 编码并按秒切分为 [B, T, 50, D_a]
3. project_and_fuse         -> 经 Connector 投影/压缩/跨模态融合，并提取对比学习嵌入
4. align_and_merge_sequence -> 经 TemporalAligner 时间交错+TMRoPE，再与文本 Token 拼接
5. forward                  -> 串联 1->2->3->4，送入 LLM 计算自回归 Loss 与输出
6. generate                 -> 推理阶段根据多模态输入自回归生成回答
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from .connectors import GatedCrossModalConnector, build_connector
from .encoders import AudioEncoderWrapper, VisionEncoderWrapper
from .temporal import TemporalAligner


class OmniSyncModel(nn.Module):
    """音视频-文本三模态联合预训练主模型。"""

    def __init__(
        self,
        vision_encoder: nn.Module,
        audio_encoder: nn.Module,
        llm: nn.Module,
        vision_dim: int,
        audio_dim: int,
        llm_dim: int,
        connector_type: str = "gated_fusion",
        num_vision_latents: int = 32,
        num_audio_latents: int = 16,
        use_time_interleave: bool = True,
        use_tmrope: bool = True,
        freeze_llm: bool = True,
        contrastive_dim: int = 256,
    ) -> None:
        super().__init__()
        # 身份配置属性
        self.connector_type = connector_type.lower()
        self.use_time_interleave = use_time_interleave
        self.use_tmrope = use_tmrope
        self.freeze_llm = freeze_llm
        self.llm_dim = llm_dim

        # 核心部件装配（按 Pipeline 顺序）
        self.vision_encoder = vision_encoder
        self.audio_encoder = audio_encoder
        self.connector = build_connector(
            connector_type=self.connector_type,
            vision_dim=vision_dim,
            audio_dim=audio_dim,
            llm_dim=llm_dim,
            num_vision_latents=num_vision_latents,
            num_audio_latents=num_audio_latents,
            contrastive_dim=contrastive_dim,
        )
        self.temporal_aligner = TemporalAligner(
            llm_dim=llm_dim,
            use_time_interleave=use_time_interleave,
            use_tmrope=use_tmrope,
        )
        self.llm = llm

        if self.freeze_llm:
            for p in self.llm.parameters():
                p.requires_grad = False

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "OmniSyncModel":
        """从 YAML 字典一键加载真实预训练权重构建完整模型。"""
        mcfg = cfg["model"]
        vision_encoder = VisionEncoderWrapper(
            model_name=mcfg["vision_encoder_name"],
            freeze=mcfg.get("freeze_vision", True),
        )
        audio_encoder = AudioEncoderWrapper(
            model_name=mcfg["audio_encoder_name"],
            freeze=mcfg.get("freeze_audio", True),
        )
        llm = AutoModelForCausalLM.from_pretrained(mcfg["llm_name"])
        if cfg.get("training", {}).get("gradient_checkpointing", False):
            llm.gradient_checkpointing_enable()

        return cls(
            vision_encoder=vision_encoder,
            audio_encoder=audio_encoder,
            llm=llm,
            vision_dim=vision_encoder.hidden_size,
            audio_dim=audio_encoder.hidden_size,
            llm_dim=llm.config.hidden_size,
            connector_type=mcfg.get("connector_type", "gated_fusion"),
            num_vision_latents=mcfg.get("perceiver_num_latents", 32),
            num_audio_latents=mcfg.get("audio_num_latents", 16),
            use_time_interleave=mcfg.get("use_time_interleave", True),
            use_tmrope=mcfg.get("use_tmrope", True),
            freeze_llm=mcfg.get("freeze_llm", True),
        )

    def encode_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Step 1: 视觉编码。兼容单张图像 [B, C, H, W] 与视频帧序列 [B, T, C, H, W]。

        Returns:
            vision_feats: [B, T, N_v, D_v]
        """
        if pixel_values.ndim == 4:
            pixel_values = pixel_values.unsqueeze(1)  # 单图视作 T=1 帧视频
        bsz, num_t, c, h, w = pixel_values.shape
        flat_pixels = pixel_values.reshape(bsz * num_t, c, h, w)
        feats = self.vision_encoder(flat_pixels)  # [B*T, N_v, D_v]
        return feats.reshape(bsz, num_t, feats.shape[1], feats.shape[2])

    def encode_audio(
        self,
        audio_features: torch.Tensor,
        num_seconds: int,
    ) -> torch.Tensor:
        """Step 2: 音频编码并按秒切分。

        Args:
            audio_features: Whisper Mel 频谱 [B, 80, 3000]
            num_seconds:    视频/音频有效秒数 T（每秒对应 50 个 Whisper 帧）
        Returns:
            audio_feats:    [B, T, 50, D_a]
        """
        fps = AudioEncoderWrapper.FRAMES_PER_SECOND  # 50 Hz
        raw_audio = self.audio_encoder(audio_features, valid_seconds=float(num_seconds))  # [B, T*50, D_a]
        bsz, seq_len, dim = raw_audio.shape
        target_len = num_seconds * fps
        if seq_len < target_len:
            raw_audio = F.pad(raw_audio, (0, 0, 0, target_len - seq_len))
        else:
            raw_audio = raw_audio[:, :target_len, :]
        return raw_audio.reshape(bsz, num_seconds, fps, dim)

    def project_and_fuse(
        self,
        vision_feats: Optional[torch.Tensor] = None,
        audio_feats: Optional[torch.Tensor] = None,
        valid_seconds: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Step 3: 逐时间片送入 Connector 投影、压缩与跨模态融合。

        Args:
            vision_feats: [B, T, N_v, D_v] 或 None
            audio_feats:  [B, T, 50, D_a] 或 None
        Returns:
            dict:
              - vision_tokens: [B, T, M_v, D_llm] 或 None
              - audio_tokens:  [B, T, M_a, D_llm] 或 None
              - vision_embed:  [B, contrastive_dim] (全局视频/图像对比表征) 或 None
              - audio_embed:   [B, contrastive_dim] (全局音频对比表征) 或 None
        """
        v_flat, a_flat = None, None
        bsz, num_t = None, None

        if vision_feats is not None:
            bsz, num_t, n_v, d_v = vision_feats.shape
            v_flat = vision_feats.reshape(bsz * num_t, n_v, d_v)
        if audio_feats is not None:
            bsz_a, num_t_a, n_a, d_a = audio_feats.shape
            if num_t is not None and num_t != num_t_a:
                # 若视觉与音频秒数存在 1 秒边界差异，按较小秒数对齐
                num_t = min(num_t, num_t_a)
                v_flat = vision_feats[:, :num_t].reshape(bsz * num_t, vision_feats.shape[2], vision_feats.shape[3])
                a_flat = audio_feats[:, :num_t].reshape(bsz_a * num_t, n_a, d_a)
            else:
                bsz, num_t = bsz_a, num_t_a
                a_flat = audio_feats.reshape(bsz * num_t, n_a, d_a)

        if isinstance(self.connector, GatedCrossModalConnector):
            out = self.connector(vision_feats=v_flat, audio_feats=a_flat)
            v_tok_flat, a_tok_flat = out["vision_tokens"], out["audio_tokens"]
            v_emb_flat, a_emb_flat = out["vision_embed"], out["audio_embed"]
        else:
            # mlp / perceiver 分支（nn.ModuleDict）
            v_tok_flat = self.connector["vision"](v_flat) if v_flat is not None else None
            a_tok_flat = self.connector["audio"](a_flat) if a_flat is not None else None
            v_emb_flat = (
                F.normalize(self.connector["vision_contrastive_head"](v_tok_flat.mean(dim=1)), dim=-1)
                if v_tok_flat is not None
                else None
            )
            a_emb_flat = (
                F.normalize(self.connector["audio_contrastive_head"](a_tok_flat.mean(dim=1)), dim=-1)
                if a_tok_flat is not None
                else None
            )

        v_tokens = v_tok_flat.reshape(bsz, num_t, v_tok_flat.shape[1], self.llm_dim) if v_tok_flat is not None else None
        a_tokens = a_tok_flat.reshape(bsz, num_t, a_tok_flat.shape[1], self.llm_dim) if a_tok_flat is not None else None

        # 仅在每条样本真实有效秒数内做掩码均值池化，排除补零灰帧与尾部静音对对比表征的污染
        if valid_seconds is not None and num_t is not None:
            t_range = torch.arange(num_t, device=valid_seconds.device).unsqueeze(0)  # [1, T]
            sec_mask = (t_range < valid_seconds.unsqueeze(1)).unsqueeze(-1)  # [B, T, 1]
            denom = sec_mask.sum(dim=1).clamp(min=1)  # [B, 1]
            v_embed = (
                F.normalize((v_emb_flat.reshape(bsz, num_t, -1) * sec_mask.to(v_emb_flat.dtype)).sum(dim=1) / denom.to(v_emb_flat.dtype), dim=-1)
                if v_emb_flat is not None
                else None
            )
            a_embed = (
                F.normalize((a_emb_flat.reshape(bsz, num_t, -1) * sec_mask.to(a_emb_flat.dtype)).sum(dim=1) / denom.to(a_emb_flat.dtype), dim=-1)
                if a_emb_flat is not None
                else None
            )
        else:
            v_embed = F.normalize(v_emb_flat.reshape(bsz, num_t, -1).mean(dim=1), dim=-1) if v_emb_flat is not None else None
            a_embed = F.normalize(a_emb_flat.reshape(bsz, num_t, -1).mean(dim=1), dim=-1) if a_emb_flat is not None else None

        return {
            "vision_tokens": v_tokens,
            "audio_tokens": a_tokens,
            "vision_embed": v_embed,
            "audio_embed": a_embed,
        }

    def align_and_merge_sequence(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        vision_tokens: Optional[torch.Tensor] = None,
        audio_tokens: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        valid_seconds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int]:
        """Step 4: 多模态时间对齐并与文本 Embedding 拼接为 LLM 统一输入序列。

        序列结构: [Multimodal Tokens (时间交错+TMRoPE), Text Tokens]
        若提供 valid_seconds [B]，自动将短视频末尾补零帧与静音位置的 attention_mask 严格置 0，确保零失真。
        """
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # [B, L_txt, D_llm]
        bsz = text_embeds.shape[0]
        device = text_embeds.device

        if vision_tokens is None and audio_tokens is None:
            return text_embeds, attention_mask, labels, 0

        mm_tokens, time_ids = self.temporal_aligner(vision_tokens=vision_tokens, audio_tokens=audio_tokens)
        mm_tokens = mm_tokens.to(dtype=text_embeds.dtype)
        mm_len = mm_tokens.shape[1]

        inputs_embeds = torch.cat([mm_tokens, text_embeds], dim=1)  # [B, L_mm + L_txt, D_llm]
        if valid_seconds is not None:
            # 仅真实有效秒数位置为 1，补零灰帧/尾部静音位置严格置 0，LLM 注意力完全屏蔽
            mm_mask = (time_ids < valid_seconds.to(device).unsqueeze(1)).to(dtype=attention_mask.dtype)
        else:
            mm_mask = torch.ones((bsz, mm_len), device=device, dtype=attention_mask.dtype)
        merged_mask = torch.cat([mm_mask, attention_mask], dim=1)

        merged_labels = None
        if labels is not None:
            # 多模态前缀位置不计算自回归文本 Loss，统一填 -100
            mm_ignore = torch.full((bsz, mm_len), -100, device=device, dtype=labels.dtype)
            merged_labels = torch.cat([mm_ignore, labels], dim=1)

        return inputs_embeds, merged_mask, merged_labels, mm_len

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
        num_seconds: Optional[int] = None,
        valid_seconds: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Step 5 (总管线): 视觉/音频编码 -> Connector 融合 -> 时间对齐与拼接 -> LLM 前向计算。"""
        vision_feats = self.encode_vision(pixel_values) if pixel_values is not None else None

        audio_feats = None
        if audio_features is not None:
            # 若未显式传入 num_seconds，则默认与视觉帧数对齐（无视觉时默认 1 秒）
            sec = num_seconds if num_seconds is not None else (vision_feats.shape[1] if vision_feats is not None else 1)
            audio_feats = self.encode_audio(audio_features, num_seconds=sec)

        vs = valid_seconds.to(input_ids.device) if valid_seconds is not None else None
        proj_out = (
            self.project_and_fuse(vision_feats=vision_feats, audio_feats=audio_feats, valid_seconds=vs)
            if (vision_feats is not None or audio_feats is not None)
            else {"vision_tokens": None, "audio_tokens": None, "vision_embed": None, "audio_embed": None}
        )

        inputs_embeds, merged_mask, merged_labels, mm_len = self.align_and_merge_sequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            vision_tokens=proj_out["vision_tokens"],
            audio_tokens=proj_out["audio_tokens"],
            labels=labels,
            valid_seconds=vs,
        )

        llm_out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=merged_mask,
            labels=merged_labels,
            return_dict=True,
        )

        return {
            "lm_loss": llm_out.loss,
            "logits": llm_out.logits,
            "vision_embed": proj_out["vision_embed"],
            "audio_embed": proj_out["audio_embed"],
            "multimodal_seq_len": mm_len,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
        num_seconds: Optional[int] = None,
        **generate_kwargs: Any,
    ) -> torch.Tensor:
        """Step 6 (推理入口): 基于多模态输入自回归生成文本 Token IDs。"""
        vision_feats = self.encode_vision(pixel_values) if pixel_values is not None else None
        audio_feats = None
        if audio_features is not None:
            sec = num_seconds if num_seconds is not None else (vision_feats.shape[1] if vision_feats is not None else 1)
            audio_feats = self.encode_audio(audio_features, num_seconds=sec)

        proj_out = (
            self.project_and_fuse(vision_feats=vision_feats, audio_feats=audio_feats)
            if (vision_feats is not None or audio_feats is not None)
            else {"vision_tokens": None, "audio_tokens": None}
        )

        inputs_embeds, merged_mask, _, _ = self.align_and_merge_sequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            vision_tokens=proj_out["vision_tokens"],
            audio_tokens=proj_out["audio_tokens"],
        )

        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=merged_mask,
            **generate_kwargs,
        )
