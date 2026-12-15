"""异构模态连接器（Connectors）实现。

按复杂度与消融实验顺序排列：
1. RMSNorm: 跨模块复用的归一化基础件（消除视觉/音频特征幅值差异）。
2. MLPConnector: 基线连接器（1D 池化 + 两层 MLP）。
3. PerceiverResamplerConnector: 压缩连接器（固定 Latent Query 压缩变长序列）。
4. GatedCrossModalConnector: 双向门控视听融合连接器（RMSNorm 对齐 + 零初始化 tanh 门控 + 对比学习嵌入）。
5. build_connector: 统一配置工厂入口。
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """均方根归一化（与 Qwen/LLaMA 一致），内部转 FP32 防止 BF16 下求平方精度丢失。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class MLPConnector(nn.Module):
    """基线连接器：可选相邻 Token 池化 -> RMSNorm -> 两层 GELU MLP -> RMSNorm。"""

    def __init__(self, in_dim: int, out_dim: int, pool_factor: int = 1) -> None:
        super().__init__()
        self.pool_factor = pool_factor
        self.in_norm = RMSNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.out_norm = RMSNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1. 可选 1D 平均池化降采样: [B, N, in_dim] -> [B, N // pool_factor, in_dim]
        if self.pool_factor > 1:
            bsz, seq_len, dim = x.shape
            usable = (seq_len // self.pool_factor) * self.pool_factor
            if usable > 0:
                x = x[:, :usable, :].reshape(bsz, usable // self.pool_factor, self.pool_factor, dim).mean(dim=2)
        # 2. 归一化并投影到 LLM 隐空间: [B, N', out_dim]
        x = self.in_norm(x)
        x = self.proj(x)
        return self.out_norm(x)


class PerceiverResamplerConnector(nn.Module):
    """压缩连接器：用固定数量的 Learnable Latent Queries 通过 Cross-Attention 压缩变长视觉/音频序列。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_latents: int = 32,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        # 自动寻找可整除 out_dim 的最大 head 数（兼容 Qwen2.5-0.5B 的 896 维等配置）
        if out_dim % num_heads != 0:
            for h in range(num_heads, 0, -1):
                if out_dim % h == 0:
                    num_heads = h
                    break

        self.num_latents = num_latents
        self.in_proj = nn.Linear(in_dim, out_dim)
        self.in_norm = RMSNorm(out_dim)
        self.latents = nn.Parameter(torch.randn(1, num_latents, out_dim) * (1.0 / math.sqrt(out_dim)))

        hidden_dim = int(out_dim * mlp_ratio)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm_q": RMSNorm(out_dim),
                        "norm_kv": RMSNorm(out_dim),
                        "cross_attn": nn.MultiheadAttention(
                            embed_dim=out_dim,
                            num_heads=num_heads,
                            dropout=dropout,
                            batch_first=True,
                        ),
                        "norm_ffn": RMSNorm(out_dim),
                        "ffn": nn.Sequential(
                            nn.Linear(out_dim, hidden_dim),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim, out_dim),
                            nn.Dropout(dropout),
                        ),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = RMSNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1. 输入投影到目标维度，并展开可学习的 Latent Queries
        context = self.in_norm(self.in_proj(x))
        latents = self.latents.expand(x.shape[0], -1, -1)
        # PyTorch MultiheadAttention 约定 True 表示忽略该 padding 位置（与 HF 的 1=valid 相反）
        pad_mask = ~attention_mask.bool() if attention_mask is not None else None

        # 2. 逐层执行 Cross-Attention（提取特征）+ FFN（非线性变换）
        for layer in self.layers:
            kv = layer["norm_kv"](context)
            attn_out, _ = layer["cross_attn"](
                query=layer["norm_q"](latents),
                key=kv,
                value=kv,
                key_padding_mask=pad_mask,
                need_weights=False,
            )
            latents = latents + attn_out
            latents = latents + layer["ffn"](layer["norm_ffn"](latents))

        # 3. 输出归一化: [B, num_latents, out_dim]
        return self.out_norm(latents)


class GatedCrossModalConnector(nn.Module):
    """双向门控视听融合连接器（OmniSync 核心组件）。

    Pipeline 顺序：
    1. 各自投影并压缩到共享维度 llm_dim（统一异构模态尺度）；
    2. 若视觉与音频同时存在，执行双向 Cross-Attention + 零初始化 tanh 门控融合；
    3. 池化并 L2 归一化输出对比学习嵌入（供 InfoNCE Loss 与 CKA 分析使用）。
    """

    def __init__(
        self,
        vision_dim: int,
        audio_dim: int,
        llm_dim: int,
        num_vision_latents: int = 32,
        num_audio_latents: int = 16,
        num_heads: int = 8,
        use_resampler: bool = True,
        contrastive_dim: int = 256,
    ) -> None:
        super().__init__()
        if llm_dim % num_heads != 0:
            for h in range(num_heads, 0, -1):
                if llm_dim % h == 0:
                    num_heads = h
                    break

        # Step 1: 单模态投影器
        if use_resampler:
            self.vision_proj: nn.Module = PerceiverResamplerConnector(
                vision_dim, llm_dim, num_latents=num_vision_latents, num_layers=2, num_heads=num_heads
            )
            self.audio_proj: nn.Module = PerceiverResamplerConnector(
                audio_dim, llm_dim, num_latents=num_audio_latents, num_layers=2, num_heads=num_heads
            )
        else:
            self.vision_proj = MLPConnector(vision_dim, llm_dim)
            self.audio_proj = MLPConnector(audio_dim, llm_dim)

        # Step 2: 双向门控交叉注意力（视觉 <- 音频 / 音频 <- 视觉）
        self.v2a_norm_q = RMSNorm(llm_dim)
        self.v2a_norm_kv = RMSNorm(llm_dim)
        self.v2a_attn = nn.MultiheadAttention(llm_dim, num_heads=num_heads, batch_first=True)
        self.v2a_gate = nn.Parameter(torch.zeros(1))

        self.a2v_norm_q = RMSNorm(llm_dim)
        self.a2v_norm_kv = RMSNorm(llm_dim)
        self.a2v_attn = nn.MultiheadAttention(llm_dim, num_heads=num_heads, batch_first=True)
        self.a2v_gate = nn.Parameter(torch.zeros(1))

        self.vision_out_norm = RMSNorm(llm_dim)
        self.audio_out_norm = RMSNorm(llm_dim)

        # Step 3: 对比学习共享投影头
        self.vision_contrastive_head = nn.Linear(llm_dim, contrastive_dim, bias=False)
        self.audio_contrastive_head = nn.Linear(llm_dim, contrastive_dim, bias=False)

    def forward(
        self,
        vision_feats: Optional[torch.Tensor] = None,
        audio_feats: Optional[torch.Tensor] = None,
        vision_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        # 1. 各自投影到共享维度
        v_tok = self.vision_proj(vision_feats, vision_mask) if vision_feats is not None else None
        a_tok = self.audio_proj(audio_feats, audio_mask) if audio_feats is not None else None

        # 2. 双模态同时存在时，执行双向门控跨模态融合
        if v_tok is not None and a_tok is not None:
            v_delta, _ = self.v2a_attn(
                query=self.v2a_norm_q(v_tok),
                key=self.v2a_norm_kv(a_tok),
                value=self.v2a_norm_kv(a_tok),
                need_weights=False,
            )
            a_delta, _ = self.a2v_attn(
                query=self.a2v_norm_q(a_tok),
                key=self.a2v_norm_kv(v_tok),
                value=self.a2v_norm_kv(v_tok),
                need_weights=False,
            )
            v_tok = self.vision_out_norm(v_tok + torch.tanh(self.v2a_gate) * v_delta)
            a_tok = self.audio_out_norm(a_tok + torch.tanh(self.a2v_gate) * a_delta)

        # 3. 提取 L2 归一化全局表征，供 InfoNCE 与 CKA 分析使用
        v_emb = F.normalize(self.vision_contrastive_head(v_tok.mean(dim=1)), dim=-1) if v_tok is not None else None
        a_emb = F.normalize(self.audio_contrastive_head(a_tok.mean(dim=1)), dim=-1) if a_tok is not None else None

        return {
            "vision_tokens": v_tok,
            "audio_tokens": a_tok,
            "vision_embed": v_emb,
            "audio_embed": a_emb,
        }


def build_connector(
    connector_type: str,
    vision_dim: int,
    audio_dim: int,
    llm_dim: int,
    num_vision_latents: int = 32,
    num_audio_latents: int = 16,
    contrastive_dim: int = 256,
) -> nn.Module:
    """统一工厂入口：按配置构建对应连接器，便于消融实验一键切换。"""
    ctype = connector_type.lower()
    if ctype == "mlp":
        return nn.ModuleDict(
            {
                "vision": MLPConnector(vision_dim, llm_dim, pool_factor=2),
                "audio": MLPConnector(audio_dim, llm_dim, pool_factor=2),
                "vision_contrastive_head": nn.Linear(llm_dim, contrastive_dim, bias=False),
                "audio_contrastive_head": nn.Linear(llm_dim, contrastive_dim, bias=False),
            }
        )
    if ctype == "perceiver":
        return nn.ModuleDict(
            {
                "vision": PerceiverResamplerConnector(vision_dim, llm_dim, num_latents=num_vision_latents),
                "audio": PerceiverResamplerConnector(audio_dim, llm_dim, num_latents=num_audio_latents),
                "vision_contrastive_head": nn.Linear(llm_dim, contrastive_dim, bias=False),
                "audio_contrastive_head": nn.Linear(llm_dim, contrastive_dim, bias=False),
            }
        )
    if ctype == "gated_fusion":
        return GatedCrossModalConnector(
            vision_dim=vision_dim,
            audio_dim=audio_dim,
            llm_dim=llm_dim,
            num_vision_latents=num_vision_latents,
            num_audio_latents=num_audio_latents,
            use_resampler=True,
            contrastive_dim=contrastive_dim,
        )
    raise ValueError(f"Unsupported connector_type: {connector_type}. Choose from mlp | perceiver | gated_fusion.")
