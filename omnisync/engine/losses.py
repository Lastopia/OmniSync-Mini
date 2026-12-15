"""双目标联合预训练损失（OmniAlignmentLoss）。

命中 JD 第 1 条「统一表征空间下的模态对齐策略（对比学习 + 自回归联合目标）」：
1. AR 自回归语言建模损失（lm_loss）：保证 LLM 能基于视觉/音频 Token 准确生成文本。
2. 对称 InfoNCE 对比学习损失（contrastive_loss）：当同一 Batch 同时包含视觉与音频表征时，
   拉近同一样本的视听嵌入、推远不同样本的负对，显式缩小异构模态在共享隐空间中的 Modality Gap。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class OmniAlignmentLoss(nn.Module):
    """AR 自回归 + 对称 InfoNCE 对比学习联合损失流程对象。"""

    def __init__(
        self,
        use_contrastive: bool = True,
        contrastive_weight: float = 0.1,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.use_contrastive = use_contrastive
        self.contrastive_weight = contrastive_weight
        self.temperature = max(1e-3, temperature)

    def compute_infonce(
        self,
        vision_embed: torch.Tensor,
        audio_embed: torch.Tensor,
    ) -> torch.Tensor:
        """计算对称视听 InfoNCE 对比损失。

        Args:
            vision_embed: [B, D] 已 L2 归一化的视觉全局嵌入
            audio_embed:  [B, D] 已 L2 归一化的音频全局嵌入
        """
        bsz = vision_embed.shape[0]
        if bsz < 2:
            # Batch Size 为 1 时无 batch 内负样本，退化为余弦距离对齐损失
            return (1.0 - (vision_embed.float() * audio_embed.float()).sum(dim=-1)).mean()

        # 在 FP32 下计算相似度矩阵，防止 BF16 除以小温度系数导致溢出
        v = F.normalize(vision_embed.float(), dim=-1)
        a = F.normalize(audio_embed.float(), dim=-1)
        logits = torch.matmul(v, a.transpose(0, 1)) / self.temperature  # [B, B]
        targets = torch.arange(bsz, device=logits.device)

        loss_v2a = F.cross_entropy(logits, targets)
        loss_a2v = F.cross_entropy(logits.transpose(0, 1), targets)
        return 0.5 * (loss_v2a + loss_a2v)

    def forward(
        self,
        lm_loss: torch.Tensor,
        vision_embed: Optional[torch.Tensor] = None,
        audio_embed: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """总入口：组合 AR Loss 与可选 InfoNCE Loss，返回分项字典便于监控。"""
        contrastive_loss = torch.zeros((), device=lm_loss.device, dtype=torch.float32)

        if self.use_contrastive and vision_embed is not None and audio_embed is not None:
            contrastive_loss = self.compute_infonce(vision_embed, audio_embed)

        total_loss = lm_loss.float() + self.contrastive_weight * contrastive_loss
        return {
            "total_loss": total_loss,
            "lm_loss": lm_loss.detach().float(),
            "contrastive_loss": contrastive_loss.detach().float(),
        }
