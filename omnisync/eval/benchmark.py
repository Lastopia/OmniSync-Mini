"""OmniEvaluator：多模态验证集定量评测与 Markdown 消融报告生成器。

按 Pipeline 顺序组织方法：
1. evaluate_loader      -> 在验证集上按模态统计平均 Loss、困惑度（PPL）并收集视听嵌入
2. evaluate_alignment   -> 调用 RepresentationAnalyzer 计算 CKA / Modality Gap / Recall@1
3. format_markdown_table -> 将多组消融实验结果直接渲染为可写入简历与 README 的 Markdown 表格
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .representation import RepresentationAnalyzer


class OmniEvaluator:
    """考官与分析师流程对象：产出分模态指标、表征对齐度与消融对比表。"""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | None = None,
        output_dir: str = "./outputs/eval",
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.analyzer = RepresentationAnalyzer(output_dir=output_dir)

    @torch.no_grad()
    def evaluate_loader(self, val_loader: DataLoader, precision: str = "bf16") -> Dict[str, Any]:
        """Step 1: 遍历验证集，统计各模态 LM Loss / PPL，并收集音视频样本的共享隐空间嵌入。"""
        self.model.eval()
        amp_dtype = torch.bfloat16 if (precision == "bf16" and self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        use_amp = amp_dtype != torch.float32

        modality_losses: Dict[str, List[float]] = {}
        vision_embeds_list: List[torch.Tensor] = []
        audio_embeds_list: List[torch.Tensor] = []

        for batch in val_loader:
            modality = batch["modality"]
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            pixel_values = batch["pixel_values"].to(self.device) if batch["pixel_values"] is not None else None
            audio_features = batch["audio_features"].to(self.device) if batch["audio_features"] is not None else None
            valid_seconds = batch["valid_seconds"].to(self.device) if batch.get("valid_seconds") is not None else None

            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values=pixel_values,
                    audio_features=audio_features,
                    num_seconds=batch["num_seconds"],
                    valid_seconds=valid_seconds,
                )

            modality_losses.setdefault(modality, []).append(float(out["lm_loss"].item()))
            if out["vision_embed"] is not None and out["audio_embed"] is not None:
                vision_embeds_list.append(out["vision_embed"].detach().cpu())
                audio_embeds_list.append(out["audio_embed"].detach().cpu())

        # 汇总各模态平均 Loss 与困惑度 PPL
        summary: Dict[str, Any] = {"by_modality": {}}
        all_losses: List[float] = []
        for mod, vals in modality_losses.items():
            avg_l = sum(vals) / len(vals)
            all_losses.extend(vals)
            summary["by_modality"][mod] = {
                "loss": round(avg_l, 4),
                "ppl": round(math.exp(min(20.0, avg_l)), 2),
                "num_batches": len(vals),
            }
        overall_loss = sum(all_losses) / max(1, len(all_losses))
        summary["overall_loss"] = round(overall_loss, 4)
        summary["overall_ppl"] = round(math.exp(min(20.0, overall_loss)), 2)

        # 若存在配对音视频样本，自动触发隐空间表征一致性分析
        if vision_embeds_list:
            v_all = torch.cat(vision_embeds_list, dim=0)
            a_all = torch.cat(audio_embeds_list, dim=0)
            summary["alignment"] = self.analyzer.analyze(v_all, a_all, save_plot=True)
        else:
            summary["alignment"] = {}

        return summary

    @staticmethod
    def format_markdown_table(experiments: List[Dict[str, Any]]) -> str:
        """Step 2: 将多组消融实验汇总渲染为标准 Markdown 表格（可直接贴入 README / 简历）。"""
        headers = "| 实验配置 | Overall Loss ↓ | Overall PPL ↓ | Linear CKA ↑ | Modality Gap ↓ | V→A R@1 ↑ |"
        sep = "| :--- | :---: | :---: | :---: | :---: | :---: |"
        rows = [headers, sep]
        for exp in experiments:
            align = exp.get("alignment", {})
            cka = f"{align['linear_cka']:.3f}" if "linear_cka" in align else "-"
            gap = f"{align['modality_gap_l2']:.3f}" if "modality_gap_l2" in align else "-"
            r1 = f"{align['v2a_recall_at_1']*100:.1f}%" if "v2a_recall_at_1" in align else "-"
            rows.append(
                f"| {exp['name']} | {exp['overall_loss']:.4f} | {exp['overall_ppl']:.2f} | {cka} | {gap} | {r1} |"
            )
        return "\n".join(rows)
