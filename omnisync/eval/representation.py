"""隐空间表征一致性定量分析工具（RepresentationAnalyzer）。

精准命中 JD 第 2 条「解决异构模态在共享隐空间中的表征一致性问题」：
1. compute_linear_cka      -> 计算视觉与音频表征之间的 Linear CKA（Centered Kernel Alignment，衡量结构对齐度，越接近 1 越好）
2. compute_modality_gap    -> 计算视觉与音频质心之间的 L2 距离（Modality Gap，越小说明异构模态越重合）
3. compute_retrieval_at_1  -> 计算视听双向跨模态检索 Recall@1（验证 InfoNCE 对齐效果）
4. plot_alignment_report   -> 输出含 PCA 2D 投影分布图 + 相似度矩阵热力图的论文级可视化图
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA


class RepresentationAnalyzer:
    """跨模态隐空间对齐定量分析与可视化流程对象。"""

    def __init__(self, output_dir: str | Path = "./outputs/eval_plots") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def compute_linear_cka(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Step 1: 计算两组表征 X [N, D] 与 Y [N, D] 的 Linear CKA 相似度（0~1，越高越对齐）。"""
        x_f = x.detach().float().cpu()
        y_f = y.detach().float().cpu()
        x_c = x_f - x_f.mean(dim=0, keepdim=True)
        y_c = y_f - y_f.mean(dim=0, keepdim=True)

        # 利用矩阵迹恒等式 ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)，O(N*D^2) 高效计算
        hsic_xy = (y_c.T @ x_c).pow(2).sum()
        hsic_xx = (x_c.T @ x_c).pow(2).sum().sqrt()
        hsic_yy = (y_c.T @ y_c).pow(2).sum().sqrt()
        denom = (hsic_xx * hsic_yy).clamp(min=1e-12)
        return float((hsic_xy / denom).item())

    def compute_modality_gap(self, vision_embeds: torch.Tensor, audio_embeds: torch.Tensor) -> Dict[str, float]:
        """Step 2: 计算 Modality Gap（两模态质心 L2 距离）与配对样本平均余弦相似度。"""
        v = F.normalize(vision_embeds.detach().float().cpu(), dim=-1)
        a = F.normalize(audio_embeds.detach().float().cpu(), dim=-1)

        centroid_v = v.mean(dim=0)
        centroid_a = a.mean(dim=0)
        modality_gap = float(torch.norm(centroid_v - centroid_a, p=2).item())
        paired_cosine = float((v * a).sum(dim=-1).mean().item())
        return {
            "modality_gap_l2": modality_gap,
            "paired_cosine_sim": paired_cosine,
        }

    def compute_retrieval_at_1(self, vision_embeds: torch.Tensor, audio_embeds: torch.Tensor) -> Dict[str, float]:
        """Step 3: 计算视听双向跨模态检索 Recall@1（V->A 与 A->V）。"""
        v = F.normalize(vision_embeds.detach().float().cpu(), dim=-1)
        a = F.normalize(audio_embeds.detach().float().cpu(), dim=-1)
        sim = v @ a.T  # [N, N]
        targets = torch.arange(sim.shape[0])

        v2a_r1 = float((sim.argmax(dim=1) == targets).float().mean().item())
        a2v_r1 = float((sim.argmax(dim=0) == targets).float().mean().item())
        return {
            "v2a_recall_at_1": v2a_r1,
            "a2v_recall_at_1": a2v_r1,
        }

    def plot_alignment_report(
        self,
        vision_embeds: torch.Tensor,
        audio_embeds: torch.Tensor,
        title: str = "OmniSync-Mini Shared Latent Space Alignment",
        filename: str = "modality_alignment.png",
    ) -> Path:
        """Step 4: 绘制「PCA 隐空间分布散点图 + 视听余弦相似度矩阵」双联报告图。"""
        v = F.normalize(vision_embeds.detach().float().cpu(), dim=-1).numpy()
        a = F.normalize(audio_embeds.detach().float().cpu(), dim=-1).numpy()
        n = v.shape[0]

        combined = np.concatenate([v, a], axis=0)
        coords = PCA(n_components=2).fit_transform(combined)
        v_2d, a_2d = coords[:n], coords[n:]
        sim_mat = v @ a.T

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

        # 左图：共享隐空间 2D PCA 分布（虚线连接配对的视觉与音频样本）
        axes[0].scatter(v_2d[:, 0], v_2d[:, 1], c="#2563eb", label="Vision", alpha=0.85, s=45)
        axes[0].scatter(a_2d[:, 0], a_2d[:, 1], c="#ea580c", marker="^", label="Audio", alpha=0.85, s=45)
        for i in range(min(n, 30)):
            axes[0].plot([v_2d[i, 0], a_2d[i, 0]], [v_2d[i, 1], a_2d[i, 1]], color="gray", alpha=0.25, linewidth=0.8)
        axes[0].set_title("Shared Latent Space (PCA 2D)")
        axes[0].legend()
        axes[0].grid(alpha=0.2)

        # 右图：视听跨模态相似度热力图（理想对齐时主对角线最亮）
        im = axes[1].imshow(sim_mat, cmap="viridis", vmin=-1.0, vmax=1.0)
        axes[1].set_title("Vision-Audio Cosine Similarity Matrix")
        axes[1].set_xlabel("Audio Sample Index")
        axes[1].set_ylabel("Vision Sample Index")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    def analyze(
        self,
        vision_embeds: torch.Tensor,
        audio_embeds: torch.Tensor,
        save_plot: bool = True,
        plot_name: str = "modality_alignment.png",
    ) -> Dict[str, float | str]:
        """总入口：一键计算 CKA、Modality Gap、Recall@1 并生成可视化报告图。"""
        metrics: Dict[str, float | str] = {
            "linear_cka": self.compute_linear_cka(vision_embeds, audio_embeds),
            **self.compute_modality_gap(vision_embeds, audio_embeds),
            **self.compute_retrieval_at_1(vision_embeds, audio_embeds),
        }
        if save_plot and vision_embeds.shape[0] >= 2:
            plot_path = self.plot_alignment_report(vision_embeds, audio_embeds, filename=plot_name)
            metrics["plot_path"] = str(plot_path)
        return metrics
