"""OmniTrainer：分布式多模态预训练引擎与稳定性监控流程对象。

严格按 Pipeline 顺序组织方法：
1. setup_optimizer_and_scheduler -> 仅对 requires_grad=True 参数建 AdamW + Cosine Warmup 调度器
2. check_loss_spike              -> 滑动窗口 Loss Spike 自动检测与熔断保护
3. compute_grad_norm             -> 计算分模态梯度范数（Per-Modality Grad Norm）监控稳定性
4. save_checkpoint               -> 保存可训练权重、优化器状态与步数（支持 Colab Drive 持久化）
5. resume_checkpoint             -> 自动查找最新断点并无缝恢复训练
6. train                         -> 端到端训练主循环（BF16 + Accelerate/FSDP + 动态采样反馈 + TensorBoard）
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import torch
import torch.nn as nn
from accelerate import Accelerator
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from omnisync.data.dynamic_sampler import DynamicModalitySampler
from .losses import OmniAlignmentLoss


class OmniTrainer:
    """全模态预训练总控流程对象。"""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        cfg: Dict[str, Any],
        sampler: Optional[DynamicModalitySampler] = None,
        use_accelerator: bool = True,
    ) -> None:
        # 1. 身份配置属性
        self.cfg = cfg
        self.tcfg = cfg["training"]
        self.lcfg = cfg.get("loss", {})
        self.sampler = sampler

        self.max_steps: int = int(self.tcfg.get("max_steps", 100))
        self.grad_accum_steps: int = int(self.tcfg.get("grad_accum_steps", 1))
        self.max_grad_norm: float = float(self.tcfg.get("max_grad_norm", 1.0))
        self.loss_spike_threshold: float = float(self.tcfg.get("loss_spike_threshold", 3.0))
        self.log_interval: int = int(self.tcfg.get("log_interval", 10))
        self.save_interval: int = int(self.tcfg.get("save_interval", 200))
        self.output_dir = Path(self.tcfg.get("output_dir", "./outputs/run"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 2. 分布式与混合精度加速封装（兼容单卡 3070 Ti、Colab A100 与多卡 FSDP/ZeRO）
        precision = self.tcfg.get("precision", "bf16")
        if not torch.cuda.is_available():
            precision = "no"
        elif precision == "bf16" and not torch.cuda.is_bf16_supported():
            precision = "fp16"
        self.precision = precision

        self.accelerator: Optional[Accelerator] = (
            Accelerator(
                mixed_precision=precision,
                gradient_accumulation_steps=self.grad_accum_steps,
            )
            if use_accelerator
            else None
        )
        self.device = self.accelerator.device if self.accelerator else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 3. 损失函数、优化器与调度器
        self.criterion = OmniAlignmentLoss(
            use_contrastive=self.lcfg.get("use_contrastive", True),
            contrastive_weight=float(self.lcfg.get("contrastive_weight", 0.1)),
            temperature=float(self.lcfg.get("temperature", 0.07)),
        )
        self.optimizer, self.scheduler = self.setup_optimizer_and_scheduler(model)

        if self.accelerator is not None:
            self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
                model, self.optimizer, train_loader, self.scheduler
            )
        else:
            self.model = model.to(self.device)
            self.train_loader = train_loader

        # 4. 训练稳定性状态追踪
        self.global_step: int = 0
        self.skipped_spikes: int = 0
        self.loss_window: Deque[float] = deque(maxlen=20)
        self.writer: Optional[SummaryWriter] = (
            SummaryWriter(log_dir=str(self.output_dir / "tb_logs"))
            if (self.accelerator is None or self.accelerator.is_main_process)
            else None
        )

    def setup_optimizer_and_scheduler(self, model: nn.Module):
        """Step 1: 过滤可训练参数，构建 AdamW 优化器与带 Warmup 的 Cosine 学习率调度器。"""
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters found in model!")

        lr = float(self.tcfg.get("learning_rate", 5e-4))
        weight_decay = float(self.tcfg.get("weight_decay", 0.01))
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)

        warmup_steps = max(1, int(self.max_steps * float(self.tcfg.get("warmup_ratio", 0.05))))

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return float(current_step + 1) / float(warmup_steps)
            progress = float(current_step - warmup_steps) / float(max(1, self.max_steps - warmup_steps))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return optimizer, scheduler

    def check_loss_spike(self, loss_val: float) -> bool:
        """Step 2: Loss Spike 自动检测。若 Loss 为 NaN/Inf 或突增超过滑动均值阈值，返回 True 触发熔断跳过。"""
        if not math.isfinite(loss_val):
            return True
        if len(self.loss_window) >= 5:
            moving_avg = sum(self.loss_window) / len(self.loss_window)
            if moving_avg > 1e-6 and loss_val > moving_avg * self.loss_spike_threshold:
                return True
        self.loss_window.append(loss_val)
        return False

    def compute_grad_norm(self) -> float:
        """Step 3: 计算当前可训练参数的全局 L2 梯度范数，用于分模态梯度监控。"""
        total_sq = 0.0
        for p in self.model.parameters():
            if p.requires_grad and p.grad is not None:
                param_norm = p.grad.detach().float().norm(2).item()
                total_sq += param_norm * param_norm
        return math.sqrt(total_sq)

    def save_checkpoint(self, tag: Optional[str] = None) -> Path:
        """Step 4: 保存轻量级断点（仅存可训练参数 + 优化器 + 步数，大幅节省 Colab Drive 空间）。"""
        ckpt_name = tag or f"step_{self.global_step:06d}"
        ckpt_dir = self.output_dir / ckpt_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        unwrapped = self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
        trainable_state = {k: v.cpu() for k, v in unwrapped.state_dict().items() if unwrapped.get_parameter(k).requires_grad}

        payload = {
            "global_step": self.global_step,
            "skipped_spikes": self.skipped_spikes,
            "trainable_state_dict": trainable_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss_window": list(self.loss_window),
        }
        ckpt_file = ckpt_dir / "checkpoint.pt"
        torch.save(payload, ckpt_file)

        # 写入 latest.json 指针，方便 Colab 断连后自动续训
        (self.output_dir / "latest.json").write_text(
            json.dumps({"latest_checkpoint": str(ckpt_file), "global_step": self.global_step}, indent=2),
            encoding="utf-8",
        )
        return ckpt_file

    def resume_checkpoint(self, ckpt_path: Optional[str] = None) -> bool:
        """Step 5: 从指定路径或 latest.json 自动恢复断点。"""
        target: Optional[Path] = None
        if ckpt_path and ckpt_path != "auto":
            target = Path(ckpt_path)
        else:
            latest_meta = self.output_dir / "latest.json"
            if latest_meta.exists():
                info = json.loads(latest_meta.read_text(encoding="utf-8"))
                target = Path(info["latest_checkpoint"])

        if target is None or not target.exists():
            return False

        payload = torch.load(target, map_location="cpu", weights_only=False)
        unwrapped = self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
        unwrapped.load_state_dict(payload["trainable_state_dict"], strict=False)
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.scheduler.load_state_dict(payload["scheduler_state_dict"])
        self.global_step = int(payload["global_step"])
        self.skipped_spikes = int(payload.get("skipped_spikes", 0))
        self.loss_window = deque(payload.get("loss_window", []), maxlen=20)
        print(f"[Resume] Restored checkpoint from {target} at global_step={self.global_step}")
        return True

    def train(self) -> Dict[str, Any]:
        """Step 6 (总循环): 执行多模态预训练、稳定性熔断、动态配比回调与日志记录。"""
        resume_cfg = self.tcfg.get("resume_from_checkpoint", None)
        if resume_cfg:
            self.resume_checkpoint(resume_cfg)

        self.model.train()
        history = []
        micro_step = 0
        self.optimizer.zero_grad(set_to_none=True)

        while self.global_step < self.max_steps:
            for batch in self.train_loader:
                if self.global_step >= self.max_steps:
                    break

                modality = batch["modality"]
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                pixel_values = batch["pixel_values"].to(self.device) if batch["pixel_values"] is not None else None
                audio_features = batch["audio_features"].to(self.device) if batch["audio_features"] is not None else None
                valid_seconds = batch["valid_seconds"].to(self.device) if batch.get("valid_seconds") is not None else None

                # 前向计算 + 双目标 Loss
                amp_dtype = torch.bfloat16 if self.precision == "bf16" else (torch.float16 if self.precision == "fp16" else torch.float32)
                use_amp = self.precision in ("bf16", "fp16") and self.device.type == "cuda"

                with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        pixel_values=pixel_values,
                        audio_features=audio_features,
                        num_seconds=batch["num_seconds"],
                        valid_seconds=valid_seconds,
                    )
                    loss_dict = self.criterion(
                        lm_loss=outputs["lm_loss"],
                        vision_embed=outputs["vision_embed"],
                        audio_embed=outputs["audio_embed"],
                    )
                    loss = loss_dict["total_loss"]

                loss_val = float(loss.detach().item())

                # Loss Spike 熔断保护：跳过异常脏数据 Batch，防止把模型权重训崩
                if self.check_loss_spike(loss_val):
                    self.skipped_spikes += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    print(f"[SpikeGuard] Skipped abnormal batch at step {self.global_step} (modality={modality}, loss={loss_val:.4f})")
                    continue

                # 反向传播与梯度累积
                scaled_loss = loss / self.grad_accum_steps
                if self.accelerator is not None:
                    self.accelerator.backward(scaled_loss)
                else:
                    scaled_loss.backward()

                micro_step += 1
                if micro_step % self.grad_accum_steps == 0:
                    grad_norm = self.compute_grad_norm()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1

                    # 将当前模态的 Loss 回调给动态采样器，驱动下一轮自适应上采样
                    if self.sampler is not None:
                        self.sampler.update_modality_loss(modality, loss_val)

                    # 日志与 TensorBoard 监控（含分模态 Loss 与分模态 Grad Norm）
                    lr_now = self.scheduler.get_last_lr()[0]
                    record = {
                        "step": self.global_step,
                        "modality": modality,
                        "total_loss": loss_val,
                        "lm_loss": float(loss_dict["lm_loss"].item()),
                        "contrastive_loss": float(loss_dict["contrastive_loss"].item()),
                        "grad_norm": grad_norm,
                        "lr": lr_now,
                    }
                    history.append(record)

                    if self.writer is not None:
                        self.writer.add_scalar("train/total_loss", loss_val, self.global_step)
                        self.writer.add_scalar(f"loss_by_modality/{modality}", loss_val, self.global_step)
                        self.writer.add_scalar("train/contrastive_loss", record["contrastive_loss"], self.global_step)
                        self.writer.add_scalar(f"grad_norm_by_modality/{modality}", grad_norm, self.global_step)
                        self.writer.add_scalar("train/lr", lr_now, self.global_step)

                    if self.global_step % self.log_interval == 0 or self.global_step == 1:
                        probs_str = ""
                        if self.sampler is not None:
                            probs = {k: round(v, 2) for k, v in self.sampler.get_sampling_probs().items()}
                            probs_str = f" | probs={probs}"
                        print(
                            f"[Step {self.global_step:04d}/{self.max_steps}] mod={modality:10s} "
                            f"| loss={loss_val:.4f} (lm={record['lm_loss']:.4f}, nce={record['contrastive_loss']:.4f}) "
                            f"| gnorm={grad_norm:.2f} | lr={lr_now:.2e}{probs_str}"
                        )

                    if self.global_step % self.save_interval == 0:
                        self.save_checkpoint()

        final_ckpt = self.save_checkpoint(tag="final")
        if self.writer is not None:
            self.writer.close()

        return {
            "final_checkpoint": str(final_ckpt),
            "global_step": self.global_step,
            "skipped_spikes": self.skipped_spikes,
            "history": history,
        }
