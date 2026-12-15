"""本地 RTX 3070 Ti 单元测试：验证 OmniAlignmentLoss、OmniTrainer、Loss Spike 熔断与断点续训。"""

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnisync.data import DynamicModalitySampler, OmniCollator
from omnisync.engine import OmniAlignmentLoss, OmniTrainer
from omnisync.models import OmniSyncModel


class _SyntheticDataset(Dataset):
    def __init__(self) -> None:
        self.records = [
            ("av_text", True, True),
            ("av_text", True, True),
            ("image_text", True, False),
            ("audio_text", False, True),
        ]
        self.modality_indices = {"av_text": [0, 1], "image_text": [2], "audio_text": [3]}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        mod, has_v, has_a = self.records[idx]
        ids = torch.randint(1, 512, (10,), dtype=torch.long)
        return {
            "id": str(idx),
            "modality": mod,
            "pixel_values": torch.randn(2, 3, 32, 32) if has_v else None,
            "audio_features": torch.randn(80, 3000) if has_a else None,
            "num_seconds": 2 if (has_v and has_a) else 1,
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "labels": ids.clone(),
        }


class _DummyVision(nn.Module):
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return torch.randn(pixel_values.shape[0], 16, 256, device=pixel_values.device, dtype=pixel_values.dtype)


class _DummyAudio(nn.Module):
    def forward(self, input_features: torch.Tensor, valid_seconds: float | None = None) -> torch.Tensor:
        seq_len = int(round((valid_seconds or 1.0) * 50))
        return torch.randn(input_features.shape[0], seq_len, 192, device=input_features.device, dtype=input_features.dtype)


def test_trainer_and_resume() -> None:
    # 1. 验证 InfoNCE + AR 双目标损失
    crit = OmniAlignmentLoss(use_contrastive=True, contrastive_weight=0.1, temperature=0.07)
    v_emb = torch.randn(4, 256)
    a_emb = v_emb + 0.05 * torch.randn(4, 256)  # 高度相似的正样本对
    out_loss = crit(lm_loss=torch.tensor(2.0), vision_embed=v_emb, audio_embed=a_emb)
    assert out_loss["total_loss"] > 2.0 and out_loss["contrastive_loss"] < 0.5
    print(f"[PASS] OmniAlignmentLoss: total={out_loss['total_loss'].item():.4f}, nce={out_loss['contrastive_loss'].item():.4f}")

    # 2. 验证 OmniTrainer 训练 4 步 -> 存断点 -> 续训到 6 步 + Loss Spike 检测
    with tempfile.TemporaryDirectory() as tmp:
        cfg = {
            "loss": {"use_contrastive": True, "contrastive_weight": 0.1, "temperature": 0.07},
            "training": {
                "precision": "bf16",
                "grad_accum_steps": 1,
                "learning_rate": 1e-3,
                "max_steps": 5,
                "log_interval": 2,
                "save_interval": 2,
                "loss_spike_threshold": 2.5,
                "output_dir": tmp,
            },
        }
        tiny_cfg = Qwen2Config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        model = OmniSyncModel(
            vision_encoder=_DummyVision(),
            audio_encoder=_DummyAudio(),
            llm=Qwen2ForCausalLM(tiny_cfg),
            vision_dim=256,
            audio_dim=192,
            llm_dim=256,
            connector_type="gated_fusion",
            freeze_llm=True,
        )
        ds = _SyntheticDataset()
        sampler = DynamicModalitySampler(ds.modality_indices, batch_size=2, num_batches=10, strategy="dynamic_temperature")
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=OmniCollator(pad_token_id=0))

        trainer = OmniTrainer(model=model, train_loader=loader, cfg=cfg, sampler=sampler, use_accelerator=False)
        res1 = trainer.train()
        assert res1["global_step"] == 5
        assert Path(res1["final_checkpoint"]).exists()

        # 验证 Loss Spike 熔断检测
        assert trainer.check_loss_spike(float("nan")) is True
        assert trainer.check_loss_spike(999.0) is True
        print("[PASS] Loss Spike guard verified (NaN & extreme spike intercepted).")

        # 验证断点自动续训（从 step 5 续训到 step 7）
        cfg["training"]["max_steps"] = 7
        cfg["training"]["resume_from_checkpoint"] = "auto"
        trainer2 = OmniTrainer(model=model, train_loader=loader, cfg=cfg, sampler=sampler, use_accelerator=False)
        res2 = trainer2.train()
        assert res2["global_step"] == 7
        print(f"[PASS] Checkpoint auto-resume verified: step 5 -> step {res2['global_step']} OK!")


if __name__ == "__main__":
    test_trainer_and_resume()
