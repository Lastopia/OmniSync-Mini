"""本地单元测试：验证 RepresentationAnalyzer (CKA/Modality Gap/画图) 与 OmniEvaluator 消融表格生成。"""

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnisync.data import OmniCollator
from omnisync.eval import OmniEvaluator, RepresentationAnalyzer
from omnisync.models import OmniSyncModel


class _ValDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int):
        ids = torch.randint(1, 512, (10,), dtype=torch.long)
        return {
            "id": str(idx),
            "modality": "av_text",
            "pixel_values": torch.randn(2, 3, 32, 32),
            "audio_features": torch.randn(80, 3000),
            "num_seconds": 2,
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


def test_eval_and_representation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # 1. 验证 RepresentationAnalyzer: 对齐良好的表征 CKA 应接近 1，Modality Gap 应接近 0
        analyzer = RepresentationAnalyzer(output_dir=tmp)
        v_good = torch.randn(16, 128)
        a_good = v_good + 0.05 * torch.randn(16, 128)
        res_good = analyzer.analyze(v_good, a_good, save_plot=True, plot_name="aligned.png")
        assert res_good["linear_cka"] > 0.95
        assert res_good["v2a_recall_at_1"] > 0.95
        assert Path(res_good["plot_path"]).exists()
        print(
            f"[PASS] RepresentationAnalyzer (aligned): CKA={res_good['linear_cka']:.4f}, "
            f"Gap={res_good['modality_gap_l2']:.4f}, V->A R@1={res_good['v2a_recall_at_1']*100:.1f}%"
        )

        # 2. 验证 OmniEvaluator 端到端评测与 Markdown 表格渲染
        tiny_cfg = Qwen2Config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        model = OmniSyncModel(
            vision_encoder=_DummyVision(),
            audio_encoder=_DummyAudio(),
            llm=Qwen2ForCausalLM(tiny_cfg),
            vision_dim=256,
            audio_dim=192,
            llm_dim=256,
            connector_type="gated_fusion",
        )
        loader = DataLoader(_ValDataset(), batch_size=2, collate_fn=OmniCollator(pad_token_id=0))
        evaluator = OmniEvaluator(model=model, output_dir=tmp)
        summary = evaluator.evaluate_loader(loader)
        summary["name"] = "GatedFusion + Interleave + TMRoPE"

        md_table = OmniEvaluator.format_markdown_table([summary])
        assert "Linear CKA" in md_table and "GatedFusion" in md_table
        print("[PASS] OmniEvaluator Markdown Table:\n" + md_table)


if __name__ == "__main__":
    test_eval_and_representation()
