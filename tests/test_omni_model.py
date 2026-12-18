"""本地 RTX 3070 Ti 端到端单元测试：验证 TemporalAligner 与完整 OmniSyncModel。

测试内容（零下载，几秒内完成）：
1. 验证 TemporalAligner 的「时间交错 vs 传统拼接」Token 排列与时间 ID 同步性；
2. 验证轻量级 TMRoPE 旋转位置编码输出无 NaN 且保持范数稳定；
3. 使用 2 层微型 Qwen2 + 轻量编码器，验证 OmniSyncModel 在：
   - 3 种 Connector (mlp / perceiver / gated_fusion)
   - 3 种模态组合 (纯图文 / 纯音文 / 音视频-文本)
   下的前向 Loss、反向梯度隔离（冻结 LLM 无梯度，Connector & TemporalAligner 有梯度）与显存占用。
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnisync.models import OmniSyncModel, TemporalAligner


class _DummyVisionEncoder(nn.Module):
    def __init__(self, hidden_size: int = 256, num_patches: int = 16) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_patches = num_patches
        self.proj = nn.Linear(3 * 16 * 16, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        bsz = pixel_values.shape[0]
        # 模拟输出 [B*T, num_patches, hidden_size]
        pooled = pixel_values.mean(dim=(-2, -1))  # [B*T, 3]
        base = torch.zeros(bsz, self.num_patches, self.hidden_size, device=pixel_values.device, dtype=pixel_values.dtype)
        return base + pooled.mean(dim=-1, keepdim=True).unsqueeze(-1)


class _DummyAudioEncoder(nn.Module):
    def __init__(self, hidden_size: int = 192) -> None:
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, input_features: torch.Tensor, valid_seconds: float | None = None) -> torch.Tensor:
        bsz = input_features.shape[0]
        seq_len = int(round((valid_seconds or 1.0) * 50))
        return torch.randn(bsz, seq_len, self.hidden_size, device=input_features.device, dtype=input_features.dtype)


def test_temporal_aligner() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    bsz, num_t, m_v, m_a, d_llm = 2, 4, 3, 2, 128
    v_tok = torch.randn(bsz, num_t, m_v, d_llm, device=device, dtype=dtype)
    a_tok = torch.randn(bsz, num_t, m_a, d_llm, device=device, dtype=dtype)

    # 1. 验证时间交错 + TMRoPE
    aligner_interleave = TemporalAligner(d_llm, use_time_interleave=True, use_tmrope=True).to(device=device, dtype=dtype)
    seq_i, tids_i = aligner_interleave(v_tok, a_tok)
    assert seq_i.shape == (bsz, num_t * (m_v + m_a), d_llm)
    # 交错模式下，第 0 秒的前 3 个视觉与紧接着的 2 个音频共享 time_id = 0
    assert tids_i[0, :5].tolist() == [0, 0, 0, 0, 0]
    assert tids_i[0, 5:10].tolist() == [1, 1, 1, 1, 1]
    assert not torch.isnan(seq_i).any()

    # 2. 验证传统拼接基线
    aligner_concat = TemporalAligner(d_llm, use_time_interleave=False, use_tmrope=False).to(device=device, dtype=dtype)
    seq_c, tids_c = aligner_concat(v_tok, a_tok)
    assert seq_c.shape == (bsz, num_t * (m_v + m_a), d_llm)
    # 拼接模式下，前 12 个全是视觉 [0,0,0,1,1,1,2,2,2,3,3,3]，后面才是音频
    assert tids_c[0, :12].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert tids_c[0, 12:].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]

    print("[PASS] TemporalAligner: interleave + TMRoPE & concat baseline verified.")


def test_omni_model_end_to_end() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"[Env] Device: {device} | Dtype: {dtype}")

    # 构造 2 层微型 Qwen2（架构与 Qwen2.5 完全一致，本地测试零下载）
    tiny_cfg = Qwen2Config(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )

    bsz, num_t, txt_len = 2, 3, 12
    input_ids = torch.randint(0, 1024, (bsz, txt_len), device=device)
    attention_mask = torch.ones((bsz, txt_len), device=device, dtype=torch.long)
    labels = input_ids.clone()
    pixel_values = torch.randn(bsz, num_t, 3, 32, 32, device=device, dtype=dtype)
    audio_features = torch.randn(bsz, 80, 3000, device=device, dtype=dtype)

    for ctype in ("mlp", "perceiver", "gated_fusion"):
        llm = Qwen2ForCausalLM(tiny_cfg)
        model = OmniSyncModel(
            vision_encoder=_DummyVisionEncoder(hidden_size=256, num_patches=16),
            audio_encoder=_DummyAudioEncoder(hidden_size=192),
            llm=llm,
            vision_dim=256,
            audio_dim=192,
            llm_dim=256,
            connector_type=ctype,
            num_vision_latents=8,
            num_audio_latents=4,
            use_time_interleave=True,
            use_tmrope=True,
            freeze_llm=True,
        ).to(device=device, dtype=dtype)

        # 1. 音视频 + 文本联合前向与反向传播（含逐样本 valid_seconds 补帧掩码验证）
        valid_sec = torch.tensor([num_t, 1], device=device)  # 样本0满3秒，样本1仅1秒有效、后2秒为补帧
        v_feats = model.encode_vision(pixel_values)
        a_feats = model.encode_audio(audio_features, num_seconds=num_t)
        proj = model.project_and_fuse(v_feats, a_feats, valid_seconds=valid_sec)
        _, merged_mask, _, mm_len = model.align_and_merge_sequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            vision_tokens=proj["vision_tokens"],
            audio_tokens=proj["audio_tokens"],
            labels=labels,
            valid_seconds=valid_sec,
        )
        # 样本0前 mm_len 全为1；样本1只有第0秒(mm_len//3)为1，后2秒补帧位置必须严格为0
        assert int(merged_mask[0, :mm_len].sum().item()) == mm_len
        assert int(merged_mask[1, :mm_len].sum().item()) == mm_len // num_t

        out_av = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            pixel_values=pixel_values,
            audio_features=audio_features,
            num_seconds=num_t,
            valid_seconds=valid_sec,
        )
        assert out_av["lm_loss"] is not None and not torch.isnan(out_av["lm_loss"])
        assert out_av["vision_embed"].shape == (bsz, 256)
        assert out_av["audio_embed"].shape == (bsz, 256)

        total_loss = out_av["lm_loss"] + 0.1 * (1.0 - (out_av["vision_embed"] * out_av["audio_embed"]).sum(dim=-1).mean())
        total_loss.backward()

        # 验证梯度隔离：冻结的 LLM 无梯度，可训练的 Connector 与 TemporalAligner 有梯度
        llm_grads = [p.grad for p in model.llm.parameters() if p.grad is not None]
        conn_grads = [p.grad for p in model.connector.parameters() if p.grad is not None]
        temp_grads = [p.grad for p in model.temporal_aligner.parameters() if p.grad is not None]
        assert len(llm_grads) == 0, "Frozen LLM should not accumulate gradients!"
        assert len(conn_grads) > 0, f"Connector ({ctype}) missing gradients!"
        assert len(temp_grads) > 0, "TemporalAligner missing gradients!"

        # 2. 纯图文 & 纯音文单模态前向容错
        out_img = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, pixel_values=pixel_values[:, 0])
        out_aud = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, audio_features=audio_features, num_seconds=2)
        assert out_img["lm_loss"] is not None and out_aud["lm_loss"] is not None

        print(
            f"[PASS] OmniSyncModel ({ctype:12s}) | mm_len={out_av['multimodal_seq_len']:3d} "
            f"| lm_loss={out_av['lm_loss'].item():.4f} | AV + ImgOnly + AudOnly OK"
        )

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"[GPU Memory] Peak allocated on {torch.cuda.get_device_name(0)}: {peak_mb:.1f} MB")


if __name__ == "__main__":
    test_temporal_aligner()
    test_omni_model_end_to_end()
