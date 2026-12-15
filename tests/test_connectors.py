"""本地 RTX 3070 Ti 单元测试：验证三种 Connector 的维度、Token 压缩率、梯度流与显存占用。"""

import sys
from pathlib import Path

import torch

# 将项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnisync.models import (
    GatedCrossModalConnector,
    MLPConnector,
    PerceiverResamplerConnector,
    build_connector,
)


def test_all_connectors() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"[Env] Device: {device} | Dtype: {dtype}")

    # 模拟 SigLIP-Base (196 patches, 768d) + Whisper-Tiny (50 frames/sec, 384d) -> Qwen2.5-0.5B (896d)
    bsz, n_v, d_v = 2, 196, 768
    n_a, d_a = 50, 384
    d_llm = 896

    v_in = torch.randn(bsz, n_v, d_v, device=device, dtype=dtype)
    a_in = torch.randn(bsz, n_a, d_a, device=device, dtype=dtype)

    # 1. 测试 MLPConnector
    mlp = MLPConnector(d_v, d_llm, pool_factor=2).to(device=device, dtype=dtype)
    v_mlp = mlp(v_in)
    assert v_mlp.shape == (bsz, n_v // 2, d_llm), f"Unexpected MLP shape: {v_mlp.shape}"
    v_mlp.sum().backward()
    print(f"[PASS] MLPConnector: {tuple(v_in.shape)} -> {tuple(v_mlp.shape)} | Params: {sum(p.numel() for p in mlp.parameters())/1e6:.2f}M")

    # 2. 测试 PerceiverResamplerConnector
    perceiver = PerceiverResamplerConnector(d_v, d_llm, num_latents=32).to(device=device, dtype=dtype)
    v_mask = torch.ones(bsz, n_v, device=device, dtype=torch.long)
    v_mask[0, -10:] = 0  # 测试 padding mask
    v_perc = perceiver(v_in, attention_mask=v_mask)
    assert v_perc.shape == (bsz, 32, d_llm), f"Unexpected Perceiver shape: {v_perc.shape}"
    v_perc.sum().backward()
    compression = (1 - 32 / n_v) * 100
    print(f"[PASS] PerceiverResamplerConnector: {tuple(v_in.shape)} -> {tuple(v_perc.shape)} (压缩 {compression:.1f}%) | Params: {sum(p.numel() for p in perceiver.parameters())/1e6:.2f}M")

    # 3. 测试 GatedCrossModalConnector（双模态 + 单模态容错 + 门控梯度）
    gated = GatedCrossModalConnector(
        vision_dim=d_v,
        audio_dim=d_a,
        llm_dim=d_llm,
        num_vision_latents=32,
        num_audio_latents=16,
    ).to(device=device, dtype=dtype)

    out_both = gated(vision_feats=v_in, audio_feats=a_in)
    assert out_both["vision_tokens"].shape == (bsz, 32, d_llm)
    assert out_both["audio_tokens"].shape == (bsz, 16, d_llm)
    assert out_both["vision_embed"].shape == (bsz, 256)
    assert out_both["audio_embed"].shape == (bsz, 256)
    loss = out_both["vision_tokens"].sum() + out_both["audio_tokens"].sum() + (out_both["vision_embed"] * out_both["audio_embed"]).sum()
    loss.backward()
    assert gated.v2a_gate.grad is not None and gated.a2v_gate.grad is not None, "Gate gradients missing!"

    # 验证单模态输入不报错
    out_v_only = gated(vision_feats=v_in, audio_feats=None)
    assert out_v_only["vision_tokens"] is not None and out_v_only["audio_tokens"] is None

    print(
        f"[PASS] GatedCrossModalConnector: V{tuple(out_both['vision_tokens'].shape)} + A{tuple(out_both['audio_tokens'].shape)} "
        f"| Params: {sum(p.numel() for p in gated.parameters())/1e6:.2f}M"
    )

    # 4. 验证工厂函数
    for ctype in ("mlp", "perceiver", "gated_fusion"):
        mod = build_connector(ctype, d_v, d_a, d_llm)
        assert mod is not None
    print("[PASS] build_connector factory verified for mlp / perceiver / gated_fusion.")

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"[GPU Memory] Peak allocated on {torch.cuda.get_device_name(0)}: {peak_mb:.1f} MB")


if __name__ == "__main__":
    test_all_connectors()
