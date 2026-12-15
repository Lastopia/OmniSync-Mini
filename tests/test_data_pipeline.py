"""本地端到端数据管线测试：现场生成真实 .mp4 / .jpg / .wav，跑通 DataLoader -> OmniSyncModel 闭环。"""

import sys
import tempfile
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnisync.data import AudioVideoProcessor, DynamicModalitySampler, OmniCollator, OmniDataset
from omnisync.models import OmniSyncModel


class _SimpleTokenizer:
    """零下载轻量分词器，仅用于本地单测。"""

    eos_token = "<eos>"
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [(ord(ch) % 1000) + 1 for ch in text[:64]]
        return ([1001] + ids) if add_special_tokens else ids


def _create_synthetic_media(tmp_dir: Path) -> tuple[Path, Path, Path]:
    """用 PyAV 现场合成真实可读的 3 秒带声 .mp4、.jpg 和 .wav 测试文件。"""
    # 1. 合成 .jpg
    img_path = tmp_dir / "sample.jpg"
    Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)).save(img_path)

    # 2. 合成带 440Hz 正弦波音轨的 3 秒 .mp4
    mp4_path = tmp_dir / "sample.mp4"
    with av.open(str(mp4_path), mode="w") as container:
        v_stream = container.add_stream("mpeg4", rate=4)
        v_stream.width = 128
        v_stream.height = 128
        v_stream.pix_fmt = "yuv420p"

        a_stream = container.add_stream("aac", rate=16000)
        a_stream.layout = "mono"

        # 写入 3 秒共 12 帧彩色视频
        for i in range(12):
            arr = np.full((128, 128, 3), (i * 20) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in v_stream.encode(frame):
                container.mux(packet)
        for packet in v_stream.encode():
            container.mux(packet)

        # 写入 3 秒 16kHz 单声道 440Hz 音频
        t = np.linspace(0, 3.0, 16000 * 3, endpoint=False, dtype=np.float32)
        wave = (0.3 * np.sin(2 * np.pi * 440.0 * t)).reshape(1, -1)
        a_frame = av.AudioFrame.from_ndarray(wave, format="fltp", layout="mono")
        a_frame.sample_rate = 16000
        for packet in a_stream.encode(a_frame):
            container.mux(packet)
        for packet in a_stream.encode():
            container.mux(packet)

    # 3. 合成 2 秒 .wav
    wav_path = tmp_dir / "sample.wav"
    with av.open(str(wav_path), mode="w") as container:
        a_stream = container.add_stream("pcm_s16le", rate=16000)
        a_stream.layout = "mono"
        t = np.linspace(0, 2.0, 16000 * 2, endpoint=False, dtype=np.float32)
        wave_i16 = (0.3 * np.sin(2 * np.pi * 880.0 * t) * 32767).astype(np.int16).reshape(1, -1)
        a_frame = av.AudioFrame.from_ndarray(wave_i16, format="s16", layout="mono")
        a_frame.sample_rate = 16000
        for packet in a_stream.encode(a_frame):
            container.mux(packet)
        for packet in a_stream.encode():
            container.mux(packet)

    return img_path, mp4_path, wav_path


class _DummyVisionEnc(nn.Module):
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return torch.randn(pixel_values.shape[0], 16, 256, device=pixel_values.device, dtype=pixel_values.dtype)


class _DummyAudioEnc(nn.Module):
    def forward(self, input_features: torch.Tensor, valid_seconds: float | None = None) -> torch.Tensor:
        seq_len = int(round((valid_seconds or 1.0) * 50))
        return torch.randn(input_features.shape[0], seq_len, 192, device=input_features.device, dtype=input_features.dtype)


def test_data_pipeline_end_to_end() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    with tempfile.TemporaryDirectory() as tmp:
        img_path, mp4_path, wav_path = _create_synthetic_media(Path(tmp))
        processor = AudioVideoProcessor(fps=1.0, max_seconds=8, image_size=224, n_mels=80)

        # 1. 验证三模态独立解码与张量形状
        v_out = processor.process_video(mp4_path)
        assert v_out["pixel_values"].shape == (3, 3, 224, 224), f"Unexpected video shape: {v_out['pixel_values'].shape}"
        assert v_out["audio_features"].shape == (80, 3000)
        assert v_out["num_seconds"] == 3
        print(f"[PASS] PyAV video decode: pixels={tuple(v_out['pixel_values'].shape)}, audio={tuple(v_out['audio_features'].shape)}, sec={v_out['num_seconds']}")

        # 2. 构造混合多模态 Dataset 与 DynamicModalitySampler
        records = [
            {"id": "v1", "modality": "av_text", "video": str(mp4_path), "prompt": "What do you see and hear?", "response": "Color frames with a 440Hz tone."},
            {"id": "v2", "modality": "av_text", "video": str(mp4_path), "prompt": "Describe the clip.", "response": "Synthetic AV test clip."},
            {"id": "i1", "modality": "image_text", "image": str(img_path), "prompt": "Describe image.", "response": "Random noise image."},
            {"id": "i2", "modality": "image_text", "image": str(img_path), "prompt": "What is this?", "response": "A test image."},
            {"id": "a1", "modality": "audio_text", "audio": str(wav_path), "prompt": "What sound?", "response": "An 880Hz pure tone."},
        ]
        tok = _SimpleTokenizer()
        dataset = OmniDataset(records, processor=processor, tokenizer=tok, max_text_len=128)
        sampler = DynamicModalitySampler(
            modality_indices=dataset.modality_indices,
            batch_size=2,
            num_batches=6,
            strategy="dynamic_temperature",
            temperature=0.5,
            min_prob=0.15,
        )

        # 验证动态采样概率：故意给 audio_text 高 Loss，断言其采样概率显著高于 image_text
        sampler.update_modality_loss("image_text", 1.0)
        sampler.update_modality_loss("av_text", 2.0)
        sampler.update_modality_loss("audio_text", 4.0)
        probs = sampler.get_sampling_probs()
        assert probs["audio_text"] > probs["av_text"] > probs["image_text"], f"Dynamic probs wrong: {probs}"
        print(f"[PASS] DynamicModalitySampler probs after loss update: { {k: round(v, 3) for k, v in probs.items()} }")

        # 3. 完整闭环：DataLoader -> OmniCollator -> OmniSyncModel -> backward()
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=OmniCollator(pad_token_id=tok.pad_token_id))
        tiny_cfg = Qwen2Config(vocab_size=1024, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        model = OmniSyncModel(
            vision_encoder=_DummyVisionEnc(),
            audio_encoder=_DummyAudioEnc(),
            llm=Qwen2ForCausalLM(tiny_cfg),
            vision_dim=256,
            audio_dim=192,
            llm_dim=256,
            connector_type="gated_fusion",
            freeze_llm=True,
        ).to(device=device, dtype=dtype)

        for step, batch in enumerate(loader):
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
                pixel_values=batch["pixel_values"].to(device=device, dtype=dtype) if batch["pixel_values"] is not None else None,
                audio_features=batch["audio_features"].to(device=device, dtype=dtype) if batch["audio_features"] is not None else None,
                num_seconds=batch["num_seconds"],
            )
            loss = out["lm_loss"]
            loss.backward()
            model.zero_grad()
            sampler.update_modality_loss(batch["modality"], loss.item())
            print(f"  step {step+1} | modality={batch['modality']:10s} | mm_len={out['multimodal_seq_len']:3d} | lm_loss={loss.item():.4f}")

        print("[PASS] Full .mp4/.jpg/.wav -> DataLoader -> OmniSyncModel -> backward() pipeline verified!")


if __name__ == "__main__":
    test_data_pipeline_end_to_end()
