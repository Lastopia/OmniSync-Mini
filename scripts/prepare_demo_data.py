"""生成本地可直接运行的混合多模态迷你数据集（train.jsonl + val.jsonl）。

用途：
1. 在本地 RTX 3070 Ti 上零外网依赖一键生成包含图文、音文、音视频三模态的标准 JSONL 数据清单；
2. 展示接入真实公开数据集（LLaVA-Pretrain / AudioCaps / AVQA）所需的统一数据结构。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image


def _make_sample_video(path: Path, seconds: int, color_rgb: tuple[int, int, int], freq_hz: float) -> None:
    with av.open(str(path), mode="w") as container:
        v_stream = container.add_stream("mpeg4", rate=4)
        v_stream.width = 160
        v_stream.height = 160
        v_stream.pix_fmt = "yuv420p"

        a_stream = container.add_stream("aac", rate=16000)
        a_stream.layout = "mono"

        for _ in range(seconds * 4):
            arr = np.zeros((160, 160, 3), dtype=np.uint8)
            arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = color_rgb
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in v_stream.encode(frame):
                container.mux(pkt)
        for pkt in v_stream.encode():
            container.mux(pkt)

        t = np.linspace(0, float(seconds), 16000 * seconds, endpoint=False, dtype=np.float32)
        wave = (0.25 * np.sin(2 * np.pi * freq_hz * t)).reshape(1, -1)
        a_frame = av.AudioFrame.from_ndarray(wave, format="fltp", layout="mono")
        a_frame.sample_rate = 16000
        for pkt in a_stream.encode(a_frame):
            container.mux(pkt)
        for pkt in a_stream.encode():
            container.mux(pkt)


def _make_sample_audio(path: Path, seconds: int, freq_hz: float) -> None:
    with av.open(str(path), mode="w") as container:
        a_stream = container.add_stream("pcm_s16le", rate=16000)
        a_stream.layout = "mono"
        t = np.linspace(0, float(seconds), 16000 * seconds, endpoint=False, dtype=np.float32)
        wave_i16 = (0.25 * np.sin(2 * np.pi * freq_hz * t) * 32767).astype(np.int16).reshape(1, -1)
        a_frame = av.AudioFrame.from_ndarray(wave_i16, format="s16", layout="mono")
        a_frame.sample_rate = 16000
        for pkt in a_stream.encode(a_frame):
            container.mux(pkt)
        for pkt in a_stream.encode():
            container.mux(pkt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local synthetic multimodal manifest for quick verification")
    parser.add_argument("--out-dir", type=str, default="data_cache/demo_mini", help="Output directory")
    parser.add_argument("--num-per-modality", type=int, default=6, help="Number of samples per modality")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    colors = [("red", (220, 40, 40)), ("green", (40, 200, 60)), ("blue", (40, 80, 220))]
    tones = [("low pitch", 261.6), ("medium pitch", 440.0), ("high pitch", 880.0)]

    records = []
    for i in range(args.num_per_modality):
        cname, rgb = colors[i % len(colors)]
        tname, freq = tones[i % len(tones)]

        # 1. 音视频样本
        mp4 = media_dir / f"av_{i:03d}.mp4"
        _make_sample_video(mp4, seconds=3, color_rgb=rgb, freq_hz=freq)
        records.append({
            "id": f"av_{i:03d}",
            "modality": "av_text",
            "video": str(mp4.resolve()),
            "prompt": "Describe both the visual color and the audio pitch in this clip.",
            "response": f"The video shows a {cname} scene accompanied by a {tname} sound.",
        })

        # 2. 纯图文样本
        jpg = media_dir / f"img_{i:03d}.jpg"
        arr = np.zeros((160, 160, 3), dtype=np.uint8)
        arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = rgb
        Image.fromarray(arr).save(jpg)
        records.append({
            "id": f"img_{i:03d}",
            "modality": "image_text",
            "image": str(jpg.resolve()),
            "prompt": "What is the dominant color in this image?",
            "response": f"The dominant color in this image is {cname}.",
        })

        # 3. 纯音文样本
        wav = media_dir / f"aud_{i:03d}.wav"
        _make_sample_audio(wav, seconds=2, freq_hz=freq)
        records.append({
            "id": f"aud_{i:03d}",
            "modality": "audio_text",
            "audio": str(wav.resolve()),
            "prompt": "Describe the pitch of this audio clip.",
            "response": f"This audio clip contains a steady {tname} tone.",
        })

    split = max(3, int(len(records) * 0.8))
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records[:split]) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records[split:]) + "\n", encoding="utf-8")
    print(f"[Done] Created {split} train samples -> {train_path}")
    print(f"[Done] Created {len(records) - split} val samples -> {val_path}")


if __name__ == "__main__":
    main()
