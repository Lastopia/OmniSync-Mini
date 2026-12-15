"""音视频同步解码与预处理流程对象（AudioVideoProcessor）。

按 Pipeline 先后顺序组织方法：
1. decode_video_frames   -> PyAV 按 1 FPS 抽取视频关键帧
2. decode_audio_waveform -> PyAV 解码音轨并重采样到 16kHz 单声道
3. preprocess_images     -> 统一缩放与 SigLIP 标准归一化 [-1, 1]
4. preprocess_audio      -> 提取 Whisper 标准 30s Log-Mel 频谱 [80, 3000]
5. process_video / process_image / process_audio -> 三种模态的一键总入口
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import av
import numpy as np
import torch
import torchaudio
from PIL import Image
from torchvision import transforms


class AudioVideoProcessor:
    """将原始 .mp4 / .jpg / .wav 文件加工为 SigLIP 与 Whisper 可直接消费的张量。"""

    WHISPER_CHUNK_SECONDS: int = 30
    WHISPER_SAMPLE_RATE: int = 16000
    WHISPER_N_FFT: int = 400
    WHISPER_HOP_LENGTH: int = 160
    WHISPER_FRAMES: int = 3000  # 30s * 16000 / 160 = 3000 Mel frames

    def __init__(
        self,
        fps: float = 1.0,
        max_seconds: int = 16,
        image_size: int = 224,
        n_mels: int = 80,
    ) -> None:
        # 身份配置属性
        self.fps = fps
        self.max_seconds = max_seconds
        self.image_size = image_size
        self.n_mels = n_mels
        self.sample_rate = self.WHISPER_SAMPLE_RATE

        # SigLIP 标准图像预处理：RGB -> Resize -> ToTensor -> Normalize(0.5, 0.5)
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        # Whisper 标准 Log-Mel 频谱变换器（离线可用，不依赖网络下载）
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.WHISPER_N_FFT,
            hop_length=self.WHISPER_HOP_LENGTH,
            n_mels=self.n_mels,
        )

    def decode_video_frames(self, video_path: Union[str, Path]) -> Tuple[List[Image.Image], int]:
        """Step 1: 使用 PyAV 按固定 fps 抽取视频帧，返回帧列表与有效秒数。"""
        frames: List[Image.Image] = []
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream found in {video_path}")
            stream = container.streams.video[0]
            time_base = float(stream.time_base) if stream.time_base else 1.0 / 30.0

            next_target_sec = 0.0
            step_sec = 1.0 / self.fps
            for frame in container.decode(stream):
                pts_sec = float(frame.pts * time_base) if frame.pts is not None else next_target_sec
                if pts_sec + 1e-4 >= next_target_sec:
                    frames.append(frame.to_image().convert("RGB"))
                    next_target_sec += step_sec
                    if len(frames) >= int(self.max_seconds * self.fps):
                        break

        if not frames:
            raise ValueError(f"Failed to decode any video frame from {video_path}")

        num_seconds = max(1, min(self.max_seconds, int(round(len(frames) / self.fps))))
        return frames, num_seconds

    def decode_audio_waveform(self, media_path: Union[str, Path]) -> Tuple[torch.Tensor, float]:
        """Step 2: 使用 PyAV 解码音轨并重采样为 16kHz 单声道波形 [num_samples]。

        若视频无音轨，返回 1 秒静音波形以保证训练流水线不中断。
        """
        chunks: List[np.ndarray] = []
        with av.open(str(media_path)) as container:
            if not container.streams.audio:
                return torch.zeros(self.sample_rate, dtype=torch.float32), 1.0

            stream = container.streams.audio[0]
            resampler = av.audio.resampler.AudioResampler(
                format="fltp",
                layout="mono",
                rate=self.sample_rate,
            )
            max_samples = self.max_seconds * self.sample_rate
            total_samples = 0

            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                    chunks.append(arr)
                    total_samples += arr.shape[0]
                if total_samples >= max_samples:
                    break

        if not chunks:
            return torch.zeros(self.sample_rate, dtype=torch.float32), 1.0

        waveform = np.concatenate(chunks, axis=0)[: self.max_seconds * self.sample_rate]
        duration_sec = max(1.0, waveform.shape[0] / float(self.sample_rate))
        return torch.from_numpy(waveform), duration_sec

    def preprocess_images(self, images: List[Image.Image]) -> torch.Tensor:
        """Step 3: 将 PIL 图像列表转为 SigLIP 标准张量 [T, 3, H, W]。"""
        tensors = [self.image_transform(img.convert("RGB")) for img in images]
        return torch.stack(tensors, dim=0)

    def preprocess_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """Step 4: 将 16kHz 波形对齐到 30s 并转为 Whisper 标准 Log-Mel 频谱 [n_mels, 3000]。"""
        target_samples = self.WHISPER_CHUNK_SECONDS * self.sample_rate
        if waveform.numel() >= target_samples:
            waveform = waveform[:target_samples]
        else:
            pad_len = target_samples - waveform.numel()
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))

        mel = self.mel_transform(waveform)  # [n_mels, ~3001]
        mel = mel[:, : self.WHISPER_FRAMES]
        if mel.shape[1] < self.WHISPER_FRAMES:
            mel = torch.nn.functional.pad(mel, (0, self.WHISPER_FRAMES - mel.shape[1]))

        # 与 OpenAI Whisper 官方一致的对数动态范围裁剪与归一化
        log_spec = torch.clamp(mel, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec

    def process_video(self, video_path: Union[str, Path]) -> Dict[str, Any]:
        """总入口（音视频）：同步提取视频帧张量、Whisper 音频频谱与对齐秒数。"""
        frames, v_sec = self.decode_video_frames(video_path)
        waveform, a_sec = self.decode_audio_waveform(video_path)
        num_seconds = max(1, min(v_sec, int(round(a_sec))))
        return {
            "pixel_values": self.preprocess_images(frames[:num_seconds]),  # [T, 3, H, W]
            "audio_features": self.preprocess_audio(waveform),            # [80, 3000]
            "num_seconds": num_seconds,
        }

    def process_image(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """总入口（纯图像）：读取单张图片并输出 [1, 3, H, W]。"""
        with Image.open(image_path) as img:
            pixel_values = self.preprocess_images([img.convert("RGB")])
        return {
            "pixel_values": pixel_values,
            "audio_features": None,
            "num_seconds": 1,
        }

    def process_audio(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        """总入口（纯音频）：解码音频文件并输出 Whisper Log-Mel 频谱 [80, 3000]。"""
        waveform, a_sec = self.decode_audio_waveform(audio_path)
        num_seconds = max(1, min(self.max_seconds, int(round(a_sec))))
        return {
            "pixel_values": None,
            "audio_features": self.preprocess_audio(waveform),
            "num_seconds": num_seconds,
        }
