"""统一多模态数据集（OmniDataset）与批处理对齐器（OmniCollator）。

支持三种异构模态混合管理：
- image_text: 纯图文样本
- audio_text: 纯音文样本
- av_text:    音视频-文本联合样本

关键工程设计：
1. 自动构建按模态分桶的索引表 `modality_indices`，无缝对接动态模态采样器。
2. 对话标签掩码（Label Masking）：Prompt 部分的 labels 全部置 -100，仅在 Response 处计算自回归 Loss。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from torch.utils.data import Dataset

from .av_processor import AudioVideoProcessor


class OmniDataset(Dataset):
    """统一多模态数据集流程对象。"""

    VALID_MODALITIES = ("image_text", "audio_text", "av_text")

    def __init__(
        self,
        source: Union[str, Path, List[Dict[str, Any]]],
        processor: AudioVideoProcessor,
        tokenizer: Any,
        max_text_len: int = 256,
    ) -> None:
        # 身份配置属性
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.records: List[Dict[str, Any]] = self._load_records(source)

        # 按模态分桶记录样本索引，供 DynamicModalitySampler 动态调度
        self.modality_indices: Dict[str, List[int]] = {m: [] for m in self.VALID_MODALITIES}
        for idx, rec in enumerate(self.records):
            mod = rec["modality"]
            if mod not in self.modality_indices:
                raise ValueError(f"Unknown modality '{mod}' at index {idx}. Expected one of {self.VALID_MODALITIES}.")
            self.modality_indices[mod].append(idx)

    def _load_records(self, source: Union[str, Path, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        if isinstance(source, list):
            return source
        path = Path(source)
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def __len__(self) -> int:
        return len(self.records)

    def tokenize_conversation(self, prompt: str, response: str) -> Dict[str, torch.Tensor]:
        """Step 1: 将 Prompt 与 Response 拼接编码，并把 Prompt 区域的 labels 设为 -100。"""
        prompt_text = f"User: {prompt}\nAssistant: "
        eos = getattr(self.tokenizer, "eos_token", "") or ""
        response_text = f"{response}{eos}"

        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=True)
        resp_ids = self.tokenizer.encode(response_text, add_special_tokens=False)

        input_ids = (prompt_ids + resp_ids)[: self.max_text_len]
        # 仅在模型回答（Response）位置计算交叉熵 Loss，忽略 Prompt 位置
        labels = ([-100] * len(prompt_ids) + resp_ids)[: self.max_text_len]
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Step 2: 按样本模态执行媒体解码 + 文本编码，返回统一结构字典。"""
        rec = self.records[idx]
        modality = rec["modality"]

        if modality == "av_text":
            media = self.processor.process_video(rec["video"])
        elif modality == "image_text":
            media = self.processor.process_image(rec["image"])
        elif modality == "audio_text":
            media = self.processor.process_audio(rec["audio"])
        else:
            raise ValueError(f"Unsupported modality: {modality}")

        text_out = self.tokenize_conversation(rec["prompt"], rec["response"])
        return {
            "id": rec.get("id", str(idx)),
            "modality": modality,
            "pixel_values": media["pixel_values"],
            "audio_features": media["audio_features"],
            "num_seconds": media["num_seconds"],
            **text_out,
        }


class OmniCollator:
    """将同模态 Batch 内的变长文本与变长视频帧对齐打包，直接输出模型 forward 所需字典。"""

    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        bsz = len(batch)
        modality = batch[0]["modality"]

        # 1. 文本序列右填充对齐
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = item["input_ids"].shape[0]
            input_ids[i, :seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = item["attention_mask"]
            labels[i, :seq_len] = item["labels"]

        # 2. 视觉帧序列对齐（不同视频时长 T 可能不同，按 Batch 内最大 T 补零）
        has_vision = any(item["pixel_values"] is not None for item in batch)
        pixel_values: Optional[torch.Tensor] = None
        if has_vision:
            first_v = next(item["pixel_values"] for item in batch if item["pixel_values"] is not None)
            max_t = max(item["pixel_values"].shape[0] for item in batch if item["pixel_values"] is not None)
            _, c, h, w = first_v.shape
            pixel_values = torch.zeros((bsz, max_t, c, h, w), dtype=first_v.dtype)
            for i, item in enumerate(batch):
                if item["pixel_values"] is not None:
                    t_i = item["pixel_values"].shape[0]
                    pixel_values[i, :t_i] = item["pixel_values"]

        # 3. 音频 Whisper 频谱堆叠（均已对齐到 [80, 3000]）
        has_audio = any(item["audio_features"] is not None for item in batch)
        audio_features: Optional[torch.Tensor] = None
        if has_audio:
            first_a = next(item["audio_features"] for item in batch if item["audio_features"] is not None)
            audio_features = torch.zeros((bsz, *first_a.shape), dtype=first_a.dtype)
            for i, item in enumerate(batch):
                if item["audio_features"] is not None:
                    audio_features[i] = item["audio_features"]

        num_seconds = max(item["num_seconds"] for item in batch)
        valid_seconds = torch.tensor([item["num_seconds"] for item in batch], dtype=torch.long)

        return {
            "modality": modality,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "audio_features": audio_features,
            "num_seconds": num_seconds,
            "valid_seconds": valid_seconds,
        }
