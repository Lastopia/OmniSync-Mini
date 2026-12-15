"""真实公开多模态数据集一键拉取与清洗脚本（Flickr8k + AudioCaps + AVQA）。

数据源（均免审核、支持按需轻量拉取，无需下载几十 GB 整包）：
1. image_text -> jxie/flickr8k       （真实自然图像 + 人工标注描述）
2. audio_text -> OpenSound/AudioCaps （真实环境音频 + 自然语言音频描述）
3. av_text    -> juyil/AVQA-videos   （真实带音轨 MP4 视频 + 音视频联合问答 AVQA）

用法示例：
  # 本地快速验证（每模态拉 5 条，约 10MB，几十秒完成）：
  python scripts/download_real_data.py --out-dir data_cache/real_mini --num-image 5 --num-audio 5 --num-av 5

  # Google Colab 正式预训练与消融实验（例如拉取 6000 条真实混合数据）：
  python scripts/download_real_data.py --out-dir data_cache/real_6k --num-image 2500 --num-audio 1500 --num-av 2000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List

import av
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, hf_hub_download

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class RealDataDownloader:
    """将三大公开多模态数据集清洗并统一成 OmniSync-Mini 标准 JSONL 清单。"""

    def __init__(self, out_dir: str | Path, val_ratio: float = 0.15, seed: int = 42) -> None:
        self.out_dir = Path(out_dir)
        self.img_dir = self.out_dir / "images"
        self.aud_dir = self.out_dir / "audios"
        self.vid_dir = self.out_dir / "videos"
        for d in (self.img_dir, self.aud_dir, self.vid_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.val_ratio = val_ratio
        self.rng = random.Random(seed)

    def download_flickr8k(self, num_samples: int, split: str = "train") -> List[Dict[str, Any]]:
        """Step 1: 流式拉取 jxie/flickr8k 图文样本。"""
        if num_samples <= 0:
            return []
        print(f"[1/3] Streaming {num_samples} image_text samples from jxie/flickr8k ({split})...")
        ds = load_dataset("jxie/flickr8k", split=split, streaming=True)
        records: List[Dict[str, Any]] = []
        prompts = [
            "Describe what you see in this image.",
            "Provide a concise caption for this photo.",
            "What is happening in this picture?",
        ]

        for idx, row in enumerate(ds):
            if len(records) >= num_samples:
                break
            try:
                img = row["image"].convert("RGB")
                caption = (row.get("caption_0") or row.get("caption_1") or "").strip()
                if not caption:
                    continue
                img_path = self.img_dir / f"flickr_{split}_{idx:06d}.jpg"
                img.save(img_path, format="JPEG", quality=90)
                records.append({
                    "id": f"flickr_{split}_{idx:06d}",
                    "modality": "image_text",
                    "image": str(img_path.resolve()),
                    "prompt": prompts[idx % len(prompts)],
                    "response": caption,
                })
            except Exception as exc:
                print(f"  [Skip] flickr idx={idx}: {exc}")
        print(f"  -> Saved {len(records)} image_text samples.")
        return records

    def download_audiocaps(self, num_samples: int, split: str = "train") -> List[Dict[str, Any]]:
        """Step 2: 流式拉取 OpenSound/AudioCaps 音频样本（直接写原始音频字节，交由 PyAV 解码）。"""
        if num_samples <= 0:
            return []
        print(f"[2/3] Streaming {num_samples} audio_text samples from OpenSound/AudioCaps ({split})...")
        ds = load_dataset("OpenSound/AudioCaps", split=split, streaming=True)
        # 关闭自动解码，避免依赖外部 torchcodec/soundfile，直接保存原始音频文件
        ds = ds.cast_column("audio", Audio(decode=False))
        records: List[Dict[str, Any]] = []
        prompts = [
            "Describe the sounds you hear in this audio clip.",
            "What is happening in this audio recording?",
            "Listen carefully and caption this sound.",
        ]

        for idx, row in enumerate(ds):
            if len(records) >= num_samples:
                break
            try:
                caption = str(row.get("caption", "")).strip()
                audio_info = row.get("audio") or {}
                raw_bytes = audio_info.get("bytes")
                orig_path = audio_info.get("path") or "clip.wav"
                if not caption or not raw_bytes:
                    continue

                ext = Path(orig_path).suffix.lower() or ".wav"
                aud_path = self.aud_dir / f"audiocaps_{split}_{idx:06d}{ext}"
                aud_path.write_bytes(raw_bytes)

                # 快速校验音频可被 PyAV 正常打开
                with av.open(str(aud_path)) as c:
                    if not c.streams.audio:
                        aud_path.unlink(missing_ok=True)
                        continue

                records.append({
                    "id": f"audiocaps_{split}_{idx:06d}",
                    "modality": "audio_text",
                    "audio": str(aud_path.resolve()),
                    "prompt": prompts[idx % len(prompts)],
                    "response": caption,
                })
            except Exception as exc:
                print(f"  [Skip] audiocaps idx={idx}: {exc}")
        print(f"  -> Saved {len(records)} audio_text samples.")
        return records

    def download_avqa(self, num_samples: int, split: str = "train") -> List[Dict[str, Any]]:
        """Step 3: 按需拉取 juyil/AVQA-videos 真实带声 MP4 与音视频问答（只下载所需视频文件）。"""
        if num_samples <= 0:
            return []
        print(f"[3/3] Downloading {num_samples} av_text samples from juyil/AVQA-videos ({split})...")
        qa_filename = "train_qa.json" if split == "train" else "val_qa.json"
        qa_local = hf_hub_download(repo_id="juyil/AVQA-videos", filename=qa_filename, repo_type="dataset")
        qa_items = json.loads(Path(qa_local).read_text(encoding="utf-8"))

        # 先列出仓库实际存在的视频文件集合，彻底避免无效 404 请求（Colab 批量拉取提速 10 倍）
        existing_files = set(HfApi().list_repo_files("juyil/AVQA-videos", repo_type="dataset"))
        qa_items = [
            it for it in qa_items
            if it.get("video_name") and (
                f"videos/{it['video_name']}.mp4" in existing_files or f"videos/{it['video_name']}" in existing_files
            )
        ]
        self.rng.shuffle(qa_items)

        records: List[Dict[str, Any]] = []
        for idx, item in enumerate(qa_items):
            if len(records) >= num_samples:
                break
            video_name = item.get("video_name")
            question = str(item.get("question_text", "")).strip()
            choices = item.get("multi_choice") or []
            ans_idx = item.get("answer")
            if not video_name or not question or not isinstance(ans_idx, int) or not (0 <= ans_idx < len(choices)):
                continue

            answer_text = str(choices[ans_idx]).strip()
            remote_vid = f"videos/{video_name}.mp4" if not video_name.endswith(".mp4") else f"videos/{video_name}"
            local_vid = self.vid_dir / Path(remote_vid).name

            try:
                if not local_vid.exists():
                    cached = hf_hub_download(repo_id="juyil/AVQA-videos", filename=remote_vid, repo_type="dataset")
                    shutil.copyfile(cached, local_vid)

                # 严格数据清洗：确认该 MP4 同时包含可解码的视频流和音频流
                with av.open(str(local_vid)) as c:
                    if not c.streams.video or not c.streams.audio:
                        local_vid.unlink(missing_ok=True)
                        continue

                choices_str = "; ".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))
                prompt = f"{question} Options: {choices_str}"
                response = f"The correct answer is ({chr(65 + ans_idx)}) {answer_text}."

                records.append({
                    "id": f"avqa_{item.get('id', idx)}",
                    "modality": "av_text",
                    "video": str(local_vid.resolve()),
                    "prompt": prompt,
                    "response": response,
                })
            except Exception as exc:
                # 跳过缺失或损坏视频，保证数据洁净
                print(f"  [Skip] avqa {video_name}: {str(exc)[:100]}")

        print(f"  -> Saved {len(records)} av_text samples.")
        return records

    def run(self, num_image: int, num_audio: int, num_av: int) -> None:
        """总入口：分别拉取三模态真数据，按比例切分并写入 train.jsonl 与 val.jsonl。"""
        all_train: List[Dict[str, Any]] = []
        all_val: List[Dict[str, Any]] = []

        for bucket in (
            self.download_flickr8k(num_image, split="train"),
            self.download_audiocaps(num_audio, split="train"),
            self.download_avqa(num_av, split="train"),
        ):
            if not bucket:
                continue
            self.rng.shuffle(bucket)
            n_val = max(1, int(round(len(bucket) * self.val_ratio))) if len(bucket) >= 2 else 0
            all_val.extend(bucket[:n_val])
            all_train.extend(bucket[n_val:])

        self.rng.shuffle(all_train)
        self.rng.shuffle(all_val)

        train_path = self.out_dir / "train.jsonl"
        val_path = self.out_dir / "val.jsonl"
        train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_train) + "\n", encoding="utf-8")
        val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_val) + "\n", encoding="utf-8")

        print(f"\n[DONE] Real multimodal dataset ready in: {self.out_dir.resolve()}")
        print(f"  train.jsonl: {len(all_train)} samples")
        print(f"  val.jsonl:   {len(all_val)} samples")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real Flickr8k + AudioCaps + AVQA multimodal subset")
    parser.add_argument("--out-dir", type=str, default="data_cache/real_mini")
    parser.add_argument("--num-image", type=int, default=5)
    parser.add_argument("--num-audio", type=int, default=5)
    parser.add_argument("--num-av", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RealDataDownloader(out_dir=args.out_dir, val_ratio=args.val_ratio, seed=args.seed).run(
        num_image=args.num_image,
        num_audio=args.num_audio,
        num_av=args.num_av,
    )


if __name__ == "__main__":
    main()
