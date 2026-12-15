"""OmniSync-Mini 本地 RTX 3070 Ti 交互式音视频演示界面（Gradio）。

运行方式（需先安装 gradio: pip install gradio）：
    python demo/app.py --config configs/local_debug.yaml --checkpoint outputs/local_debug/final/checkpoint.pt

功能：
- 上传任意 .mp4 视频，输入问题，实时展示模型对画面 + 声音的联合回答；
- 同步计算并显示该视频的「视觉-音频共享隐空间余弦对齐度」，直观呈现 Omni 对齐效果。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnisync.data import AudioVideoProcessor
from omnisync.models import OmniSyncModel


class OmniDemoApp:
    """本地交互式推理演示流程对象。"""

    def __init__(self, config_path: str, checkpoint_path: Optional[str] = None) -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["model"]["llm_name"])
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        image_size = 384 if "384" in self.cfg["model"]["vision_encoder_name"] else 224
        self.processor = AudioVideoProcessor(fps=1.0, max_seconds=12, image_size=image_size)
        self.model = OmniSyncModel.from_config(self.cfg)

        if checkpoint_path and Path(checkpoint_path).exists():
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(payload["trainable_state_dict"], strict=False)
            print(f"[Demo] Loaded checkpoint: {checkpoint_path}")

        self.model = self.model.to(device=self.device, dtype=self.dtype).eval()

    @torch.no_grad()
    def predict(self, video_path: str, prompt: str, max_new_tokens: int = 96) -> tuple[str, str]:
        if not video_path:
            return "请先上传一段带声音的视频（.mp4）。", "N/A"

        media = self.processor.process_video(video_path)
        pixel_values = media["pixel_values"].unsqueeze(0).to(device=self.device, dtype=self.dtype)
        audio_features = media["audio_features"].unsqueeze(0).to(device=self.device, dtype=self.dtype)
        num_sec = media["num_seconds"]

        # 1. 计算共享隐空间视听余弦相似度
        v_feats = self.model.encode_vision(pixel_values)
        a_feats = self.model.encode_audio(audio_features, num_seconds=num_sec)
        proj = self.model.project_and_fuse(v_feats, a_feats)
        cos_sim = float(F.cosine_similarity(proj["vision_embed"].float(), proj["audio_embed"].float()).item())

        # 2. 生成多模态联合回答
        text = f"User: {prompt}\nAssistant: "
        enc = self.tokenizer(text, return_tensors="pt").to(self.device)
        gen_ids = self.model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            pixel_values=pixel_values,
            audio_features=audio_features,
            num_seconds=num_sec,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        answer = self.tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        align_info = f"有效对齐时长: {num_sec}s | 共享隐空间视听余弦相似度: {cos_sim:.4f}"
        return answer, align_info

    def launch(self) -> None:
        import gradio as gr

        with gr.Blocks(title="OmniSync-Mini Audio-Visual Demo") as demo:
            gr.Markdown("# OmniSync-Mini：音视频-文本全模态联合理解演示")
            with gr.Row():
                video_in = gr.Video(label="上传音视频片段 (.mp4)")
                with gr.Column():
                    prompt_in = gr.Textbox(
                        label="提问 Prompt",
                        value="Describe both what you see and what you hear in this video.",
                    )
                    btn = gr.Button("开始音画联合推理", variant="primary")
                    answer_out = gr.Textbox(label="模型回答", lines=5)
                    align_out = gr.Textbox(label="隐空间视听对齐诊断")
            btn.click(fn=self.predict, inputs=[video_in, prompt_in], outputs=[answer_out, align_out])
        demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/local_debug.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()
    OmniDemoApp(args.config, args.checkpoint).launch()
