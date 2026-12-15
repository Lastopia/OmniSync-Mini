"""OmniSync-Mini 一键训练入口脚本。

用法示例：
1. 本地零下载烟雾测试（验证全链路 + 断点续训）：
   python scripts/train.py --config configs/local_debug.yaml --synthetic-smoke
2. 真实数据集预训练 / Colab A100 消融实验：
   python scripts/train.py --config configs/colab_stage1_align.yaml --manifest data_cache/train.jsonl
   python scripts/train.py --config configs/colab_stage1_align.yaml --manifest data_cache/train.jsonl --connector mlp --no-interleave
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnisync.data import AudioVideoProcessor, DynamicModalitySampler, OmniCollator, OmniDataset
from omnisync.engine import OmniTrainer
from omnisync.models import OmniSyncModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OmniSync-Mini Multimodal Pre-training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--manifest", type=str, default=None, help="Path to JSONL training manifest")
    # 命令行消融实验快捷覆盖开关（无需频繁复制 YAML）
    parser.add_argument("--connector", type=str, default=None, choices=["mlp", "perceiver", "gated_fusion"])
    parser.add_argument("--no-interleave", action="store_true", help="Ablation: disable frame-level time interleaving")
    parser.add_argument("--no-tmrope", action="store_true", help="Ablation: disable lightweight TMRoPE")
    parser.add_argument("--no-contrastive", action="store_true", help="Ablation: disable InfoNCE loss")
    parser.add_argument("--sampling", type=str, default=None, choices=["static", "dynamic_temperature"])
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override training.grad_accum_steps")
    parser.add_argument("--output-dir", type=str, default=None, help="Override checkpoint output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 应用命令行消融覆盖开关
    if args.connector:
        cfg["model"]["connector_type"] = args.connector
    if args.no_interleave:
        cfg["model"]["use_time_interleave"] = False
    if args.no_tmrope:
        cfg["model"]["use_tmrope"] = False
    if args.no_contrastive:
        cfg.setdefault("loss", {})["use_contrastive"] = False
    if args.sampling:
        cfg.setdefault("data", {})["sampling_strategy"] = args.sampling
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps
    if args.grad_accum is not None:
        cfg["training"]["grad_accum_steps"] = args.grad_accum
    if args.output_dir:
        cfg["training"]["output_dir"] = args.output_dir

    torch.manual_seed(int(cfg.get("seed", 42)))

    if not args.manifest:
        raise ValueError("Please provide --manifest <path/to/train.jsonl>. You can generate a demo dataset with scripts/prepare_demo_data.py")

    print(f"[Config] Experiment: {cfg.get('experiment_name')} | Connector: {cfg['model']['connector_type']} "
          f"| Interleave: {cfg['model'].get('use_time_interleave')} | TMRoPE: {cfg['model'].get('use_tmrope')}")

    # 1. 构建 Tokenizer、媒体预处理器与混合数据集
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["llm_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dcfg = cfg.get("data", {})
    image_size = 384 if "384" in cfg["model"]["vision_encoder_name"] else 224
    processor = AudioVideoProcessor(
        fps=float(dcfg.get("fps", 1.0)),
        max_seconds=int(dcfg.get("max_video_seconds", 16)),
        image_size=image_size,
    )
    dataset = OmniDataset(args.manifest, processor=processor, tokenizer=tokenizer)

    # 2. 构建动态模态温度采样器与 DataLoader
    tcfg = cfg["training"]
    total_micro_batches = int(tcfg["max_steps"]) * int(tcfg.get("grad_accum_steps", 1)) + 20
    sampler = DynamicModalitySampler(
        modality_indices=dataset.modality_indices,
        batch_size=int(tcfg["batch_size"]),
        num_batches=total_micro_batches,
        strategy=dcfg.get("sampling_strategy", "dynamic_temperature"),
        init_weights=dcfg.get("init_modality_weights"),
        seed=int(cfg.get("seed", 42)),
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=OmniCollator(pad_token_id=tokenizer.pad_token_id),
        num_workers=0,
    )

    # 3. 加载模型并启动 OmniTrainer
    model = OmniSyncModel.from_config(cfg)
    trainer = OmniTrainer(model=model, train_loader=loader, cfg=cfg, sampler=sampler)
    result = trainer.train()
    print(f"[Done] Training finished! Final checkpoint: {result['final_checkpoint']} | Skipped spikes: {result['skipped_spikes']}")


if __name__ == "__main__":
    main()
