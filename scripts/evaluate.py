"""OmniSync-Mini 一键评测与消融报告生成脚本。

用法示例（单模型评测，导出 CKA/Modality Gap/Recall@1 与 PCA 热力图）：
    python scripts/evaluate.py \
      --config configs/colab_stage1_align.yaml \
      --manifest /content/data_cache/real_5k/val.jsonl \
      --checkpoint /content/drive/MyDrive/OmniSync-Mini/checkpoints/exp1_gated_interleave_dyn/final/checkpoint.pt \
      --connector gated_fusion \
      --name "Exp3: GatedFusion + Interleave + TMRoPE + DynSample + InfoNCE" \
      --out-dir /content/drive/MyDrive/OmniSync-Mini/eval_results/exp3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnisync.data import AudioVideoProcessor, DynamicModalitySampler, OmniCollator, OmniDataset
from omnisync.eval import OmniEvaluator
from omnisync.models import OmniSyncModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OmniSync-Mini checkpoint and export alignment metrics")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--name", type=str, default="OmniSync-Mini")
    parser.add_argument("--connector", type=str, default=None, choices=["mlp", "perceiver", "gated_fusion"])
    parser.add_argument("--no-interleave", action="store_true")
    parser.add_argument("--no-tmrope", action="store_true")
    parser.add_argument("--out-dir", type=str, default="./outputs/eval")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.connector:
        cfg["model"]["connector_type"] = args.connector
    if args.no_interleave:
        cfg["model"]["use_time_interleave"] = False
    if args.no_tmrope:
        cfg["model"]["use_tmrope"] = False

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
    val_ds = OmniDataset(args.manifest, processor=processor, tokenizer=tokenizer)

    # 按模态分批遍历验证集（避免跨模态混批）
    bsz = int(cfg["training"].get("batch_size", 2))
    val_batches = []
    for mod, idxs in val_ds.modality_indices.items():
        for i in range(0, len(idxs), bsz):
            val_batches.append(idxs[i : i + bsz])

    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_batches,
        collate_fn=OmniCollator(pad_token_id=tokenizer.pad_token_id),
        num_workers=0,
    )

    model = OmniSyncModel.from_config(cfg)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["trainable_state_dict"], strict=False)
    print(f"[Eval] Loaded checkpoint: {args.checkpoint} (step={payload.get('global_step')})")

    evaluator = OmniEvaluator(model=model, output_dir=args.out_dir)
    summary = evaluator.evaluate_loader(val_loader, precision=cfg["training"].get("precision", "bf16"))
    summary["name"] = args.name

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md_table = OmniEvaluator.format_markdown_table([summary])
    (out_dir / "report.md").write_text(md_table + "\n", encoding="utf-8")
    print("\n=== Evaluation Summary ===")
    print(md_table)
    print(f"\n[Saved] metrics.json & alignment plot -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
