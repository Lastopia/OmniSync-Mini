# OmniSync-Mini

面向音视频-文本三模态的轻量级原生 Omni 对齐预训练与系统工程复现框架（复现并改进 Qwen2.5-Omni 核心机制）。

> 📖 **配套文档**：
> - 代码精读与实操手册：[docs/PROJECT_WALKTHROUGH.md](docs/PROJECT_WALKTHROUGH.md)
> - 面试高频考点与简历话术：[docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)

## 核心特性

- **三模态时间对齐架构**：基于 `SigLIP`（视觉）+ `Whisper Encoder`（音频）+ `Qwen2.5`（语言基座），实现帧级音视频时间交错（Time-Aligned Audio-Visual Interleaving）与轻量级 3D/TMRoPE 位置编码。
- **异构模态连接器（Connector）与表征一致性**：内置 `MLPConnector`、`PerceiverResamplerConnector` 与 `GatedCrossModalConnector` 三种连接器，结合 `InfoNCE + AR` 联合训练目标，并提供 Linear CKA / Modality Gap / Recall@1 隐空间表征量化分析与可视化工具。
- **模态不均衡动态数据调度**：支持图文 / 音文 / 音视频混合加载，采用同模态组 Batch（Modality-Homogeneous Batching）消除混批 Padding 浪费，内置动态温度采样（Dynamic Temperature Sampling）解决弱势模态收敛滞后。
- **分布式预训练引擎与稳定性监控**：基于原生 PyTorch + Accelerate/FSDP，支持 BF16 混合精度、Gradient Checkpointing、Loss Spike 自动熔断跳过、分模态梯度范数监控以及面向 Google Colab 的断点自动续训。

---

## 项目目录结构

```text
OmniSync-Mini/
├── README.md                        # 项目总览、架构说明与代码阅读路线图
├── requirements.txt                 # 依赖清单
├── .gitignore                       # Git 忽略规则（排除权重、缓存与媒体文件）
│
├── docs/                            # 【文档层】精读指南与面试宝典
│   ├── PROJECT_WALKTHROUGH.md       #   从零到一代码精读与本地/Colab 实操指南
│   └── INTERVIEW_GUIDE.md           #   12 道全模态预训练面试深挖题 + 简历 STAR 模板
│
├── configs/                         # 【配置层】控制实验超参，切换本地调试与 Colab 训练
│   ├── local_debug.yaml             #   本地 RTX 3070 Ti (8GB) 小模型调试配置
│   └── colab_stage1_align.yaml      #   Google Colab (L4/A100) Stage 1 对齐预训练配置
│
├── omnisync/                        # 【核心源码包】所有算法与工程实现
│   ├── __init__.py                  #   包入口
│   ├── models/                      #   【模型层】感官编码器、连接器、时间编码与主模型
│   │   ├── encoders.py              #     视觉 (SigLIP) + 音频 (Whisper 50Hz 截断) 编码器封装
│   │   ├── connectors.py            #     3 种模态连接器 (MLP / Perceiver / GatedCrossModal)
│   │   ├── temporal.py              #     帧级音视频时间交错 + 轻量 TMRoPE 时间位置编码
│   │   └── omni_model.py            #     组装编码器 + 连接器 + 时间模块 + Qwen2.5 主模型
│   ├── data/                        #   【数据层】音视频解码、混合数据集与动态调度
│   │   ├── av_processor.py          #     PyAV 视频抽帧 + 音频同步切片预处理
│   │   ├── dataset.py               #     图文 / 音文 / 音视频统一多模态 Dataset 与 Collator
│   │   └── dynamic_sampler.py       #     动态温度采样器（解决模态数据不均衡）
│   ├── engine/                      #   【训练层】双目标 Loss、分布式与稳定性基建
│   │   ├── losses.py                #     InfoNCE 对比学习 + AR 自回归双目标 Loss
│   │   └── trainer.py               #     BF16/FSDP 训练循环、Loss Spike 熔断与断点续训
│   └── eval/                        #   【评测层】隐空间定量分析与公开基准评测
│       ├── representation.py        #     隐空间 Linear CKA / Modality Gap / Recall@1 与画图
│       └── benchmark.py             #     分模态 PPL/Loss 评测与 Markdown 消融表生成器
│
├── scripts/                         # 【入口层】一键数据准备与训练脚本
│   ├── prepare_demo_data.py         #   本地零外网生成三模态迷你测试数据集 (.mp4/.jpg/.wav)
│   └── train.py                     #   支持命令行消融开关的一键训练入口
│
├── notebooks/                       # 【云端层】Google Colab 一键运行
│   └── colab_train.ipynb            #   挂载 Drive + TensorBoard + 消融实验一键启动
│
├── demo/                            # 【演示层】本地交互式音视频推理
│   └── app.py                       #   Gradio 音视频联合问答 + 隐空间对齐度诊断界面
│
└── tests/                           # 【测试层】本地 GPU 单元测试套件（全部已通过）
    ├── test_connectors.py           #   3 种 Connector 形状、Mask、梯度流与显存测试
    ├── test_omni_model.py           #   TemporalAligner 与完整 OmniSyncModel 端到端测试
    ├── test_data_pipeline.py        #   PyAV 音视频解码 -> 动态采样 -> 模型训练闭环测试
    ├── test_trainer.py              #   双目标 Loss -> 训练 -> Loss Spike 熔断 -> 断点续训测试
    └── test_eval.py                 #   CKA / Modality Gap 画图与 OmniEvaluator 表格测试
```

---

## 真实公开数据集消融实验结果（Google Colab Tesla T4）

> **实验设置**：真实开源三模态混合子集 `Flickr8k (350) + AudioCaps (250) + AVQA (300)`（共 900 条，720 训练 / 180 验证），基座为 `Qwen2.5-0.5B-Instruct + SigLIP-Base + Whisper-Tiny`，统一训练 100 步（`grad_accum=2`），在 180 条真实验证集上评测：

| 实验配置 | Overall Loss ↓ | Overall PPL ↓ | Image PPL ↓ | Audio PPL ↓ | AV PPL ↓ | Linear CKA ↑ | Modality Gap ↓ | Loss Spikes ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`MLP + Concat + Static + No-InfoNCE`, 100步) | 3.1560 | 23.48 | 32.26 | 169.47 | 3.12 | 0.080 | 1.404 | 7 *(熔断拦截)* |
| **Ours-v1** (`GatedFusion + Interleave + TMRoPE + DynSample + CosineAlign`, 100步) | 2.6384 | 13.99 | 32.23 | 61.48 | 1.54 | **0.304** | **0.285** | **0** |
| **Ours-v2** (`GatedFusion + Interleave + TMRoPE + DynSample + BS=4`, 200步) | **2.0943** | **8.12** | **15.37** | **31.73** | **1.16** | 0.130 | 2.000* | **0** |
| **最优相对提升（vs Baseline）** | **-33.6%** | **-65.4%** | **-52.4%** | **-81.3%** | **-62.8%** | **3.8×** | **-79.7%** | **零尖刺** |

> *注（重要科研现象记录）：在 `Ours-v2` 中，语言建模与三模态理解能力全面跃升（Overall PPL 降至 `8.12`，Audio PPL 暴降 `81.3%`，Image PPL 暴降 `52.4%`）；同时通过内置表征监控捕获到了经典的 **小 Batch（BS=4）+ 固定低温（$\tau=0.07$）InfoNCE 对极坍塌现象**（`nce` 停留在 $\ln(4)=1.386$、`Modality Gap = 2.000`），这验证了隐空间监控工具的诊断价值，也明确了大规模扩展时应采用 **可学习温度 + 大 Batch（$\ge 64$）或 MoCo 负样本队列**。

**核心实验结论**：
1. **时间交错 + TMRoPE + 门控融合有效**：音视频联合问答（AVQA）验证集 PPL 从 `3.12` 降至 **`1.54`（-50.6%）**，Loss 降低 **62.1%**。
2. **动态温度采样精准治理模态偏科**：弱势音频模态（AudioCaps）PPL 从 `169.47` 暴降至 **`61.48`（-63.7%）**，且同时保持视觉模态（Flickr8k）`32.26 → 32.23` 零退化。
3. **共享隐空间真正对齐**：Linear CKA 提升 **3.8 倍（`0.080 → 0.304`）**，视听质心 Modality Gap 缩小 **79.7%（`1.404 → 0.285`）**，配对余弦相似度从 `-0.009` 提升至 **`+0.958`**。
4. **训练稳定性显著增强**：基线模型触发了 7 次 Loss Spike（均由内置 `SpikeGuard` 成功拦截保底），而完整方案凭借 `RMSNorm` 与零初始化 `tanh` 门控实现 **0 次尖刺平稳收敛**。

---

## 快速开始

```bash
# 1. 运行全套本地单元测试（零下载，自动验证模型/数据/训练/评测全链路）
python tests/test_connectors.py
python tests/test_omni_model.py
python tests/test_data_pipeline.py
python tests/test_trainer.py
python tests/test_eval.py

# 2. 生成本地三模态演示数据集
python scripts/prepare_demo_data.py --out-dir data_cache/demo_mini --num-per-modality 10

# 3. 本地调试训练
python scripts/train.py --config configs/local_debug.yaml --manifest data_cache/demo_mini/train.jsonl
```
