# OmniSync-Mini 从零到一代码精读与实操指南

> 本指南严格按照**端到端数据流（Pipeline）先后顺序**，一步一步带你吃透 `OmniSync-Mini` 的每一行核心设计、张量维度变化，以及如何在本地 RTX 3070 Ti 和 Google Colab 上跑通训练与消融实验。

---

## 一、全局架构鸟瞰：一条数据是如何从 `.mp4` 变成回答和 Loss 的？

把整个项目想象成 **4 个职责分明的流程大类**，数据严格沿着以下 6 个阶段单向流转：

```text
阶段 0：configs/*.yaml（读配置与消融开关）
   │
   ▼
阶段 1：omnisync/data/（食材加工与动态配餐）
   ├── AudioVideoProcessor : .mp4 -> 视觉帧 [T, 3, H, W] + Whisper Log-Mel [80, 3000]
   ├── OmniDataset/Collator: 统一图文/音文/音视频，Prompt 区域 labels 掩码为 -100
   └── DynamicModalitySampler: 同模态组 Batch + 按 EMA Loss 动态温度上采样弱势模态
   │
   ▼
阶段 2：omnisync/models/encoders.py（感官特征提取）
   ├── VisionEncoderWrapper: SigLIP -> [B, T, N_v, D_v]（冻结时重写 train() 锁死 eval）
   └── AudioEncoderWrapper : Whisper -> 50Hz 按 valid_seconds 精准截断 -> [B, T, 50, D_a]
   │
   ▼
阶段 3：omnisync/models/connectors.py（异构模态翻译与融合）
   ├── MLPConnector              : 基线（相邻池化 + 2层 MLP）
   ├── PerceiverResampler        : 固定 Latent Query 压缩（196 -> 32，压缩 83.7%）
   └── GatedCrossModalConnector  : RMSNorm 对齐尺度 + 双向交叉注意力 + 零初始化 tanh 门控 + 对比嵌入
   │
   ▼
阶段 4：omnisync/models/temporal.py + omni_model.py（时间对齐与大脑前向）
   ├── TemporalAligner: 模态嵌入 + 帧级交错 [V0, A0, V1, A1...] + 轻量级 TMRoPE 时间旋转
   └── OmniSyncModel  : 拼接 [Multimodal Tokens, Text Tokens] 送入 Qwen2.5 算 lm_loss
   │
   ▼
阶段 5：omnisync/engine/（训练引擎与稳定性基建）
   ├── OmniAlignmentLoss: AR 自回归 Loss + 对称 InfoNCE 对比学习 Loss
   └── OmniTrainer      : BF16 + Accelerate/FSDP + Loss Spike 自动熔断 + 分模态 Grad Norm + 断点续训
   │
   ▼
阶段 6：omnisync/eval/ + demo/（定量评测与可视化）
   ├── RepresentationAnalyzer: Linear CKA + Modality Gap + V->A Recall@1 + PCA/热力图
   ├── OmniEvaluator         : 分模态 PPL/Loss 统计 + 一键生成 Markdown 消融对比表
   └── demo/app.py           : 本地 RTX 3070 Ti Gradio 音视频交互演示
```

---

## 二、逐模块代码精读（按顺序阅读，彻底吃透细节）

### 第 1 站：配置与消融开关（`configs/`）
- **文件**：`configs/local_debug.yaml`、`configs/colab_stage1_align.yaml`
- **为什么要双配置分离？**
  大厂预训练遵循「**本地小模型 0 成本 Debug → 云端大卡 Scaling 跑消融**」。本地 3070 Ti (8GB) 用 `Qwen2.5-0.5B + SigLIP-Base + Whisper-Tiny` 验证全链路；确认零 Bug 后，切到 Colab (L4/A100) 跑 `Qwen2.5-1.5B + SigLIP-SO400M + Whisper-Small`。
- **5 个核心消融开关**：
  1. `connector_type`: `mlp` / `perceiver` / `gated_fusion`
  2. `use_time_interleave`: `true`（帧级交错）vs `false`（传统拼接）
  3. `use_tmrope`: `true` vs `false`
  4. `use_contrastive`: `true`（AR + InfoNCE）vs `false`（纯 AR）
  5. `sampling_strategy`: `dynamic_temperature` vs `static`

---

### 第 2 站：数据管线与动态调度（`omnisync/data/`）
1. **`av_processor.py` — `AudioVideoProcessor`**
   - **视觉**：用 `PyAV` 按 `1 FPS` 抽帧，做 SigLIP 标准归一化（`mean=0.5, std=0.5`，像素映射到 `[-1, 1]`）。
   - **音频**：用 `PyAV` 解码并重采样为 `16kHz` 单声道；补齐/截断到 30 秒，经 `torchaudio.transforms.MelSpectrogram` + 对数动态范围裁剪 + `(log_spec + 4.0) / 4.0`，输出与 OpenAI Whisper 官方严格一致的 `[80, 3000]` 频谱。
   - **容错**：遇到无音轨视频自动补 1 秒全零静音，避免训练中途崩溃。
2. **`dataset.py` — `OmniDataset` & `OmniCollator`**
   - **Label Masking（重点）**：在 `tokenize_conversation()` 里，`User: <prompt>\nAssistant: ` 对应的 `labels` 全部填 `-100`，仅在模型回答（Response）位置计算交叉熵 Loss。
   - **按模态分桶**：初始化时建立 `self.modality_indices = {"image_text": [...], "audio_text": [...], "av_text": [...]}`。
3. **`dynamic_sampler.py` — `DynamicModalitySampler`**
   - **同模态组 Batch（Modality-Homogeneous Batching）**：每个 micro-batch 只抽同一模态的样本，杜绝纯图与长视频混批导致的显存空转；通过梯度累积在一次参数更新内融合多模态梯度。
   - **动态温度采样公式**：
     $$p_m^{\text{raw}} = \frac{\exp(\text{EMA\_Loss}_m / \tau)}{\sum_k \exp(\text{EMA\_Loss}_k / \tau)}, \quad p_m = p_{\min} + (1 - K \cdot p_{\min}) \cdot p_m^{\text{raw}}$$
     收敛慢、Loss 高的弱势模态（如音频）会被自动补采，同时 $p_{\min}$ 保底防止优势模态被饿死。

---

### 第 3 站：编码器与三种 Connector（`omnisync/models/encoders.py` & `connectors.py`）
1. **编码器两个防坑细节（`encoders.py`）**：
   - 冻结时必须重写 `train()` 强制 `self.encoder.eval()`，防止外层 `model.train()` 误开 Dropout 污染特征。
   - Whisper 原生输出 30s = 1500 帧（**50 Hz**），`AudioEncoderWrapper` 按 `valid_seconds * 50` 精准截断，砍掉尾部无效静音 Padding。
2. **三种 Connector 横向对比（`connectors.py`）**：
   - `MLPConnector`：1D 池化降采样 + `RMSNorm` + 两层 GELU MLP。简单收敛快，但长视频 Token 爆炸。
   - `PerceiverResamplerConnector`：用固定 `num_latents`（如 32）个可学习 Query 通过 Cross-Attention 压缩变长特征，压缩率达 **83.7%**。注意 PyTorch `MultiheadAttention` 的 `key_padding_mask` 约定 `True` 为忽略，需对 HF mask 取反 `~attention_mask.bool()`。
   - `GatedCrossModalConnector`（核心创新）：
     1. 视觉/音频先各自投影并过 `RMSNorm` 统一特征幅值；
     2. 双模态同时存在时，执行**双向 Cross-Attention（视觉查音频 + 音频查视觉）**，并用 **零初始化 `tanh(gate)`** 做残差门控（初始步输出 0 不破坏单模态对齐，且 $\tanh'(0) = 1 \neq 0$ 保证梯度畅通）；
     3. 输出 L2 归一化的 256 维 `vision_embed` / `audio_embed` 供 InfoNCE 对比学习与 CKA 分析。

---

### 第 4 站：时间交错、TMRoPE 与主模型装配（`temporal.py` & `omni_model.py`）
1. **`TemporalAligner`（`temporal.py`）**：
   - 先注入模态类型嵌入 `modality_embed`（`0=Vision, 1=Audio`）；
   - `use_time_interleave=True` 时，按秒拼成 `[V_0, A_0, V_1, A_1, ...]`，同一秒的画面与声音共享相同整数时间戳 `time_id = t`；
   - `use_tmrope=True` 时，在 FP32 精度下用 `time_ids` 对 Token 施加时间轴旋转位置编码（TMRoPE），让 LLM 注意力内积天然感知音画同步。
2. **`OmniSyncModel`（`omni_model.py`）**：
   - 严格按 6 步流水线排列：`encode_vision` → `encode_audio` → `project_and_fuse` → `align_and_merge_sequence`（多模态前缀对应 `labels` 填 `-100`）→ `forward` → `generate`。

---

### 第 5 站：双目标 Loss 与训练稳定性引擎（`omnisync/engine/`）
1. **`OmniAlignmentLoss`（`losses.py`）**：
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{AR}} + \lambda \cdot \frac{1}{2}\big(\mathcal{L}_{\text{InfoNCE}}^{V \to A} + \mathcal{L}_{\text{InfoNCE}}^{A \to V}\big)$$
   在 FP32 下算相似度矩阵除以温度 $\tau = 0.07$，防止 BF16 下溢或爆炸。
2. **`OmniTrainer`（`trainer.py`）**：
   - **Loss Spike 自动熔断**：维护最近 20 步滑动窗口，一旦当前 Batch Loss 为 `NaN/Inf` 或超过滑动均值 3 倍，立刻 `zero_grad()` 跳过该脏数据 Batch；
   - **分模态监控**：在 TensorBoard 中分别记录 `loss_by_modality/{mod}` 与 `grad_norm_by_modality/{mod}`；
   - **轻量级断点续训**：只保存 `requires_grad=True` 的可训练权重 + 优化器状态，写 `latest.json` 指针，Colab 断连后重跑自动从最新步数恢复。

---

### 第 6 站：隐空间表征定量分析与交互 Demo（`omnisync/eval/` & `demo/`）
- **`RepresentationAnalyzer`**：计算 **Linear CKA**（结构对齐度，0~1 越高越好）、**Modality Gap**（视听质心 L2 距离，越小越好）、**V→A / A→V Recall@1**，并一键导出含 PCA 2D 分布 + 余弦相似度热力图的双联分析图。
- **`OmniEvaluator`**：按模态统计验证集 Loss 与 PPL，并直接渲染出可粘贴进 README 与简历的 Markdown 消融对比表。

---

## 三、本地与 Colab 实操命令速查表

```powershell
# 1. 激活本地 research 环境并运行全部 4 套本地 GPU 单元测试（零下载，总计约 1 分钟）
conda activate research
python tests/test_connectors.py
python tests/test_omni_model.py
python tests/test_data_pipeline.py
python tests/test_trainer.py
python tests/test_eval.py

# 2. 生成本地迷你三模态数据集（含真实 .mp4 / .jpg / .wav 与 train.jsonl / val.jsonl）
python scripts/prepare_demo_data.py --out-dir data_cache/demo_mini --num-per-modality 10

# 3. 本地 RTX 3070 Ti 烟雾训练（需首次从 HuggingFace 下载 0.5B 基座权重）
python scripts/train.py --config configs/local_debug.yaml --manifest data_cache/demo_mini/train.jsonl

# 4. 启动本地 Gradio 音视频交互 Demo（需先 pip install gradio）
python demo/app.py --config configs/local_debug.yaml --checkpoint outputs/local_debug/final/checkpoint.pt
```

**上 Google Colab 跑正式消融实验**：
直接将 `OmniSync-Mini/` 上传到 Google Drive（或 push 到你的 GitHub），在 Colab 中打开 `notebooks/colab_train.ipynb`，选 A100/L4 GPU 按单元格顺序运行即可。
