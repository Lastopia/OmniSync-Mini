"""动态模态温度采样器（DynamicModalitySampler）。

针对 JD 第 4 条「多模态预训练数据配比与动态调度，解决模态数据不均衡」：
1. 采用 Modality-Homogeneous Batching（同模态组 Batch），杜绝混批导致的大量全零模态 Padding 浪费。
2. 支持两种可消融策略：
   - static: 固定初始配比（消融基线）；
   - dynamic_temperature: 实时跟踪各模态 EMA Loss，按温度 Softmax 自动上采样收敛较慢/难度更高的模态
     （如音频或音视频模态），并设置 min_prob 保底防止优势模态被饿死。
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterator, List, Optional

from torch.utils.data import Sampler


class DynamicModalitySampler(Sampler[List[int]]):
    """按模态动态调节采样配比的 BatchSampler。"""

    def __init__(
        self,
        modality_indices: Dict[str, List[int]],
        batch_size: int,
        num_batches: int,
        strategy: str = "dynamic_temperature",
        init_weights: Optional[Dict[str, float]] = None,
        temperature: float = 1.0,
        min_prob: float = 0.15,
        ema_decay: float = 0.9,
        seed: int = 42,
    ) -> None:
        # 只保留实际有样本的非空模态
        self.modality_indices = {m: list(idxs) for m, idxs in modality_indices.items() if len(idxs) > 0}
        if not self.modality_indices:
            raise ValueError("All modality buckets are empty!")

        self.modalities = list(self.modality_indices.keys())
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.strategy = strategy.lower()
        self.temperature = max(1e-3, temperature)
        self.min_prob = min(min_prob, 1.0 / len(self.modalities))
        self.ema_decay = ema_decay
        self.rng = random.Random(seed)

        # 初始静态权重归一化
        raw_w = {m: (init_weights or {}).get(m, 1.0) for m in self.modalities}
        total_w = sum(raw_w.values())
        self.static_probs: Dict[str, float] = {m: raw_w[m] / total_w for m in self.modalities}

        # 动态状态：各模态的 EMA Loss（初始化为 None，待首次观测后激活）
        self.modality_ema_loss: Dict[str, Optional[float]] = {m: None for m in self.modalities}

    def update_modality_loss(self, modality: str, loss_value: float) -> None:
        """Step 1: 训练循环每完成一个 Batch，回调更新该模态的滑动平均 Loss。"""
        if modality not in self.modality_ema_loss or not math.isfinite(loss_value):
            return
        prev = self.modality_ema_loss[modality]
        if prev is None:
            self.modality_ema_loss[modality] = float(loss_value)
        else:
            self.modality_ema_loss[modality] = self.ema_decay * prev + (1.0 - self.ema_decay) * float(loss_value)

    def get_sampling_probs(self) -> Dict[str, float]:
        """Step 2: 计算当前步各模态的采样概率分布。"""
        # 静态策略，或动态策略尚未收集齐各模态的初始 Loss 时，退回静态初始配比
        if self.strategy == "static" or any(v is None for v in self.modality_ema_loss.values()):
            return dict(self.static_probs)

        # 动态温度 Softmax：Loss 越高的模态（收敛慢/更难），获得更高的补采概率
        losses = {m: float(self.modality_ema_loss[m]) for m in self.modalities}  # type: ignore[arg-type]
        max_loss = max(losses.values())
        exps = {m: math.exp((val - max_loss) / self.temperature) for m, val in losses.items()}
        exp_sum = sum(exps.values())
        raw_probs = {m: exps[m] / exp_sum for m in self.modalities}

        # 保底混合：p_final = min_prob + (1 - K * min_prob) * p_raw，防止任意模态饿死
        num_m = len(self.modalities)
        free_mass = 1.0 - num_m * self.min_prob
        return {m: self.min_prob + free_mass * raw_probs[m] for m in self.modalities}

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        """Step 3: 逐 Batch 采样同模态样本索引列表。"""
        for _ in range(self.num_batches):
            probs_dict = self.get_sampling_probs()
            weights = [probs_dict[m] for m in self.modalities]
            chosen_mod = self.rng.choices(self.modalities, weights=weights, k=1)[0]

            pool = self.modality_indices[chosen_mod]
            if len(pool) >= self.batch_size:
                batch_indices = self.rng.sample(pool, k=self.batch_size)
            else:
                # 当某个稀缺模态（如音视频）样本数小于 batch_size 时，自动有放回上采样
                batch_indices = self.rng.choices(pool, k=self.batch_size)
            yield batch_indices
