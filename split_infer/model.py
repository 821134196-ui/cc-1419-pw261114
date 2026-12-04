"""一个轻量 MLP，被真实地拆成两个可独立运行的阶段。

结构（小到 CPU 上能快速跑完所有请求，但足够体现激活大小随输入规模增长）::

    x [N, D0]
      -> Linear(D0, H) -> ReLU -> Linear(H, H) -> ReLU   # stage 1（边缘端）
      -> z [N, H]  （中间张量，跨“网络”传输或在目标端重算）
      -> Linear(H, H) -> ReLU -> Linear(H, D1)            # stage 2（目标端）
      -> y [N, D1]

参数在权重里只存 fp32 一份；每次请求在边界上整体 cast 到该请求选择的精度，
cast 后的整链路保持同一精度。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dtypes import DTYPES, ensure_same_precision


@dataclass(frozen=True)
class ModelConfig:
    d0: int = 32
    hidden: int = 48
    d1: int = 16


def _init_linear(rng: np.random.Generator, fan_in: int, fan_out: int) -> tuple[np.ndarray, np.ndarray]:
    # 小权重 + 固定尺度，fp16 不会溢出/全零
    w = rng.normal(0.0, 1.0 / np.sqrt(fan_in), size=(fan_in, fan_out)).astype(np.float32)
    b = rng.normal(0.0, 0.01, size=(fan_out,)).astype(np.float32)
    return w, b


class TinyMLP:
    """持有全部 fp32 参数，并能按层切分成两个阶段的参数子集。"""

    def __init__(self, config: ModelConfig | None = None, seed: int = 20261205):
        self.config = config or ModelConfig()
        rng = np.random.default_rng(seed)
        c = self.config
        self.w1, self.b1 = _init_linear(rng, c.d0, c.hidden)
        self.w2, self.b2 = _init_linear(rng, c.hidden, c.hidden)
        self.w3, self.b3 = _init_linear(rng, c.hidden, c.hidden)
        self.w4, self.b4 = _init_linear(rng, c.hidden, c.d1)

    # ---- 参数切分：目标端只需要它那一半权重 --------------------------------
    def stage1_params(self) -> dict[str, np.ndarray]:
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    def stage2_params(self) -> dict[str, np.ndarray]:
        return {"w3": self.w3, "b3": self.b3, "w4": self.w4, "b4": self.b4}

    def n_params(self) -> int:
        return sum(a.size for a in (self.w1, self.b1, self.w2, self.b2,
                                    self.w3, self.b3, self.w4, self.b4))


# ---------------------------------------------------------------------------
# 阶段算子：全部以 numpy 数组描述，按“精度名”解释 dtype。
# 后端（backends.py）复用同一套切分与形状约定，只是换执行内核。
# ---------------------------------------------------------------------------

def _cast(params: dict[str, np.ndarray], precision: str) -> dict[str, np.ndarray]:
    dtype = DTYPES[precision]
    return {k: v.astype(dtype) for k, v in params.items()}


def stage1_forward(x: np.ndarray, params: dict[str, np.ndarray], precision: str) -> np.ndarray:
    """边缘端：x(N,d0) -> 中间激活 z(N,hidden)。"""
    ensure_same_precision(precision, x=str(x.dtype), **{f"p{k}": str(v.dtype) for k, v in params.items()})
    h = (x @ params["w1"] + params["b1"]).astype(DTYPES[precision])
    np.maximum(h, 0, out=h)
    h = (h @ params["w2"] + params["b2"]).astype(DTYPES[precision])
    np.maximum(h, 0, out=h)
    return h


def stage2_forward(z: np.ndarray, params: dict[str, np.ndarray], precision: str) -> np.ndarray:
    """目标端：z(N,hidden) -> logits y(N,d1)。"""
    ensure_same_precision(precision, z=str(z.dtype), **{f"p{k}": str(v.dtype) for k, v in params.items()})
    h = (z @ params["w3"] + params["b3"]).astype(DTYPES[precision])
    np.maximum(h, 0, out=h)
    y = (h @ params["w4"] + params["b4"]).astype(DTYPES[precision])
    return y


def reference_forward(x: np.ndarray, model: TinyMLP, precision: str) -> np.ndarray:
    """整模型在同一精度下本地跑一遍，作为逐请求正确性基线。"""
    x = x.astype(DTYPES[precision])
    all_params = {**model.stage1_params(), **model.stage2_params()}
    z = stage1_forward(x, _cast(all_params, precision), precision)
    return stage2_forward(z, _cast(all_params, precision), precision)
