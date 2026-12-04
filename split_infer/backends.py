"""阶段 2 的可插拔后端。

三种实际可运行的后端，接口完全一致（同样的阶段切分、同样的精度守卫），
只是执行内核不同：

* :class:`NumpyBackend` —— numpy einsum 内核（默认参考后端）
* :class:`TorchBackend` —— PyTorch CPU 运行时（torch 存在时可用）
* :class:`PurePyBackend` —— 纯 Python 列表运算（无第三方运行时时的第二后端）

每个后端在进入计算前都调用 :func:`ensure_same_precision`，
因此“一个请求混用两种精度”会被直接拒绝，而不是静默算错。
"""

from __future__ import annotations

import abc
from typing import Iterable

import numpy as np

from .dtypes import DTYPES, ensure_same_precision
from .model import stage2_forward


class UnavailableBackend(RuntimeError):
    """所选后端在当前环境无法处理该精度（例如老版 torch CPU 不支持 fp16 内核）。"""


class Backend(abc.ABC):
    name: str

    @staticmethod
    @abc.abstractmethod
    def available() -> bool: ...

    @abc.abstractmethod
    def stage2(self, z: np.ndarray, params: dict[str, np.ndarray], precision: str) -> np.ndarray:
        """输入/输出都是 numpy；内部实现各自不同。"""

    def reset(self) -> None:
        """释放后端持有的缓存（用于测量冷/热内存）。默认无缓存。"""

    def cached_bytes(self) -> int:
        """后端内部缓存当前占用的字节数（常驻目标端内存）。"""
        return 0


# ---------------------------------------------------------------------------
# 后端 1：numpy（einsum 内核，与模型参考实现走不同的 matmul 路径）
# ---------------------------------------------------------------------------

class NumpyBackend(Backend):
    name = "numpy"

    @staticmethod
    def available() -> bool:
        return True

    def stage2(self, z, params, precision):
        ensure_same_precision(
            precision,
            z=str(z.dtype),
            **{f"p{k}": str(v.dtype) for k, v in params.items()},
        )
        dt = DTYPES[precision]
        h = np.einsum("ni,ij->nj", z, params["w3"], dtype=np.float32).astype(dt)
        h += params["b3"]
        np.maximum(h, 0, out=h)
        y = np.einsum("ni,ij->nj", h, params["w4"], dtype=np.float32).astype(dt)
        y += params["b4"]
        return y.astype(dt, copy=False)


# ---------------------------------------------------------------------------
# 后端 2：PyTorch CPU 运行时（带参数转换缓存）
# ---------------------------------------------------------------------------

class TorchBackend(Backend):
    name = "torch"
    _TORCH = None

    @staticmethod
    def available() -> bool:
        if TorchBackend._TORCH is not None:
            return True
        try:
            import torch  # noqa: F401
        except Exception:
            return False
        TorchBackend._TORCH = torch
        try:
            torch.set_num_threads(1)  # 降低线程调度噪声，让计时更稳
        except Exception:
            pass
        return True

    def __init__(self):
        if not self.available():
            raise UnavailableBackend("torch 未安装")
        self._torch = self._TORCH
        # key: (参数对象 id, 精度) -> torch.Tensor；跨请求复用，计入目标端常驻内存
        self._cache: dict[tuple[int, str], "object"] = {}
        self._cache_bytes = 0

    def _as_tensor(self, arr: np.ndarray, precision: str, key: tuple[int, str] | None = None):
        torch = self._torch
        if key is not None and key in self._cache:
            return self._cache[key]
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if key is not None:
            self._cache[key] = t
            self._cache_bytes += t.element_size() * t.numel()
        return t

    def stage2(self, z, params, precision):
        torch = self._torch
        ensure_same_precision(
            precision,
            z=str(z.dtype),
            **{f"p{k}": str(v.dtype) for k, v in params.items()},
        )
        try:
            zt = torch.from_numpy(np.ascontiguousarray(z))
            w3 = self._as_tensor(params["w3"], precision, (id(params["w3"]), precision))
            b3 = self._as_tensor(params["b3"], precision, (id(params["b3"]), precision))
            w4 = self._as_tensor(params["w4"], precision, (id(params["w4"]), precision))
            b4 = self._as_tensor(params["b4"], precision, (id(params["b4"]), precision))
            h = torch.relu(zt @ w3 + b3)
            y = h @ w4 + b4
            out = y.detach().numpy().astype(DTYPES[precision], copy=False)
        except (RuntimeError, TypeError) as exc:  # 老版本 torch CPU 无 fp16 内核
            raise UnavailableBackend(f"torch 后端无法以 {precision} 运行：{exc}") from exc
        ensure_same_precision(precision, output=str(out.dtype))
        return out

    def reset(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    def cached_bytes(self) -> int:
        return self._cache_bytes


# ---------------------------------------------------------------------------
# 后端 3：纯 Python（无 numpy 内核依赖，作为环境受限时的第二后端/对照）
# ---------------------------------------------------------------------------

def _to_py_list(a, precision):
    dt = DTYPES[precision]
    arr = np.asarray(a)
    if arr.ndim == 1:
        return [float(v.astype(dt)) if hasattr(v, "astype") else float(dt.type(v)) for v in arr]
    return [
        [float(v.astype(dt)) if hasattr(v, "astype") else float(dt.type(v)) for v in row]
        for row in arr
    ]


def _matmul(a, b, precision):
    dt = DTYPES[precision]
    n, k = len(a), len(a[0])
    m = len(b[0])
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for p in range(k):
            aip = ai[p]
            bp = b[p]
            for j in range(m):
                oi[j] += aip * bp[j]
        for j in range(m):  # 每层结束按请求精度舍入一次，模拟硬件精度边界
            oi[j] = float(dt.type(oi[j]))
    return out


def _add_bias(a, bias, precision):
    dt = DTYPES[precision]
    return [[float(dt.type(v + bias[j])) for j, v in enumerate(row)] for row in a]


def _relu(a, precision):
    dt = DTYPES[precision]
    return [[float(dt.type(v if v > 0 else 0.0)) for v in row] for row in a]


class PurePyBackend(Backend):
    name = "purepy"

    @staticmethod
    def available() -> bool:
        return True

    def stage2(self, z, params, precision):
        # 守卫同样生效：入参必须已经是请求精度的 numpy 数组
        ensure_same_precision(
            precision,
            z=str(z.dtype),
            **{f"p{k}": str(v.dtype) for k, v in params.items()},
        )
        zl = _to_py_list(z, precision)
        w3 = _to_py_list(params["w3"], precision)
        b3 = _to_py_list(params["b3"], precision)
        w4 = _to_py_list(params["w4"], precision)
        b4 = _to_py_list(params["b4"], precision)
        h = _relu(_add_bias(_matmul(zl, w3, precision), b3, precision), precision)
        y = _add_bias(_matmul(h, w4, precision), b4, precision)
        out = np.array(y, dtype=DTYPES[precision])
        ensure_same_precision(precision, output=str(out.dtype))
        return out


def available_backends(precisions: Iterable[str] = ("fp32", "fp16")) -> list[Backend]:
    """返回在当前环境、对给定精度都能跑的后端实例，保证至少有两个。"""
    backends: list[Backend] = [NumpyBackend()]
    if TorchBackend.available():
        tb = TorchBackend()
        # 实测一下 torch 在这些精度上是否真有 CPU 内核
        works = True
        for p in precisions:
            z = np.zeros((1, 2), dtype=DTYPES[p])
            w = np.zeros((2, 2), dtype=DTYPES[p])
            b = np.zeros((2,), dtype=DTYPES[p])
            try:
                tb.stage2(np.zeros((1, 2), dtype=DTYPES[p]),
                          {"w3": w, "b3": b, "w4": w, "b4": b}, p)
            except UnavailableBackend:
                works = False
                break
        if works:
            backends.append(tb)
    backends.append(PurePyBackend())
    return backends
