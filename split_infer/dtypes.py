"""精度（dtype）定义与“同一请求不得混用精度”的守卫。"""

from __future__ import annotations

import numpy as np

# 支持的请求级精度。一个请求内所有张量（输入、中间激活、参数）都必须是它。
DTYPES: dict[str, np.dtype] = {
    "fp32": np.dtype(np.float32),
    "fp16": np.dtype(np.float16),
}


class PrecisionMixError(RuntimeError):
    """同一请求链路中出现了两种不同精度。"""


def dtype_of(name: str) -> np.dtype:
    return DTYPES[name]


def itemsize(name: str) -> int:
    return DTYPES[name].itemsize


# numpy/torch dtype 名 -> 逻辑精度名，供守卫把实际张量折算成逻辑精度
_DTYPE_NAME_TO_PRECISION = {dt.name: name for name, dt in DTYPES.items()}
# torch 的 fp16 在 numpy 侧同样叫 float16；torch.float32 名为 float32，天然对齐
_DTYPE_NAME_TO_PRECISION["torch.float16"] = "fp16"
_DTYPE_NAME_TO_PRECISION["torch.float32"] = "fp32"


def precision_of_dtype_name(dtype_name: str) -> str:
    if dtype_name in DTYPES:  # 已经是逻辑名
        return dtype_name
    if dtype_name not in _DTYPE_NAME_TO_PRECISION:
        raise PrecisionMixError(f"未知/不支持的 dtype：{dtype_name!r}")
    return _DTYPE_NAME_TO_PRECISION[dtype_name]


def ensure_same_precision(request_dtype: str, **tensors) -> None:
    """检查参与一次阶段计算的所有张量精度都等于请求精度。

    tensors 以 ``名字=精度名`` 的形式传入（后端把各自张量类型折算成精度名）。
    任何不一致都抛 :class:`PrecisionMixError`，让“选择不可混用”成为可测试的硬约束。
    """
    mismatches = [
        f"{name} 是 {actual!r}，请求要求 {request_dtype!r}"
        for name, actual in tensors.items()
        if precision_of_dtype_name(actual) != request_dtype
    ]
    if mismatches:
        raise PrecisionMixError("检测到混用精度：" + "；".join(mismatches))
