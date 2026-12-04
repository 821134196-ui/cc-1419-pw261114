"""两阶段拆分推理实验：边缘阶段1 + 目标端阶段2（两种后端，传输/重算两条路径）。"""

from .dtypes import DTYPES, PrecisionMixError, dtype_of, itemsize
from .model import TinyMLP, reference_forward, stage1_forward, stage2_forward
from .transport import TransferError, TransportChannel, decode_tensor, encode_tensor
from .backends import NumpyBackend, PurePyBackend, TorchBackend, available_backends
from .scheduler import ByteQuota, RequestResult, Scheduler
from .metrics import MemorySampler

__all__ = [
    "DTYPES",
    "PrecisionMixError",
    "dtype_of",
    "itemsize",
    "TinyMLP",
    "reference_forward",
    "stage1_forward",
    "stage2_forward",
    "TransferError",
    "TransportChannel",
    "encode_tensor",
    "decode_tensor",
    "NumpyBackend",
    "TorchBackend",
    "PurePyBackend",
    "available_backends",
    "ByteQuota",
    "RequestResult",
    "Scheduler",
    "MemorySampler",
]
