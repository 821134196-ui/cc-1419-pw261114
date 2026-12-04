"""模拟“边缘端 -> 目标端”的传输通道。

真实字节数（序列化后的线字节）、按带宽+固定延迟折算的等待时间，
以及可以在传输进行到一半时注入失败，失败时只交付部分字节、不交付完整张量。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dtypes import DTYPES


class TransferError(RuntimeError):
    """传输在半途失败：目标端只收到不完整的字节，无法还原张量。"""


def encode_tensor(a: np.ndarray) -> bytes:
    """自描述序列化：形状/精度/dtype 元信息 + 对齐后的原始字节。"""
    header = (
        f"NP1|{a.ndim}|" + ",".join(str(s) for s in a.shape)
        + f"|{a.dtype.str}"
    ).encode("ascii")
    payload = np.ascontiguousarray(a).tobytes()
    # 16 字节定长头长度前缀，便于对端读帧；线字节按真实产生量统计
    return len(header).to_bytes(4, "little") + header + payload


def decode_tensor(buf: bytes) -> np.ndarray:
    if len(buf) < 4:
        raise ValueError("帧不完整：缺少长度前缀")
    header_len = int.from_bytes(buf[:4], "little")
    if len(buf) < 4 + header_len:
        raise ValueError("帧不完整：头部被截断")
    header = buf[4:4 + header_len].decode("ascii").split("|")
    magic, ndim, shape_csv, dtype_str = header
    if magic != "NP1":
        raise ValueError(f"未知帧格式 {magic!r}")
    shape = tuple(int(s) for s in shape_csv.split(",")) if ndim != "0" else ()
    dtype = np.dtype(dtype_str)
    payload = buf[4 + header_len:]
    need = int(np.prod(shape)) * dtype.itemsize
    if len(payload) < need:
        raise ValueError(
            f"帧不完整：有效载荷 {len(payload)} 字节，需要 {need} 字节"
        )
    return np.frombuffer(payload[:need], dtype=dtype).reshape(shape).copy()


@dataclass
class WireRecord:
    bytes_on_wire: int
    wait_seconds: float
    delivered: bool
    fail_fraction: float | None


class TransportChannel:
    """带带宽/延迟模型和半途故障注入的通道。

    等待时间用模型折算（不真的 sleep），这样实验可复现、跑得快；
    同时另测真实墙钟时间作为对照。
    """

    def __init__(
        self,
        bandwidth_bytes_per_sec: float = 64 * 1024.0,
        fixed_latency_sec: float = 0.002,
        fail_schedule: frozenset[int] | None = None,
        fail_fraction: float = 0.5,
        seed: int = 7,
    ):
        self.bandwidth = float(bandwidth_bytes_per_sec)
        self.fixed_latency = float(fixed_latency_sec)
        self.fail_schedule = fail_schedule or frozenset()
        self.fail_fraction = fail_fraction
        self._rng = np.random.default_rng(seed)

    def model_wait(self, n_bytes: int, fraction: float = 1.0) -> float:
        return self.fixed_latency + (n_bytes * fraction) / self.bandwidth

    def send(self, request_id: int, tensor: np.ndarray) -> tuple[bytes, WireRecord]:
        """返回（交付到对端的字节流, 传输记录）。失败时字节流是截断的。"""
        frame = encode_tensor(tensor)
        n = len(frame)
        if request_id in self.fail_schedule:
            cut = max(4, int(n * self.fail_fraction))
            partial = frame[:cut]
            rec = WireRecord(
                bytes_on_wire=cut,
                wait_seconds=self.model_wait(n, self.fail_fraction),
                delivered=False,
                fail_fraction=self.fail_fraction,
            )
            return partial, rec
        rec = WireRecord(
            bytes_on_wire=n,
            wait_seconds=self.model_wait(n),
            delivered=True,
            fail_fraction=None,
        )
        return frame, rec

    @staticmethod
    def try_decode(buf: bytes) -> np.ndarray:
        """目标端尝试还原；对截断帧必然抛 TransferError。"""
        try:
            return decode_tensor(buf)
        except ValueError as exc:
            raise TransferError(str(exc)) from exc


def activation_bytes(shape: tuple[int, ...], precision: str) -> int:
    return int(np.prod(shape)) * DTYPES[precision].itemsize
